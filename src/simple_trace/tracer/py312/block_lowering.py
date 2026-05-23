from dataclasses import dataclass
import copy

from simple_trace.ir.block import Block, BlockParam, BlockTarget, Branch, Jump, Return, Terminator
from simple_trace.ir.ir import Constant
from simple_trace.ir.op import BinaryOpPayload, CompareOpPayload, ConstPayload, GlobalPayload, Op, OpKind
from simple_trace.tracer.py312.block_analysis import ConstToken, EntrySlot, EntryState, GlobalToken, KnownValue, MergedValue, SlotKind, UnboundValue
from simple_trace.tracer.py312.bytecode_types import BytecodeBlock
from simple_trace.tracer.py312.encoding import decode_binary_op_arg, decode_compare_op_arg
from simple_trace.tracer.py312.lower import ValueAllocator
from ...ir.ids import BlockId, ConstId, GlobalId, ValueId

"""
This file contains logic used to lower bytecode blocks to our IR.
"""

@dataclass(frozen=True, slots=True)
class NullValue:
    """ 
    Represents a CPython null sentinel value. This is distinct from Python None
    and is mainly used for call handling.
    """
    pass

SlotBinding = ConstId | GlobalId | NullValue | ValueId | None

@dataclass(slots=True)
class FrameState:
    locals: list[SlotBinding]
    stack: list[SlotBinding]

    @staticmethod
    def bind_block_params(
        previous: "FrameState", 
        entry_state: EntryState, 
        block_args: tuple[ValueId, ...]
    ) -> "FrameState":
        """ Bind concrete block args to their corresponding slots. """

        locals: list[ValueId | None] = copy.copy(previous.locals)
        stack: list[ValueId] = copy.copy(previous.stack)

        if len(previous.stack) != len(entry_state.stack):
            raise RuntimeError("Stack size doesn't match analysis.")
        
        if len(entry_state.param_bindings) != len(block_args):
            raise RuntimeError("Block args count differs from binding slots.")
        
        for val, slot in zip(block_args, entry_state.param_bindings):
            match slot.kind:
                case SlotKind.LOCAL:
                    locals[slot.index] = val
                case SlotKind.STACK:
                    stack[slot.index] = val
                case _:
                    raise RuntimeError("Unknown SlotKind.")

        return FrameState(
            locals=locals,
            stack=stack,
        )

def lower_block(
        bytecode: BytecodeBlock,
        frame_state: FrameState,
        entry_state: EntryState,
        entry_states: dict[BlockId, EntryState],
        global_map: dict[int, GlobalId], # co_names indices to GlobalId
        val_alloc: ValueAllocator,
    ) -> tuple[Block, FrameState]:

    state = copy.deepcopy(frame_state)
    params: list[BlockParam] = []
    out_ops: list[Op] = []
    terminator: Terminator | None = None

    # Allocate block param values and bind to state slots.
    for slot in entry_state.param_bindings:
        val = val_alloc.take_value_id()
        params.append(BlockParam(val))

        match slot.kind:
            case SlotKind.LOCAL:
                state.locals[slot.index] = val
            case SlotKind.STACK:
                state.stack[slot.index] = val
            case _:
                raise RuntimeError("Unknown SlotKind.")
    
    # Allocate value IDs for known constants.
    out_ops += _materialize_consts_and_globals(entry_state, state, val_alloc)

    # Helper method to build BlockTargets - resolving args from current state.
    def build_block_target(block_id: BlockId) -> BlockTarget:
        return BlockTarget(
            block = block_id,
            args = _build_block_args(state, entry_states[block_id])
        )
    
    for ins in bytecode.instructions:
        match ins.opname:
     
            case "BINARY_OP":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = val_alloc.take_value_id()

                is_inplace, op_kind = decode_binary_op_arg(ins.arg)

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.INPLACE_OP if is_inplace else OpKind.BINARY_OP,
                    results = (res,),
                    args = (lhs, rhs),
                    payload = BinaryOpPayload(op_kind)
                ))
                state.stack.append(res)
            
            case "BINARY_SUBSCR":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = val_alloc.take_value_id()

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.GET_ITEM,
                    results = (res,),
                    args = (lhs, rhs),
                ))
                state.stack.append(res)
            
            case "CALL":
                res = val_alloc.take_value_id()

                argc = ins.arg
                args = tuple(reversed([state.stack.pop() for _ in range(argc)]))
                callable = state.stack.pop()
                self = state.stack.pop()

                if self != NullValue():
                    raise NotImplementedError() # TODO

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.CALL,
                    results = (res,),
                    args = (callable, *args),
                ))
                state.stack.append(res)

            case "COMPARE_OP":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = val_alloc.take_value_id()

                op_kind = decode_compare_op_arg(ins.arg)

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.COMPARE_OP,
                    results = (res,),
                    args = (lhs, rhs),
                    payload = CompareOpPayload(op_kind)
                ))
                state.stack.append(res)

            case "LOAD_CONST":
                res = val_alloc.take_value_id()

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.CONST,
                    results = (res,),
                    args = (),
                    payload = ConstPayload(ins.arg)
                ))
                state.stack.append(res)

            case "LOAD_FAST" | "LOAD_FAST_CHECK":
                val = state.locals[ins.arg]
                state.stack.append(val)

            case "JUMP_BACKWARD" | "JUMP_FORWARD":
                terminator = Jump(build_block_target(bytecode.successors[0]))
            
            case "LOAD_GLOBAL":
                if ins.arg & 1:
                    state.stack.append(NullValue())
                
                global_id = global_map[ins.arg >> 1]

                res = val_alloc.take_value_id()
                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.GLOBAL,
                    results = (res,),
                    args = (),
                    payload = GlobalPayload(global_id)
                ))
                state.stack.append(res)
            
            case (
                "POP_JUMP_IF_FALSE" | "POP_JUMP_IF_TRUE" | 
                "POP_JUMP_IF_NONE" | "POP_JUMP_IF_NOT_NONE"
            ):
                val = state.stack.pop()
                val_as_bool = val_alloc.take_value_id()

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.TO_BOOL,
                    results = (val_as_bool,),
                    args = (val,)
                ))

                true_target = build_block_target(bytecode.successors[1])
                false_target = build_block_target(bytecode.successors[0])

                if ins.opname in ("POP_JUMP_IF_TRUE", "POP_JUMP_IF_NOT_NONE"):
                    true_target, false_target = false_target, true_target

                terminator = Branch(
                    cond = val_as_bool,
                    true_target = true_target,
                    false_target = false_target,
                )

            case "RESUME":
                pass
            
            case "RETURN_CONST":
                res = val_alloc.take_value_id()

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.CONST,
                    results = (res,),
                    args = (),
                    payload = ConstPayload(ins.arg)
                ))
                terminator = Return(res)

            case "RETURN_VALUE":
                val = state.stack.pop()
                terminator = Return(val)
            
            case "STORE_FAST":
                val = state.stack.pop()
                state.locals[ins.arg] = val
            
            case "UNPACK_SEQUENCE":
                val = state.stack.pop()
                results = tuple(val_alloc.take_value_id() for _ in range(ins.arg))

                out_ops.append(Op(
                    id = val_alloc.take_op_id(),
                    kind = OpKind.UNPACK_SEQUENCE,
                    results = results,
                    args = (val,),
                ))
                state.stack.extend(reversed(results))
            
            case _:
                raise NotImplementedError(f"Unsupported bytecode op {ins.opname}")
    
    # If no explicit terminator op, it implicitly continues to the next block.
    if terminator is None:
        terminator = Jump(build_block_target(bytecode.successors[0]))
    
    return (
        Block(
            id = bytecode.block_index,
            params = tuple(params),
            ops = tuple(out_ops),
            terminator = terminator,
            source_range = bytecode.source_range,
        ),
        state
    )

def _build_block_args(
    frame_state: FrameState,
    target_entry_state: EntryState,
) -> tuple[ValueId, ...]:
    """ 
    Assemble concrete block args for given destination frame and active state.
    """
    def resolve_binding(slot: EntrySlot) -> int:
        match slot.kind:
            case SlotKind.LOCAL:
                return frame_state.locals[slot.index]
            case SlotKind.STACK:
                return frame_state.stack[slot.index]
            case _:
                raise RuntimeError("Unknown slot kind.")

    return tuple(
        resolve_binding(slot) for slot in target_entry_state.param_bindings
    )

def _materialize_consts_and_globals(
    entry_state: EntryState,
    frame_state: FrameState,
    alloc: ValueAllocator,
) -> list[Op]:
    """ 
    Emit ops to materialize constants and global refs. Return the list of ops.
    """
    ops: list[Op] = []

    def emit_const(const_id: ConstId) -> ValueId:
        val_id = alloc.take_value_id()
        ops.append(Op(
            id=alloc.take_op_id(),
            kind=OpKind.CONST,
            args=(),
            results=(val_id,),
            payload=ConstPayload(const_id)
        ))
        return val_id

    def emit_global(global_id: GlobalId) -> ValueId:
        val_id = alloc.take_value_id()
        ops.append(Op(
            id=alloc.take_op_id(),
            kind=OpKind.GLOBAL,
            args=(),
            results=(val_id,),
            payload=GlobalPayload(global_id)
        ))
        return val_id
    
    for i, val in enumerate(entry_state.locals):
        match val:
            case KnownValue(ConstToken(const_id)):
                frame_state.locals[i] = emit_const(const_id)
            case KnownValue(GlobalToken(global_id)):
                frame_state.locals[i] = emit_global(global_id)
        
    for i, val in enumerate(entry_state.stack):
        match val:
            case KnownValue(ConstToken(const_id)):
                frame_state.stack[i] = emit_const(const_id)
            case KnownValue(GlobalToken(global_id)):
                frame_state.stack[i] = emit_global(global_id)
    
    return ops
