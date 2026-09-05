from dataclasses import dataclass
import copy

from simple_trace.ir.block import Block, BlockParam, BlockTarget, Branch, Jump, Return, Terminator
from simple_trace.ir.ir import ConstKind
from simple_trace.ir.op import AttrPayload, BinaryOpKind, BinaryOpPayload, CellPayload, CompareOpKind, CompareOpPayload, ConstPayload, ContainsPayload, DynamicCallExPayload, DynamicCallPayload, GlobalPayload, Op, OpKind, UnpackExPayload
from simple_trace.tracer.py312.block_analysis import ConstToken, EntrySlot, EntryState, GlobalToken, KnownValue, SlotKind
from simple_trace.tracer.py312.bytecode_types import BytecodeBlock
from simple_trace.tracer.py312.context import CellSlotRef, LoweringContext
from simple_trace.tracer.py312.encoding import decode_binary_op_arg, decode_compare_op_arg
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

        locals: list[SlotBinding] = copy.copy(previous.locals)
        stack: list[SlotBinding] = copy.copy(previous.stack)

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
        context: LoweringContext,
    ) -> tuple[Block, list[FrameState]]:

    state = copy.deepcopy(frame_state)
    exit_states: list[FrameState] | None = None
    params: list[BlockParam] = []
    out_ops: list[Op] = []
    terminator: Terminator | None = None
    pending_kw_names: tuple[str, ...] = ()

    # Allocate block param values and bind to state slots.
    for slot in entry_state.param_bindings:
        val = context.take_value_id()
        params.append(BlockParam(val))

        match slot.kind:
            case SlotKind.LOCAL:
                state.locals[slot.index] = val
            case SlotKind.STACK:
                state.stack[slot.index] = val
            case _:
                raise RuntimeError("Unknown SlotKind.")
    
    # Allocate value IDs for known constants.
    out_ops += _materialize_consts_and_globals(entry_state, state, context)

    # Helper method to build BlockTargets - resolving args from current state.
    def build_block_target(block_id: BlockId, frame_state: FrameState | None = None) -> BlockTarget:
        return BlockTarget(
            block = block_id,
            args = _build_block_args(frame_state or state, entry_states[block_id])
        )

    def emit_const(const_id: ConstId) -> ValueId:
        val_id = context.take_value_id()
        out_ops.append(Op(
            id=context.take_op_id(),
            kind=OpKind.CONST,
            args=(),
            results=(val_id,),
            payload=ConstPayload(const_id)
        ))
        context.const_value_map[val_id] = const_id
        return val_id
    
    extended_arg: int = 0
    for ins in bytecode.instructions:
        next_extended_arg: int = 0
        arg = ins.arg | (extended_arg << 8) if ins.arg is not None else None

        match ins.opname:

            case "BINARY_OP":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = context.take_value_id()

                is_inplace, op_kind = decode_binary_op_arg(arg)

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.INPLACE_OP if is_inplace else OpKind.BINARY_OP,
                    results = (res,),
                    args = (lhs, rhs),
                    payload = BinaryOpPayload(op_kind)
                ))
                state.stack.append(res)

            case "COPY_FREE_VARS":
                pass
            
            case "BINARY_SLICE":
                stop = state.stack.pop()
                start = state.stack.pop()
                container = state.stack.pop()

                slice_val = context.take_value_id()
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_SLICE,
                    results = (slice_val,),
                    args = (start, stop),
                ))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GET_ITEM,
                    results = (res,),
                    args = (container, slice_val),
                ))
                state.stack.append(res)

            case "BINARY_SUBSCR":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GET_ITEM,
                    results = (res,),
                    args = (lhs, rhs),
                ))
                state.stack.append(res)

            case "BUILD_CONST_KEY_MAP":
                keys_val = state.stack.pop()
                try:
                    keys_const_id = context.const_value_map[keys_val]
                except KeyError as exc:
                    raise NotImplementedError("BUILD_CONST_KEY_MAP requires a known constant keys tuple") from exc

                keys_const = context.consts[keys_const_id].value
                if not isinstance(keys_const, tuple):
                    raise TypeError("BUILD_CONST_KEY_MAP requires a tuple constant for keys")
                if len(keys_const) != arg:
                    raise ValueError("BUILD_CONST_KEY_MAP key tuple length must match opcode arg")

                values = list(reversed([state.stack.pop() for _ in range(arg)]))
                dict_args: list[ValueId] = []

                for key, value in zip(keys_const, values):
                    key_const_id = context.get_or_add_constant(ConstKind.from_object(key), key)
                    key_val = emit_const(key_const_id)
                    dict_args.extend((key_val, value))

                res = context.take_value_id()
                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_DICT,
                    results = (res,),
                    args = tuple(dict_args),
                ))
                state.stack.append(res)

            case "BUILD_LIST":
                res = context.take_value_id()
                args = tuple(reversed([state.stack.pop() for _ in range(arg)]))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_LIST,
                    results = (res,),
                    args = args,
                ))
                state.stack.append(res)

            case "BUILD_MAP":
                res = context.take_value_id()
                args = tuple(reversed([state.stack.pop() for _ in range(arg * 2)]))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_DICT,
                    results = (res,),
                    args = args,
                ))
                state.stack.append(res)

            case "BUILD_SET":
                res = context.take_value_id()
                args = tuple(reversed([state.stack.pop() for _ in range(arg)]))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_SET,
                    results = (res,),
                    args = args,
                ))
                state.stack.append(res)

            case "BUILD_TUPLE":
                res = context.take_value_id()
                args = tuple(reversed([state.stack.pop() for _ in range(arg)]))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_TUPLE,
                    results = (res,),
                    args = args,
                ))
                state.stack.append(res)

            case "CALL":
                res = context.take_value_id()

                argc = arg
                args = tuple(reversed([state.stack.pop() for _ in range(argc)]))
                callable = state.stack.pop()
                self = state.stack.pop()

                # We don't use fast call convention in our stack lowering model.
                if self != NullValue():
                    raise NotImplementedError() 

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.DYNAMIC_CALL,
                    results = (res,),
                    args = (callable, *args),
                    payload = DynamicCallPayload(pending_kw_names),
                ))
                pending_kw_names = ()
                state.stack.append(res)

            case "CALL_FUNCTION_EX":
                res = context.take_value_id()

                kwargs = state.stack.pop() if arg & 1 else None
                args = state.stack.pop()
                callable = state.stack.pop()
                self = state.stack.pop()

                # We don't use fast call convention in our stack lowering model.
                if self != NullValue():
                    raise NotImplementedError() 
                
                op_args = (callable, args) if kwargs is None else (callable, args, kwargs)

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.DYNAMIC_CALL_EX,
                    results = (res,),
                    args = op_args,
                    payload = DynamicCallExPayload(),
                ))
                state.stack.append(res)

            case "COMPARE_OP" | "IS_OP":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = context.take_value_id()

                op_kind: CompareOpKind
                match ins.opname:
                    case "COMPARE_OP":
                        op_kind = decode_compare_op_arg(arg)
                    case "IS_OP":
                        op_kind = CompareOpKind.IS if arg == 0 else CompareOpKind.IS_NOT

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.COMPARE_OP,
                    results = (res,),
                    args = (lhs, rhs),
                    payload = CompareOpPayload(op_kind)
                ))
                state.stack.append(res)
            
            case "CONTAINS_OP":
                rhs = state.stack.pop()
                lhs = state.stack.pop()
                res = context.take_value_id()

                invert = arg != 0

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.CONTAINS,
                    results = (res,),
                    args = (lhs, rhs),
                    payload = ContainsPayload(invert)
                ))
                state.stack.append(res)

            case "DICT_MERGE":
                mapping = state.stack.pop()
                base = state.stack.pop()
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.DICT_MERGE,
                    results = (res,),
                    args = (base, mapping),
                ))
                state.stack.append(res)

            case "DICT_UPDATE":
                mapping = state.stack.pop()
                base = state.stack[-arg]
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.DICT_UPDATE,
                    results = (res,),
                    args = (base, mapping),
                ))
                state.stack[-arg] = res
            
            case "END_FOR":
                pass
        
            case "EXTENDED_ARG":
                next_extended_arg = arg

            case "FOR_ITER":
                iter = state.stack.pop()

                has_next = context.take_value_id()
                item = context.take_value_id()

                out_ops.append(Op(
                    id=context.take_op_id(),
                    kind=OpKind.ITER_NEXT,
                    results=(has_next, item),
                    args=(iter,),
                ))

                exit_state = copy.deepcopy(state)
                body_state = copy.deepcopy(state)

                body_state.stack.append(iter)
                body_state.stack.append(item)

                terminator = Branch(
                    cond=has_next,
                    true_target=build_block_target(bytecode.successors[1], body_state),
                    false_target=build_block_target(bytecode.successors[0], exit_state),
                )

                exit_states = [exit_state, body_state]
                
            case "GET_ITER":
                src = state.stack.pop()
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GET_ITER,
                    results = (res,),
                    args = (src,),
                ))
                state.stack.append(res)

            case "JUMP_BACKWARD" | "JUMP_FORWARD":
                terminator = Jump(build_block_target(bytecode.successors[0]))

            case "KW_NAMES":
                kw_names = context.code.co_consts[arg]
                if not isinstance(kw_names, tuple) or not all(isinstance(name, str) for name in kw_names):
                    raise TypeError("KW_NAMES expects a tuple of strings")
                pending_kw_names = kw_names

            case "LIST_APPEND":
                value = state.stack.pop()
                base = state.stack[-arg]
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.LIST_APPEND,
                    results = (res,),
                    args = (base, value),
                ))
                state.stack[-arg] = res

            case "LIST_EXTEND":
                iterable = state.stack.pop()
                base = state.stack[-arg]
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.LIST_EXTEND,
                    results = (res,),
                    args = (base, iterable),
                ))
                state.stack[-arg] = res

            case "LOAD_ATTR":
                res = context.take_value_id()
                val = state.stack.pop()

                if arg & 1:
                    state.stack.append(NullValue())

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GET_ATTR,
                    results = (res,),
                    args = (val,),
                    payload = AttrPayload(context.code.co_names[arg >> 1])
                ))
                state.stack.append(res)
            
            case "LOAD_CLOSURE":
                res = context.take_value_id()
                ref = context.localsplus_layout.map[arg]
                if not isinstance(ref, CellSlotRef):
                    raise RuntimeError("Deref target is not known to be a cell.")

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GET_CELL_REF,
                    results = (res,),
                    args = (),
                    payload = CellPayload(ref.index),
                ))
                state.stack.append(res)

            case "LOAD_CONST":
                res = emit_const(arg)
                state.stack.append(res)

            case "LOAD_DEREF":
                res = context.take_value_id()
                ref = context.localsplus_layout.map[arg]
                if not isinstance(ref, CellSlotRef):
                    raise RuntimeError("Deref target is not known to be a cell.")

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.LOAD_CELL,
                    results = (res,),
                    args = (),
                    payload = CellPayload(ref.index),
                ))
                state.stack.append(res)

            case "LOAD_FAST" | "LOAD_FAST_CHECK":
                val = state.locals[arg]
                state.stack.append(val)

            case "LOAD_FAST_AND_CLEAR":
                val = state.locals[arg]
                state.stack.append(val)
                state.locals[arg] = None

            case "LOAD_GLOBAL":
                if arg & 1:
                    state.stack.append(NullValue())
                
                global_id = context.global_map[arg >> 1]

                res = context.take_value_id()
                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.GLOBAL,
                    results = (res,),
                    args = (),
                    payload = GlobalPayload(global_id),
                ))
                state.stack.append(res)
            
            case "MAKE_CELL":
                pass # Handled statically
                
            case "MAKE_FUNCTION":
                none_val: ValueId | None = None
                def get_none():
                    nonlocal none_val
                    if none_val is None:
                        none_const = context.get_or_add_constant(ConstKind.NONE, None)
                        none_val = emit_const(none_const)
                    return none_val

                code_obj = state.stack.pop()
                freevars = state.stack.pop() if arg & 8 != 0 else get_none()
                annotations = state.stack.pop() if arg & 4 != 0 else get_none()
                kw_defaults = state.stack.pop() if arg & 2 != 0 else get_none()
                pos_defaults = state.stack.pop() if arg & 1 != 0 else get_none()

                res = context.take_value_id()
                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.MAKE_FUNCTION,
                    results = (res,),
                    args = (code_obj, pos_defaults, kw_defaults, annotations, freevars),
                ))
                state.stack.append(res)
            
            case "MAP_ADD":
                value = state.stack.pop()
                key = state.stack.pop()
                container = state.stack[-arg]

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.SET_ITEM,
                    results = (),
                    args = (container, key, value),
                ))
            
            case (
                "POP_JUMP_IF_FALSE" | "POP_JUMP_IF_NONE" |
                "POP_JUMP_IF_NOT_NONE" | "POP_JUMP_IF_TRUE"
            ):
                val = state.stack.pop()
                val_as_bool = context.take_value_id()

                # For IF_TRUE/FALSE, convert to bool. For IS_[NOT]_NONE,
                # materialize a NONE constant and add a convert op.
                match ins.opname:
                    case "POP_JUMP_IF_FALSE" | "POP_JUMP_IF_TRUE":
                        out_ops.append(Op(
                            id = context.take_op_id(),
                            kind = OpKind.TO_BOOL,
                            results = (val_as_bool,),
                            args = (val,)
                        ))

                    case "POP_JUMP_IF_NONE" | "POP_JUMP_IF_NOT_NONE":
                        none_const: ConstId = context.get_or_add_constant(ConstKind.NONE, None)
                        none_val = context.take_value_id()
                        
                        out_ops.append(Op(
                            id = context.take_op_id(),
                            kind = OpKind.CONST,
                            results = (none_val,),
                            args = (),
                            payload = ConstPayload(none_const)
                        ))
                        context.const_value_map[none_val] = none_const

                        out_ops.append(Op(
                            id = context.take_op_id(),
                            kind = OpKind.COMPARE_OP,
                            results = (val_as_bool,),
                            args = (val, none_val),
                            payload = CompareOpPayload(
                                CompareOpKind.IS if ins.opname == "POP_JUMP_IF_NOT_NONE" else CompareOpKind.IS_NOT
                            )
                        ))

                true_target = build_block_target(bytecode.successors[1])
                false_target = build_block_target(bytecode.successors[0])

                if ins.opname == "POP_JUMP_IF_TRUE":
                    true_target, false_target = false_target, true_target

                terminator = Branch(
                    cond = val_as_bool,
                    true_target = true_target,
                    false_target = false_target,
                )

            case "PUSH_NULL":
                state.stack.append(NullValue())

            case "RESUME":
                pass
            
            case "RETURN_CONST":
                res = emit_const(arg)
                terminator = Return(res)

            case "RETURN_VALUE":
                val = state.stack.pop()
                terminator = Return(val)

            case "SET_ADD":
                value = state.stack.pop()
                base = state.stack[-arg]
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.SET_ADD,
                    results = (res,),
                    args = (base, value),
                ))
                state.stack[-arg] = res

            case "SET_UPDATE":
                iterable = state.stack.pop()
                base = state.stack[-arg]
                res = context.take_value_id()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.SET_UPDATE,
                    results = (res,),
                    args = (base, iterable),
                ))
                state.stack[-arg] = res

            case "STORE_ATTR":
                obj = state.stack.pop()
                value = state.stack.pop()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.SET_ATTR,
                    results = (),
                    args = (obj, value),
                    payload = AttrPayload(context.code.co_names[arg])
                ))

            case "STORE_DEREF":
                value = state.stack.pop()
                ref = context.localsplus_layout.map[arg]
                if not isinstance(ref, CellSlotRef):
                    raise RuntimeError("Deref target is not known to be a cell.")

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.STORE_CELL,
                    results = (),
                    args = (value,),
                    payload = CellPayload(ref.index),
                ))

            case "STORE_FAST":
                val = state.stack.pop()
                state.locals[arg] = val

            case "STORE_SUBSCR":
                key = state.stack.pop()
                container = state.stack.pop()
                value = state.stack.pop()

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.SET_ITEM,
                    results = (),
                    args = (container, key, value),
                ))

            case "SWAP":
                state.stack[-1], state.stack[-arg] = state.stack[-arg], state.stack[-1]
            
            case "UNPACK_EX":
                val = state.stack.pop()
                
                count_before = arg & 0xff
                count_after = arg >> 8
                results = tuple(context.take_value_id() for _ in range(count_before + 1 + count_after))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.UNPACK_EX,
                    results = results,
                    args = (val,),
                    payload = UnpackExPayload(before=count_before, after=count_after),
                ))
                state.stack.extend(reversed(results))
            
            case "UNPACK_SEQUENCE":
                val = state.stack.pop()
                results = tuple(context.take_value_id() for _ in range(arg))

                out_ops.append(Op(
                    id = context.take_op_id(),
                    kind = OpKind.UNPACK_SEQUENCE,
                    results = results,
                    args = (val,),
                ))
                state.stack.extend(reversed(results))
            
            case _:
                raise NotImplementedError(f"Unsupported bytecode op {ins.opname}")
        
        extended_arg = next_extended_arg
    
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
        exit_states or [state] * len(bytecode.successors)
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
    context: LoweringContext,
) -> list[Op]:
    """ 
    Emit ops to materialize constants and global refs. Return the list of ops.
    """
    ops: list[Op] = []

    def emit_const(const_id: ConstId) -> ValueId:
        val_id = context.take_value_id()
        ops.append(Op(
            id=context.take_op_id(),
            kind=OpKind.CONST,
            args=(),
            results=(val_id,),
            payload=ConstPayload(const_id)
        ))
        context.const_value_map[val_id] = const_id
        return val_id

    def emit_global(global_slot: int) -> ValueId:
        # Note that global_slot indexes co_names, not our
        # globals table - we have to map.
        global_id = context.global_map[global_slot]

        val_id = context.take_value_id()
        ops.append(Op(
            id=context.take_op_id(),
            kind=OpKind.GLOBAL,
            args=(),
            results=(val_id,),
            payload=GlobalPayload(global_id)
        ))
        return val_id
    
    for i, val in enumerate(entry_state.locals):
        match val:
            case KnownValue(ConstToken(const_slot)):
                frame_state.locals[i] = emit_const(const_slot)
            case KnownValue(GlobalToken(global_slot)):
                frame_state.locals[i] = emit_global(global_slot)
        
    for i, val in enumerate(entry_state.stack):
        match val:
            case KnownValue(ConstToken(const_slot)):
                frame_state.stack[i] = emit_const(const_slot)
            case KnownValue(GlobalToken(global_slot)):
                frame_state.stack[i] = emit_global(global_slot)
    
    return ops
