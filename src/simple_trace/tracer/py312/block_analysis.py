import copy
import inspect
from enum import IntEnum
from dataclasses import dataclass

from simple_trace.ir.ids import BlockId
from simple_trace.ir.ir import FunctionParam
from simple_trace.tracer.py312.context import CellSlotRef, LocalSlotRef, LocalsPlusLayout, LocalsPlusRef, LoweringContext
from simple_trace.tracer.py312.bytecode_types import BytecodeBlock
from simple_trace.tracer.py312.liveness import find_live_in_locals

"""
This file contains analysis logic used for early bytecode block lowering -
mainly around stack and local state.
"""


# ------ Provenance Tokens -------
# Represent where a value came from - used to determine when to promote to 
# block params.

@dataclass(frozen=True, slots=True)
class ConstToken:
    """ Represents a value from the constants table. """
    index: int # Index into consts table

@dataclass(frozen=True, slots=True)
class GlobalToken:
    """ Represents a global or builtin value. """
    index: int # Index into co_names table

@dataclass(frozen=True, slots=True)
class LocalToken:
    """ Represents a local variable. """
    instr_offset: int # Instruction bytecode offset, used a key
    output_index: int = 0 # Disambiguate results from multi-output instrs

@dataclass(frozen=True, slots=True)
class NullToken:
    """ Represents a CPython null sentinel value. """

@dataclass(frozen=True, slots=True)
class ParamToken:
    """ Represents a function parameter. """
    index: int # Index into params array

# Represents where a value came from.
ProvenanceToken = ConstToken | GlobalToken | LocalToken | NullToken | ParamToken


@dataclass(frozen=True, slots=True)
class KnownValue:
    """ Represents a value that takes the same value on all paths. """
    token: "ValueProvenance"

@dataclass(frozen=True, slots=True)
class MergedValue:
    """ 
    Represents a value slot that takes different values on different paths. 
    It will become a block param.
    """
    pass

@dataclass(frozen=True, slots=True)
class UnboundValue:
    """ Represent a value slot that has not been assigned. """
    pass

ValueProvenance = KnownValue | MergedValue | UnboundValue

def merge_provenance(a: ValueProvenance, b: ValueProvenance) -> ValueProvenance:
    """ 
    Given provenances for a value on two incoming paths, merge into a
    single provenance descriptor.
    """
    match (a, b):
        case (KnownValue(NullToken()), KnownValue(NullToken())):
            return KnownValue(NullToken())
        case (UnboundValue(), UnboundValue()):
            return UnboundValue()
        case (KnownValue(tok_a), KnownValue(tok_b)) if tok_a == tok_b:
            return KnownValue(tok_a)
        case (KnownValue(NullToken()), _) | (_, KnownValue(NullToken())):
            raise NotImplementedError("Can't merge null sentinels.")
        case _:
            return MergedValue() 

class SlotKind(IntEnum):
    """ Represents the type of a value slot. """
    LOCAL = 0
    STACK = 1

@dataclass(frozen=True, slots=True)
class EntrySlot:
    """ Represents a unique slot target (kind + index). """
    kind: SlotKind
    index: int

@dataclass(slots=True)
class EntryState:
    """ Represents stack and local state and provenance upon entry to a frame. """
    locals: list[ValueProvenance]
    param_bindings: list[EntrySlot]
    stack: list[ValueProvenance]

    @staticmethod
    def merge(a: "EntryState", b: "EntryState") -> "EntryState":
        """ Merge entry state from two different callers. """

        if len(a.stack) != len(b.stack):
            raise RuntimeError("Stack depth mismatch.")
        
        # Merge provenances for locals and stack slots.
        merged_locals = list(map(
            lambda a: merge_provenance(*a),
            zip(a.locals, b.locals)
        ))
        merged_stack = list(map(
            lambda a: merge_provenance(*a),
            zip(a.stack, b.stack)
        ))

        return EntryState(
            locals=merged_locals,
            param_bindings=[], # These are populated after merge.
            stack=merged_stack,
        )

def find_entry_states(
    context: LoweringContext,
    params: list[FunctionParam]
) -> list[EntryState]:
    """ 
    Determine which locals are bound and the stack depth in each block and
    build the localsplus mapping.
    """
    code = context.code
    bytecode = context.func

    # Only parameters are bound on entry.
    initial_locals = [KnownValue(ParamToken(i)) if i < len(params) else UnboundValue() for i in range(code.co_nlocals)]
    initial_state = EntryState(
        locals=initial_locals,
        param_bindings=[],
        stack=[],
    )

    entry_states: dict[BlockId, EntryState] = { 0: initial_state }
    localsplus_map: dict[int, LocalSlotRef] = {}
    worklist: list[BlockId] = [0]

    # Initialize slots [0, nlocals) in localsplus to point to the locals array.
    for i in range(code.co_nlocals):
        localsplus_map[i] = LocalSlotRef(i)

    # Build and merge entry states.
    while worklist:
        block_id = worklist.pop()
        block = bytecode.blocks[block_id]
        in_state = entry_states[block_id]
        out_states = _build_exit_state(block, in_state, localsplus_map, context)

        for i, successor_id in enumerate(block.successors):
            prev_entry_state = entry_states.get(successor_id, None)

            if successor_id in entry_states:
                entry_states[successor_id] = EntryState.merge(entry_states[successor_id], out_states[i])
            else:
                entry_states[successor_id] = copy.copy(out_states[i])

            # Only re-queue if state changed, since CFGs have cycles.
            if entry_states[successor_id] != prev_entry_state:
                worklist.append(successor_id)
    
    # Analyze liveness for fast locals
    live_locals: dict[BlockId, set[int]] = find_live_in_locals(bytecode)
    
    # Add block params for merged slots.
    for id, state in entry_states.items():
        _build_block_param_bindings(state, live_locals[id])
    
    return [entry_states[i] for i in range(len(entry_states))]

def _build_block_param_bindings(state: EntryState, live_locals: set[int]):
    """
    Add block params in-place to an entry state object.
    """

    # Find merged slots - create a block param binding for each
    for i, val in enumerate(state.locals):
        match val:
            case MergedValue():
                if i in live_locals:
                    state.param_bindings.append(EntrySlot(
                        kind = SlotKind.LOCAL,
                        index = i
                    ))
    
    for i, val in enumerate(state.stack):
        match val:
            case MergedValue():
                state.param_bindings.append(EntrySlot(
                    kind = SlotKind.STACK,
                    index = i
                ))
    
def _build_exit_state(
    block: BytecodeBlock,
    state: EntryState,
    localsplus_map: dict[int, LocalsPlusRef],
    context: LoweringContext,
) -> list[EntryState]:
    """
    Determine the local and stack state at frame exit, given the state
    on entry. For blocks with multiple successors, exit state is given
    per-successor.
    """

    locals = list(state.locals)
    stack = list(state.stack)
    extended_arg: int = 0

    # Simulate the block execution
    for ins in block.instructions:
        next_extended_arg: int = 0
        arg = ins.arg | (extended_arg << 8) if ins.arg is not None else None

        match ins.opname:
            case "BINARY_OP" | "BINARY_SUBSCR" | "COMPARE_OP" | "CONTAINS_OP" | "IS_OP":
                stack.pop()
                stack.pop()
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "COPY_FREE_VARS":
                pass
            
            case "BINARY_SLICE":
                stack.pop()
                stack.pop()
                stack.pop()
                stack.append(KnownValue(LocalToken(ins.offset)))
            
            case "BUILD_LIST" | "BUILD_TUPLE" | "BUILD_SET":
                for _ in range(arg):
                    stack.pop()
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "BUILD_MAP":
                for _ in range(arg * 2):
                    stack.pop()
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "BUILD_CONST_KEY_MAP":
                stack.pop()  # keys tuple
                for _ in range(arg):
                    stack.pop()  # values
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "CALL":
                argc = arg
                for _ in range(argc):
                    stack.pop()
                stack.pop() # callable
                self = stack.pop() # self or null
                if self != KnownValue(NullToken()):
                    raise NotImplementedError("TODO")
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "CALL_FUNCTION_EX":
                if arg & 1: # Has kwargs flag
                    stack.pop() # kwargs
                stack.pop() # args
                stack.pop() # callable
                self = stack.pop() # self or null
                if self != KnownValue(NullToken()):
                    raise NotImplementedError("TODO")
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "DICT_MERGE":
                stack.pop()  # mapping
                stack.pop()  # base dict
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "DICT_UPDATE" | "LIST_EXTEND" | "SET_UPDATE":
                stack.pop()  # source mapping / iterable
                stack[-arg] = KnownValue(LocalToken(ins.offset))

            case "DELETE_FAST":
                locals[arg] = UnboundValue()
            
            case "END_FOR":
                pass
        
            case "EXTENDED_ARG":
                next_extended_arg = arg
            
            case "FOR_ITER":
                assert ins == block.instructions[-1]
                iter = stack.pop()
                
                # Exit state differs for taken/not-taken
                # Iter and item stay on stack if not exiting loop

                # State when exiting loop (iter finished)
                exit_state = EntryState(
                    locals=copy.copy(locals),
                    param_bindings=copy.copy(state.param_bindings),
                    stack=copy.copy(stack),
                )

                stack.append(iter)
                stack.append(KnownValue(LocalToken(ins.offset, 1)))
                body_stack = EntryState(
                    locals=locals,
                    param_bindings=copy.copy(state.param_bindings),
                    stack=stack,
                )

                return [exit_state, body_stack]
            
            case "GET_ITER":
                stack.pop()
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "JUMP_BACKWARD" | "JUMP_FORWARD":
                pass

            case "KW_NAMES":
                pass

            case "LIST_APPEND" | "SET_ADD":
                stack.pop()  # value
                stack[-arg] = KnownValue(LocalToken(ins.offset))
        
            case "LOAD_ATTR":
                stack.pop()

                if arg & 1: # Self call protocol
                    stack.append(KnownValue(NullToken()))

                stack.append(KnownValue(LocalToken(ins.offset)))
            
            case "LOAD_CLOSURE":
                stack.append(KnownValue(LocalToken(ins.offset)))

            case "LOAD_CONST":
                stack.append(KnownValue(ConstToken(arg)))
            
            case "LOAD_DEREF":
                stack.append(KnownValue(LocalToken(ins.offset)))
        
            case "LOAD_FAST" | "LOAD_FAST_CHECK":
                stack.append(locals[arg])

            case "LOAD_FAST_AND_CLEAR":
                stack.append(locals[arg])
                locals[arg] = UnboundValue()
            
            case "LOAD_GLOBAL":
                if arg & 1:
                    stack.append(KnownValue(NullToken()))
                stack.append(KnownValue(GlobalToken(arg >> 1)))

            case "MAKE_CELL":
                pass # Handled statically by LocalsPlusLayout (TODO Verify here?)
                
            case "MAKE_FUNCTION":
                stack.pop() # Code object

                if arg & 8 != 0: # Has freevars
                    stack.pop()
                if arg & 4 != 0: # Has annotations
                    stack.pop()
                if arg & 2 != 0: # Has kw defaults
                    stack.pop()
                if arg & 1 != 0: # Has pos defaults
                    stack.pop()

                stack.append(KnownValue(LocalToken(ins.offset)))
            
            case "MAP_ADD":
                stack.pop() # value
                stack.pop() # key

            case (
                "POP_JUMP_IF_FALSE" | "POP_JUMP_IF_TRUE" | 
                "POP_JUMP_IF_NONE" | "POP_JUMP_IF_NOT_NONE"
            ):
                stack.pop()

            case "PUSH_NULL":
                stack.append(KnownValue(NullToken()))

            case "RESUME":
                pass

            case "RETURN_VALUE":
                stack.pop()

            case "RETURN_CONST":
                pass

            case "STORE_ATTR":
                stack.pop()  # obj
                stack.pop()  # value

            case "STORE_DEREF":
                stack.pop()  # value

            case "STORE_SUBSCR":
                stack.pop()  # key
                stack.pop()  # container
                stack.pop()  # value

            case "STORE_FAST":
                locals[arg] = stack.pop()

            case "SWAP":
                stack[-1], stack[-arg] = stack[-arg], stack[-1]
            
            case "UNPACK_EX":
                count_before = arg & 0xff
                count_after = arg >> 8
                stack.pop()

                for i in reversed(range(count_before + 1 + count_after)):
                    stack.append(KnownValue(LocalToken(ins.offset, i)))
            
            case "UNPACK_SEQUENCE":
                stack.pop()
                for i in reversed(range(arg)):
                    stack.append(KnownValue(LocalToken(ins.offset, i)))

            case _:
                raise NotImplementedError(
                    f"Missing exit state handling for {ins.opname}."
                )
        
        extended_arg = next_extended_arg
    
    exit_state = EntryState(
        locals=locals,
        param_bindings=copy.copy(state.param_bindings),
        stack=stack,
    )
    return [exit_state] * len(block.successors)

def build_localsplus_layout(context: LoweringContext) -> LocalsPlusLayout:
    """ Build the layout of localsplus slots to our split locals + cells. """

    # CPython f_localsplus layout is as follows:
    #   co_varnames (locals + function params)
    #   co_cellvars (excluding entries in co_varnames)
    #   co_freevars
    #
    # We want to map to discrete locals and cell arrays.

    map: list[LocalsPlusRef] = []
    freevar_cells: list[int] = [] # Freevar mapping into our cells array
    next_local_slot = 0
    next_cell_slot = 0
    params_to_cells: dict[int, str] = {}

    params_count = context.code.co_argcount + context.code.co_kwonlyargcount
    if context.code.co_flags & inspect.CO_VARARGS:
        params_count += 1
    if context.code.co_flags & inspect.CO_VARKEYWORDS:
        params_count += 1
    param_names = set(context.code.co_varnames[:params_count])

    # Map locals and locals promoted to cells (MAKE_CELL target slots)
    for var in context.code.co_varnames:
        if var in context.code.co_cellvars:
            if var in param_names:
                params_to_cells[var] = next_cell_slot
            map.append(CellSlotRef(next_cell_slot))
            next_cell_slot += 1
        else:
            map.append(LocalSlotRef(next_local_slot))
            next_local_slot += 1
    
    for var in context.code.co_cellvars:
        if var not in context.code.co_varnames:
            map.append(CellSlotRef(next_cell_slot))
            next_cell_slot += 1

    for var in context.code.co_freevars:
        freevar_cells.append(next_cell_slot)
        map.append(CellSlotRef(next_cell_slot))
        next_cell_slot += 1
    
    return LocalsPlusLayout(
        map = tuple(map),
        num_locals = next_local_slot,
        num_cells = next_cell_slot,
        freevar_cells = tuple(freevar_cells),
        params_to_cells = params_to_cells,
    )
