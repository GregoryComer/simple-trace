import inspect
import types
from pprint import pp


from simple_trace.ir.ids import BlockId
from simple_trace.tracer.py312.alloc import ValueAllocator
from simple_trace.tracer.py312.block_analysis import find_entry_states
from simple_trace.tracer.py312.block_lowering import FrameState, lower_block
from simple_trace.tracer.py312.liveness import find_live_in_locals

from ...ir.block import Block
from ...ir.ir import ConstKind, Constant, FunctionParam, ParameterKind, TracedFunction
from .bytecode_types import BytecodeFunction
from .decode import decode


def lower(code: types.CodeType) -> TracedFunction:
    bytecode_func: BytecodeFunction = decode(code)

    val_alloc = ValueAllocator()

    # Create values for locals (co_varnames)
    params = _build_function_params(code, val_alloc)
    locals = [None] * code.co_nlocals
    for i, param in enumerate(params):
        locals[i] = param.id

    initial_state = FrameState(
        locals = locals,
        stack = []
    )

    # Map constants
    consts: list[Constant] = _build_consts(code)

    # Determine bound locals and stack depth for each block.
    entry_states = find_entry_states(code, bytecode_func, params)

    # Lower blocks
    # Worklist entry is (block, frame state)
    worklist = [(bytecode_func.blocks[0], initial_state)]

    seen: set[int] = set() # Block indices
    lowered_blocks: dict[int, Block] = {}

    while len(worklist) > 0:
        next_block, exit_state = worklist.pop()
        if next_block.block_index in seen:
            continue
        seen.add(next_block.block_index)

        lowered, exit_state = lower_block(
            next_block, 
            exit_state, 
            entry_states[next_block.block_index],
            entry_states, 
            val_alloc)
        lowered_blocks[next_block.block_index] = lowered
        for successor_index in next_block.successors:
            worklist.append((bytecode_func.blocks[successor_index], exit_state))
    
    # Collect blocks
    blocks = []
    for i in range(len(lowered_blocks)):
        blocks.append(lowered_blocks[i])
        
    return TracedFunction(
        id=0, # TODO
        qualname=bytecode_func.qualname,
        filename=bytecode_func.filename,
        firstlineno=bytecode_func.firstlineno,
        entry_block=0, # TODO?
        params=tuple(params),
        blocks=tuple(blocks),
        consts=tuple(consts)
    )

def _build_consts(
    code: types.CodeType,
) -> tuple[Constant]:
    consts: list[Constant] = []
    for i, const in enumerate(code.co_consts):
        consts.append(Constant(
            id = i,
            kind = ConstKind.from_object(const),
            value = const
        ))
    return consts


    
def _build_function_params(
        code: types.CodeType,
        val_alloc: ValueAllocator,
    ) -> list[FunctionParam]:
    params: list[FunctionParam] = []

    i = 0

    # Handle position-only args
    for _ in range(code.co_posonlyargcount):
        params.append(FunctionParam(
            id = val_alloc.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_ONLY,
        ))
        i += 1
    
    # Handle position or kw args
    for _ in range(i, code.co_argcount):
        params.append(FunctionParam(
            id = val_alloc.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_OR_KEYWORD,
        ))
        i += 1

    # Handle kw-only args
    for _ in range(code.co_kwonlyargcount):
        params.append(FunctionParam(
            id = val_alloc.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.KEYWORD_ONLY,
        ))
        i += 1

    # Handle *args
    if (code.co_flags & inspect.CO_VARARGS) != 0:
        params.append(FunctionParam(
            id = val_alloc.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_POSITIONAL,
        ))
        i += 1

    # Handle **kwargs
    if (code.co_flags & inspect.CO_VARKEYWORDS) != 0:
        params.append(FunctionParam(
            id = val_alloc.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_KEYWORD,
        ))
        i += 1
    
    return params
