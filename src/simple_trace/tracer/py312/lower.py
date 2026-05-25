import inspect
import types


from simple_trace.ir.ids import GlobalId
from simple_trace.tracer.py312.context import LoweringContext
from simple_trace.tracer.py312.block_analysis import find_entry_states
from simple_trace.tracer.py312.block_lowering import FrameState, lower_block

from ...ir.block import Block
from ...ir.ir import ConstKind, Constant, FunctionParam, Global, GlobalSource, ParameterKind, TracedFunction
from .decode import decode


def lower(
        code: types.CodeType,
        live_globals: dict[str, object] | None = None,
        live_builtins: dict[str, object] | None = None,
    ) -> TracedFunction:
    context = LoweringContext(code=code, func=decode(code))

    # Create values for locals (co_varnames)
    params = _build_function_params(context)
    locals = [None] * context.code.co_nlocals
    for i, param in enumerate(params):
        locals[i] = param.id

    initial_state = FrameState(
        locals = locals,
        stack = []
    )

    # Map constants and globals
    context.consts = _build_consts(context)
    context.globals, context.global_map = _build_globals(
        context,
        live_globals or {},
        live_builtins or {},
    )

    # Determine bound locals and stack depth for each block.
    entry_states = find_entry_states(context, params)

    # Lower blocks
    # Worklist entry is (block, frame state)
    worklist = [(context.func.blocks[0], initial_state)]

    seen: set[int] = set() # Block indices
    lowered_blocks: dict[int, Block] = {}

    while len(worklist) > 0:
        next_block, exit_state = worklist.pop()
        if next_block.block_index in seen:
            continue
        seen.add(next_block.block_index)

        lowered, exit_states = lower_block(
            next_block, 
            exit_state, 
            entry_states[next_block.block_index],
            entry_states, 
            context)
        lowered_blocks[next_block.block_index] = lowered
        for i, successor_index in enumerate(next_block.successors):
            worklist.append((context.func.blocks[successor_index], exit_states[i]))
    
    # Collect blocks
    blocks = []
    for i in range(len(lowered_blocks)):
        blocks.append(lowered_blocks[i])
        
    return TracedFunction(
        id=0, # TODO
        qualname=context.func.qualname,
        filename=context.func.filename,
        firstlineno=context.func.firstlineno,
        entry_block=0, # TODO?
        params=tuple(params),
        blocks=tuple(blocks),
        consts=tuple(context.consts),
        globals=context.globals,
    )

def _build_consts(
    context: LoweringContext,
) -> list[Constant]:
    consts: list[Constant] = []
    for i, const in enumerate(context.code.co_consts):
        consts.append(Constant(
            id = i,
            kind = ConstKind.from_object(const),
            value = const
        ))
    return consts

    
def _build_function_params(
        context: LoweringContext,
    ) -> list[FunctionParam]:
    code = context.code
    params: list[FunctionParam] = []

    i = 0

    # Handle position-only args
    for _ in range(code.co_posonlyargcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_ONLY,
        ))
        i += 1
    
    # Handle position or kw args
    for _ in range(i, code.co_argcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_OR_KEYWORD,
        ))
        i += 1

    # Handle kw-only args
    for _ in range(code.co_kwonlyargcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.KEYWORD_ONLY,
        ))
        i += 1

    # Handle *args
    if (code.co_flags & inspect.CO_VARARGS) != 0:
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_POSITIONAL,
        ))
        i += 1

    # Handle **kwargs
    if (code.co_flags & inspect.CO_VARKEYWORDS) != 0:
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_KEYWORD,
        ))
        i += 1
    
    return params


def _build_globals(
    context: LoweringContext,
    live_globals: dict[str, object],
    live_builtins: dict[str, object],
) -> tuple[tuple[Global, ...], dict[int, GlobalId]]:
    """
    Capture referenced globals from the provided live environment.
    Returns a tuple of captured globals and a mapping of co_names index to GlobalId.
    """
    code = context.code
    func = context.func

    # Scan instructions for global references.
    used_globals: set[int] = set() # co_names indices
    mapping: dict[int, GlobalId] = {} # co_names index to GlobalId

    for block in func.blocks:
        for ins in block.instructions:
            match ins.opname:
                case "LOAD_GLOBAL":
                    used_globals.add(ins.arg >> 1)
    
    def build_global(index: int) -> Global:
        name = code.co_names[index]
        source: GlobalSource | None = None

        if name in live_globals:
            source = GlobalSource.GLOBAL
        elif name in live_builtins:
            source = GlobalSource.BUILTIN
        else:
            raise NotImplementedError(f"Unresolved builtin {name}.")
        
        global_id = context.take_global_id()
        mapping[index] = global_id
        return Global(
            id=global_id,
            name=name,
            source=source
        )
    
    return tuple(
        build_global(id) for id in sorted(used_globals)
    ), mapping
