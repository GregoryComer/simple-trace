import inspect
import types
from dataclasses import dataclass, field
from typing import NamedTuple


from simple_trace.ir.ids import FuncId, GlobalId, ValueId
from simple_trace.ir.type_exprs import CallableRef
from simple_trace.tracer.py312.context import LoweringContext
from simple_trace.tracer.py312.block_analysis import build_localsplus_layout, find_entry_states
from simple_trace.tracer.py312.block_lowering import FrameState, lower_block
from simple_trace.tracer.py312.type_inference import infer_types, resolve_live_object_type
from simple_trace.tracer.py312.early_ir import Global1, TracedFunction1, TracedProgram1, TracerType

from ...ir.block import Block
from ...ir.ir import ConstKind, Constant, FunctionParam, GlobalSource, ParameterKind
from .decode import decode


class WorklistEntry(NamedTuple):
    id: FuncId
    args: tuple[TracerType, ...] | None
    kwargs: dict[str, TracerType] | None


@dataclass(slots=True)
class ProgramLoweringContext:
    live_globals: dict[str, object]
    live_builtins: dict[str, object]

    functions: dict[FuncId, TracedFunction1] = field(default_factory=dict)
    code: dict[FuncId, types.CodeType] = field(default_factory=dict)
    code_to_func: dict[types.CodeType, FuncId] = field(default_factory=dict)
    worklist: list[WorklistEntry] = field(default_factory=list)

    next_func_id: int = 0

    def enqueue(
        self,
        code: types.CodeType,
        args: tuple[TracerType, ...] | None = None,
        kwargs: dict[str, TracerType] | None = None,
    ) -> FuncId:
        id = self.code_to_func.get(code, None)

        if id is None:
            id = self.take_func_id()
            self.code[id] = code
            self.code_to_func[code] = id
            self.worklist.append((id, args, kwargs))

        return id

    def take_func_id(self) -> FuncId:
        id = self.next_func_id
        self.next_func_id += 1
        return id

def lower(
        code: types.CodeType,
        args: tuple[object, ...] | None = None,
        kwargs: dict[str, object] | None = None,
        live_globals: dict[str, object] | None = None,
        live_builtins: dict[str, object] | None = None,
    ) -> TracedProgram1:
    context = ProgramLoweringContext(live_globals, live_builtins)

    arg_types = tuple(
        resolve_live_object_type(obj) for obj in args
    ) if args is not None else None
    kwarg_types = {
        k:resolve_live_object_type(v) for k,v in kwargs.items()
    } if kwargs is not None else None

    context.enqueue(code, arg_types, kwarg_types)

    while context.worklist:
        func_id, args, kwargs = context.worklist.pop()
        code = context.code[func_id]
        lowered = _lower_one(code, func_id, context, args, kwargs)
        context.functions[lowered.id] = lowered

        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                context.enqueue(const)

        # TODO Handle args
        for value_type in lowered.value_types.values():
            if isinstance(value_type, CallableRef):
                context.enqueue(value_type.callable.__code__)
        
    _fixup_constants(context.functions, context.code_to_func)
    
    return TracedProgram1(
        entry_function = FuncId(0),
        functions = context.functions,
    )

def _lower_one(
        code: types.CodeType,
        id: FuncId,
        program_context: ProgramLoweringContext,
        args: tuple[TracerType, ...] | None,
        kwargs: dict[str, TracerType] | None,
    ) -> TracedFunction1:
    context = LoweringContext(code=code, func=decode(code))

    # Determine the localsplus array layout
    context.localsplus_layout = build_localsplus_layout(context)

    # Create values for locals (co_varnames)
    params = _build_function_params(context)
    locals: list[ValueId | None] = [None] * context.code.co_nlocals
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
        program_context.live_globals or {},
        program_context.live_builtins or {},
    )

    # Determine locals layout and stack depth for each block.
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
        
    func = TracedFunction1(
        id=id,
        qualname=context.func.qualname,
        filename=context.func.filename,
        firstlineno=context.func.firstlineno,
        entry_block=0, # TODO?
        params=tuple(params),
        blocks=tuple(blocks),
        freevars=code.co_freevars,
        cellvars=code.co_cellvars,
        consts=tuple(context.consts),
        globals=context.globals,
    )

    infer_types(func, args, kwargs)
    return func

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

    assert(context.localsplus_layout is not None)
    def get_cell(i: int) -> int | None:
        return context.localsplus_layout.params_to_cells.get(code.co_varnames[i], None)

    i = 0

    # Handle position-only args
    for _ in range(code.co_posonlyargcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_ONLY,
            cell_slot = get_cell(i),
        ))
        i += 1
    
    # Handle position or kw args
    for _ in range(i, code.co_argcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.POSITIONAL_OR_KEYWORD,
            cell_slot = get_cell(i),
        ))
        i += 1

    # Handle kw-only args
    for _ in range(code.co_kwonlyargcount):
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.KEYWORD_ONLY,
            cell_slot = get_cell(i),
        ))
        i += 1

    # Handle *args
    if (code.co_flags & inspect.CO_VARARGS) != 0:
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_POSITIONAL,
            cell_slot = get_cell(i),
        ))
        i += 1

    # Handle **kwargs
    if (code.co_flags & inspect.CO_VARKEYWORDS) != 0:
        params.append(FunctionParam(
            id = context.take_value_id(),
            name = code.co_varnames[i],
            kind = ParameterKind.VAR_KEYWORD,
            cell_slot = get_cell(i),
        ))
        i += 1
    
    return params


def _build_globals(
    context: LoweringContext,
    live_globals: dict[str, object],
    live_builtins: dict[str, object],
) -> tuple[tuple[Global1, ...], dict[int, GlobalId]]:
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
    
    def build_global(index: int) -> Global1:
        name = code.co_names[index]
        source: GlobalSource | None = None
        obj: object | None = None

        if name in live_globals:
            source = GlobalSource.GLOBAL
            obj = live_globals[name]
        elif name in live_builtins:
            source = GlobalSource.BUILTIN
            obj = live_builtins[name]
        else:
            raise NotImplementedError(f"Unresolved builtin {name}.")
        
        global_id = context.take_global_id()
        mapping[index] = global_id
        return Global1(
            id=global_id,
            name=name,
            source=source,
            live=obj,
        )
    
    return tuple(
        build_global(id) for id in sorted(used_globals)
    ), mapping

def _fixup_constants(
    functions: dict[FuncId, TracedFunction1],
    code_to_func: dict[types.CodeType, FuncId]
) -> None:
    # Replace code objects in the constants table with references
    # to the lowered function ID.
    for func in functions.values():
        changed: bool = False
        new_consts: list[Constant] = list(func.consts)
        for i, const in enumerate(func.consts):
            if const.kind == ConstKind.CODE:
                lowered_func_id = code_to_func.get(const.value, None)

                if lowered_func_id is None:
                    raise RuntimeError("Code constant was not lowered.")
                
                changed = True
                new_consts[i] = Constant(
                    id = const.id,
                    kind = ConstKind.FUNC_ID,
                    value = lowered_func_id
                )
        
        if changed:
            func.consts = tuple(new_consts)
