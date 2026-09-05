import types
from dataclasses import dataclass, field
from typing import Callable as PyCallable, Never

from ...ir import type_exprs as ir_type_exprs
from ...ir.block import Block
from ...ir.ids import BlockId, FuncId, GlobalId, TypeId, ValueId
from ...ir.ir import Constant, FunctionFlags, FunctionParam, GlobalSource
from ...ir.provenance import SourceRange

type TracerType = ir_type_exprs.TypeExpr[type, types.FunctionType]


@dataclass(frozen=True, slots=True)
class Global1:
    id: GlobalId
    name: str
    source: GlobalSource   # global or builtin
    live: object


@dataclass(slots=True)
class TracedFunction1:
    """
    Traced function during the tracing/lowering. Holds references to live Python types
    and values.
    """
    id: FuncId
    qualname: str
    filename: str | None
    firstlineno: int | None
    entry_block: BlockId
    params: tuple[FunctionParam, ...]
    blocks: tuple[Block, ...]
    freevars: tuple[str, ...] = ()
    cellvars: tuple[str, ...] = ()
    flags: FunctionFlags = FunctionFlags.NONE
    source_range: SourceRange | None = None
    consts: tuple[Constant, ...] = ()
    globals: tuple[Global1, ...] = ()
    value_types: dict[ValueId, TracerType] = field(default_factory=dict)

    def param_types(self) -> tuple[TracerType, ...]:
        return tuple(
            self.value_types.get(param.id, ir_type_exprs.Bottom()) for param in self.params
        )


@dataclass(frozen=True, slots=True)
class TracedProgram1:
    """ Top-level program during early tracing/lowering. """
    entry_function: FuncId
    functions: dict[FuncId, TracedFunction1]
