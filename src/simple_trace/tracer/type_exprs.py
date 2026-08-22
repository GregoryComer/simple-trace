import types
from dataclasses import dataclass, field
from typing import Callable as PyCallable, Never

from ..ir import type_exprs as ir_type_exprs
from ..ir.block import Block
from ..ir.ids import BlockId, FuncId, TypeId, ValueId
from ..ir.ir import Constant, FunctionFlags, FunctionParam, Global
from ..ir.provenance import SourceRange

type TracerType = ir_type_exprs.TypeExpr[type, types.FunctionType]


@dataclass(slots=True)
class TracedFunction1:
    """
    Traced function during the early tracing/lowering. Holds references
    to live Python types and values.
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
    globals: tuple[Global, ...] = ()
    value_types: dict[ValueId, TracerType] = field(default_factory=dict)

    def param_types(self) -> tuple[TracerType, ...]:
        return tuple(
            self.value_types.get(param.value, ir_type_exprs.Bottom) for param in self.params
        )


@dataclass(frozen=True, slots=True)
class TracedProgram1:
    """ Top-level program during early tracing/lowering. """
    entry_function: FuncId
    functions: dict[FuncId, TracedFunction1]


def resolve_global(value: object) -> TracerType:
    raise NotImplementedError


def resolve_attr(fact: TracerType, name: str, receiver: ValueId) -> TracerType:
    # Needs `receiver` to set CallableRef.bound_self when a resolved attr is a method.
    raise NotImplementedError


def resolve_call_target(fact: TracerType, receiver: ValueId) -> TracerType:
    # CallableRef inputs pass through unchanged. For InstanceOf/ClassObject/Union
    # inputs, guard with issubclass(candidate, type) so a class-object-shaped
    # receiver (bare `type`-annotated param) doesn't get treated as a direct
    # instance call.
    raise NotImplementedError


def type_expr_from_annotation(annotation: object) -> TracerType:
    raise NotImplementedError


def intern_type_expr(
    expr: TracerType,
    get_or_add_type_ref: PyCallable[[type], TypeId],
) -> ir_type_exprs.TypeExpr[TypeId, Never]:
    # CallableRef is diverted into CallPayload.resolved_callees/resolved_self at
    # the CALL site, not recursed into here — it never survives translation.
    raise NotImplementedError
