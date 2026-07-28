import types
from typing import Callable as PyCallable, Never

from ..ir import type_exprs as ir_type_exprs
from ..ir.ids import TypeId, ValueId

type TracerType = ir_type_exprs.TypeExpr[type, types.FunctionType]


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
