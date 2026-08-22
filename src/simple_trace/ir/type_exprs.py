from dataclasses import dataclass
import types

from .ids import ValueId


@dataclass(frozen=True, slots=True)
class Any:
    pass


@dataclass(frozen=True, slots=True)
class Bottom:
    pass


@dataclass(frozen=True, slots=True)
class InstanceOf[R]:
    cls: R


@dataclass(frozen=True, slots=True)
class ClassObject[R]:
    cls: R


@dataclass(frozen=True, slots=True)
class Union[R, C]:
    members: tuple["TypeExpr[R, C]", ...]


@dataclass(frozen=True, slots=True)
class Callable[R, C]:
    returns: "TypeExpr[R, C]"


@dataclass(frozen=True, slots=True)
class CallableRef[C]:
    callable: C
    bound_self: ValueId | None


@dataclass(frozen=True, slots=True)
class ModuleRef:
    module: types.ModuleType


type TypeExpr[R, C] = Any | Bottom | InstanceOf[R] | ClassObject[R] | Union[R, C] | Callable[R, C] | CallableRef[C] | ModuleRef


def merge_type_expr[R, C](a: "TypeExpr[R, C]", b: "TypeExpr[R, C]") -> "TypeExpr[R, C]":
    if isinstance(a, Bottom):
        return b
    if isinstance(b, Bottom):
        return a
    if isinstance(a, Any) or isinstance(b, Any):
        return Any()
    return _rebuild(list(_flatten(a)) + list(_flatten(b)))


def _flatten[R, C](expr: "TypeExpr[R, C]") -> tuple["TypeExpr[R, C]", ...]:
    if not isinstance(expr, Union):
        return (expr,)

    flattened: list["TypeExpr[R, C]"] = []
    for member in expr.members:
        flattened.extend(_flatten(member))
    return tuple(flattened)


def _rebuild[R, C](members: list["TypeExpr[R, C]"]) -> "TypeExpr[R, C]":
    deduped: list["TypeExpr[R, C]"] = []
    merged_callable: Callable[R, C] | None = None

    for member in members:
        match member:
            case Any():
                return Any()
            case Callable(returns=returns):
                merged_callable = (
                    member
                    if merged_callable is None
                    else Callable(merge_type_expr(merged_callable.returns, returns))
                )
            case _:
                if member not in deduped:
                    deduped.append(member)

    if merged_callable is not None:
        deduped.append(merged_callable)

    if len(deduped) == 1:
        return deduped[0]
    return Union(tuple(deduped))
