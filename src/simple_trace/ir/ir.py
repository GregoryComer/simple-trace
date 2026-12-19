from dataclasses import dataclass, field
from enum import IntFlag, StrEnum
import types
from typing import Any, Literal, Never

from .block import Block
from .ids import BlockId, ConstId, ExternId, FuncId, GlobalId, NamespaceId, ObjectId, TypeId, ValueId
from .provenance import SourceRange
from .type_exprs import TypeExpr
from .types import IRType

class ParameterKind(StrEnum):
    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"

class FunctionFlags(IntFlag):
    NONE = 0
    LAMBDA = 1 << 0
    NESTED = 1 << 1
    GENERATOR = 1 << 2
    COROUTINE = 1 << 3
    COMPREHENSION = 1 << 4

@dataclass(frozen=True, slots=True)
class FunctionParam:
    id: ValueId
    name: str
    kind: ParameterKind
    cell_slot: int | None = None
    type: IRType = IRType.UNKNOWN


class ConstKind(StrEnum):
    NONE = "none"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    COMPLEX = "complex"
    STR = "str"
    BYTES = "bytes"
    ELLIPSIS = "ellipsis"

    TUPLE = "tuple"
    FROZENSET = "frozenset"

    CODE = "code"
    FUNC_ID = "func_id"

    @staticmethod
    def from_object(obj: Any) -> "ConstKind":
        """ Returns the type of a live const object. """

        if obj is None:
            return ConstKind.NONE
        if isinstance(obj, bool):
            return ConstKind.BOOL
        if isinstance(obj, int):
            return ConstKind.INT
        if isinstance(obj, float):
            return ConstKind.FLOAT
        if isinstance(obj, complex):
            return ConstKind.COMPLEX
        if isinstance(obj, str):
            return ConstKind.STR
        if isinstance(obj, bytes):
            return ConstKind.BYTES
        if obj is Ellipsis:
            return ConstKind.ELLIPSIS
        if isinstance(obj, tuple):
            return ConstKind.TUPLE
        if isinstance(obj, frozenset):
            return ConstKind.FROZENSET
        if isinstance(obj, types.CodeType):
            return ConstKind.CODE
        raise TypeError(f"Unsupported constant kind for {type(obj).__name__}.")


@dataclass(frozen=True, slots=True)
class FuncConstant:
    id: FuncId


type ConstValue = (
    None
    | bool
    | int
    | float
    | complex
    | str
    | bytes
    | types.EllipsisType
    | tuple[ConstValue, ...]
    | frozenset[ConstValue]
    | types.CodeType
    | FuncConstant
)


@dataclass(frozen=True, slots=True)
class Constant:
    id: ConstId
    kind: ConstKind
    value: ConstValue


class GlobalSource(StrEnum):
    GLOBAL = "global"
    BUILTIN = "builtin"


@dataclass(frozen=True, slots=True)
class ConstBinding:
    id: ConstId


@dataclass(frozen=True, slots=True)
class ObjectBinding:
    id: ObjectId


@dataclass(frozen=True, slots=True)
class TypeBinding:
    id: TypeId


@dataclass(frozen=True, slots=True)
class ExternBinding:
    id: ExternId


type GlobalBinding = ConstBinding | ObjectBinding | FuncConstant | TypeBinding | ExternBinding


class ExternKind(StrEnum):
    FUNCTION = "function"
    CONSTANT = "constant"


@dataclass(frozen=True, slots=True)
class ExternSymbol:
    id: ExternId
    name: str
    kind: ExternKind


@dataclass(frozen=True, slots=True)
class ExternTypeRef:
    id: TypeId
    name: str


type TypeDef = ExternTypeRef


@dataclass(frozen=True, slots=True)
class Global:
    id: GlobalId
    name: str
    source: GlobalSource   # global or builtin
    binding: GlobalBinding


@dataclass(frozen=True, slots=True)
class CellInit:
    kind: Literal["from_param", "unbound"]
    param_index: int | None = None


@dataclass(frozen=True, slots=True)
class TracedNamespace:
    id: NamespaceId
    name: str
    subnamespaces: tuple[NamespaceId, ...]
    functions: tuple[FuncId, ...]
    types: tuple[TypeId, ...]
    globals: tuple[Global, ...]
    consts: tuple[Constant, ...]


@dataclass(frozen=True, slots=True)
class ExternNamespace:
    id: NamespaceId
    name: str


type Namespace = TracedNamespace | ExternNamespace


@dataclass(slots=True)
class TracedFunction2:
    """ Represents a traced python function. """
    id: FuncId
    namespace: NamespaceId
    qualname: str
    filename: str | None
    firstlineno: int | None
    entry_block: BlockId
    params: tuple[FunctionParam, ...] # Must match python ordering
    blocks: tuple[Block, ...]
    freevars: tuple[str, ...] = ()
    cellvars: tuple[str, ...] = ()
    flags: FunctionFlags = FunctionFlags.NONE
    source_range: SourceRange | None = None
    consts: tuple[Constant, ...] = ()
    value_types: dict[ValueId, TypeExpr[TypeId, Never]] = field(default_factory=dict)

TracedFunction = TracedFunction2


@dataclass(frozen=True, slots=True)
class TracedProgram2:
    """ Top-level type for a traced program. """
    entry_function: FuncId
    root_namespace: NamespaceId
    namespaces: dict[NamespaceId, Namespace]
    functions: dict[FuncId, TracedFunction2]
    externs: dict[ExternId, ExternSymbol]
    types: dict[TypeId, TypeDef]


TracedProgram = TracedProgram2
