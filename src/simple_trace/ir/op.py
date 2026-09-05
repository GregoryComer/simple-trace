from dataclasses import dataclass
from enum import IntEnum, StrEnum

from .ids import ConstId, ExternId, FuncId, GlobalId, OpId, ValueId


class OpKind(StrEnum):
    # Object / function construction
    MAKE_FUNCTION = "make_function"
    MAKE_TUPLE = "make_tuple"
    MAKE_LIST = "make_list"
    MAKE_DICT = "make_dict"
    MAKE_SET = "make_set"
    MAKE_SLICE = "make_slice"

    # Destructuring / iteration
    UNPACK_SEQUENCE = "unpack_sequence"
    UNPACK_EX = "unpack_ex"
    GET_ITER = "get_iter"
    ITER_NEXT = "iter_next"

    # Object / container access
    GET_ATTR = "get_attr"
    SET_ATTR = "set_attr"
    DEL_ATTR = "del_attr"
    GET_ITEM = "get_item"
    SET_ITEM = "set_item"
    DEL_ITEM = "del_item"

    # Container mutation
    LIST_APPEND = "list_append"
    LIST_EXTEND = "list_extend"
    SET_ADD = "set_add"
    SET_UPDATE = "set_update"
    DICT_UPDATE = "dict_update"
    DICT_MERGE = "dict_merge"

    # Python runtime predicates / conversions
    TO_BOOL = "to_bool"
    LEN = "len"
    CONTAINS = "contains"
    TYPE_OF = "type_of"
    ISINSTANCE = "isinstance"

    # Scalar / object operators
    UNARY_OP = "unary_op"
    BINARY_OP = "binary_op"
    INPLACE_OP = "inplace_op"
    COMPARE_OP = "compare_op"

    # Calls
    STATIC_CALL = "static_call"
    DYNAMIC_CALL = "dynamic_call"
    STATIC_CALL_EX = "static_call_ex"
    DYNAMIC_CALL_EX = "dynamic_call_ex"

    # Misc
    CONST = "const"
    GLOBAL = "global"

    # Cell access
    LOAD_CELL = "load_cell" # CPython LOAD_DEREF
    STORE_CELL = "store_cell" # CPython STORE_DEREF
    GET_CELL_REF = "get_cell_ref" # CPython LOAD_CLOSURE


@dataclass(frozen=True, slots=True)
class AttrPayload:
    name: str


class BinaryOpKind(IntEnum):
    ADD = 0
    AND = 1
    FLOOR_DIVIDE = 2
    LSHIFT = 3
    MATMUL = 4
    MULTIPLY = 5
    REMAINDER = 6
    OR = 7
    POWER = 8
    RSHIFT = 9
    SUBTRACT = 10
    TRUE_DIVIDE = 11
    XOR = 12


@dataclass(frozen=True, slots=True)
class BinaryOpPayload:
    op: BinaryOpKind


class CompareOpKind(IntEnum):
    LT = 0
    LE = 1
    EQ = 2
    NE = 3
    GT = 4
    GE = 5
    IS = 6
    IS_NOT = 7


@dataclass(frozen=True, slots=True)
class DynamicCallPayload:
    kw_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DynamicCallExPayload:
    pass


@dataclass(frozen=True, slots=True)
class TracedTarget:
    id: FuncId


@dataclass(frozen=True, slots=True)
class ExternTarget:
    id: ExternId


type CallTarget = TracedTarget | ExternTarget


@dataclass(frozen=True, slots=True)
class StaticCallPayload:
    target: CallTarget
    kw_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StaticCallExPayload:
    target: CallTarget


@dataclass(frozen=True, slots=True)
class CellPayload:
    index: int


@dataclass(frozen=True, slots=True)
class CompareOpPayload:
    op: CompareOpKind


@dataclass(frozen=True, slots=True)
class ContainsPayload:
    invert: bool


@dataclass(frozen=True, slots=True)
class ConstPayload:
    id: ConstId


@dataclass(frozen=True, slots=True)
class GlobalPayload:
    id: GlobalId


@dataclass(frozen=True, slots=True)
class UnpackExPayload:
    before: int
    after: int


type Payload = (
    AttrPayload
    | BinaryOpPayload
    | CellPayload
    | CompareOpPayload
    | ContainsPayload
    | ConstPayload
    | DynamicCallExPayload
    | DynamicCallPayload
    | GlobalPayload
    | StaticCallExPayload
    | StaticCallPayload
    | UnpackExPayload
)


@dataclass(frozen=True, slots=True)
class Op:
    id: OpId
    kind: OpKind
    results: tuple[ValueId, ...]
    args: tuple[ValueId, ...]
    payload: Payload | None = None
