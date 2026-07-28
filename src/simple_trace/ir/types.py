from enum import IntFlag, auto

class IRType(IntFlag):
    UNKNOWN = 0

    NONE = auto()
    BOOL = auto()
    INT = auto()
    FLOAT = auto()
    STR = auto()
    BYTES = auto()

    TUPLE = auto()
    LIST = auto()
    DICT = auto()
    SET = auto()
    SLICE = auto()
    ITERATOR = auto()
    CELL = auto()

    PY_OBJ = auto()
    CALLABLE = auto()
    TYPE_OBJ = auto()
    EXTERN_OBJ = auto()
    TENSOR_LIKE = auto()