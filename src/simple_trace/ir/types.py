from enum import StrEnum


class IRType(StrEnum):
    UNKNOWN = "unknown"

    NONE = "none"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STR = "str"
    BYTES = "bytes"

    TUPLE = "tuple"
    LIST = "list"
    DICT = "dict"
    SET = "set"
    SLICE = "slice"
    ITERATOR = "iterator"
    CELL = "cell"

    PY_OBJ = "py_obj"
    CALLABLE = "callable"
    TYPE_OBJ = "type_obj"
    EXTERN_OBJ = "extern_obj"
    TENSOR_LIKE = "tensor_like"
