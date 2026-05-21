from simple_trace.ir.op import BinaryOpKind, CompareOpKind

# Mapping from CPython 3.12 arg values to BinaryOpKinds. Note that in-place
# variants (+=, for example) are encoded as BINARY_OP, but we differentiate
# them in our IR.
#
# Value type is (is_inplace, kind).
#
# See https://github.com/python/cpython/blob/3.12/Include/opcode.h#L236.
BINARY_OP_ARG_MAP: dict[int, tuple[bool, BinaryOpKind]] = {
    0: (False, BinaryOpKind.ADD),
    1: (False, BinaryOpKind.AND),
    2: (False, BinaryOpKind.FLOOR_DIVIDE),
    3: (False, BinaryOpKind.LSHIFT),
    4: (False, BinaryOpKind.MATMUL),
    5: (False, BinaryOpKind.MULTIPLY),
    6: (False, BinaryOpKind.REMAINDER),
    7: (False, BinaryOpKind.OR),
    8: (False, BinaryOpKind.POWER),
    9: (False, BinaryOpKind.RSHIFT),
    10: (False, BinaryOpKind.SUBTRACT),
    11: (False, BinaryOpKind.TRUE_DIVIDE),
    12: (False, BinaryOpKind.XOR),
    13: (True, BinaryOpKind.ADD),
    14: (True, BinaryOpKind.AND),
    15: (True, BinaryOpKind.FLOOR_DIVIDE),
    16: (True, BinaryOpKind.LSHIFT),
    17: (True, BinaryOpKind.MATMUL),
    18: (True, BinaryOpKind.MULTIPLY),
    19: (True, BinaryOpKind.REMAINDER),
    20: (True, BinaryOpKind.OR),
    21: (True, BinaryOpKind.POWER),
    22: (True, BinaryOpKind.RSHIFT),
    23: (True, BinaryOpKind.SUBTRACT),
    24: (True, BinaryOpKind.TRUE_DIVIDE),
    25: (True, BinaryOpKind.XOR),
}

def decode_binary_op_arg(arg: int) -> tuple[bool, BinaryOpKind]:
    res = BINARY_OP_ARG_MAP.get(arg, None)
    if res is None:
        raise RuntimeError(f"Unknown BINARY_OP arg value {arg}.")
    return res


COMPARE_OP_ARG_MAP: dict[int, CompareOpKind] = {
    0: CompareOpKind.LT,
    1: CompareOpKind.LE,
    2: CompareOpKind.EQ,
    3: CompareOpKind.NE,
    4: CompareOpKind.GT,
    5: CompareOpKind.GE,
}


def decode_compare_op_arg(arg: int) -> CompareOpKind:
    # In CPython 3.12, dis decodes COMPARE_OP as cmp_op[arg >> 4].
    cmp_index = arg >> 4
    res = COMPARE_OP_ARG_MAP.get(cmp_index, None)
    if res is None:
        raise RuntimeError(f"Unknown COMPARE_OP arg value {arg}.")
    return res
