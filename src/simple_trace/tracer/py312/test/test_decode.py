from simple_trace.tracer.py312.decode import decode


def test_decode_branchless_scalar_add() -> None:
    def add(x, y):
        return x + y

    func = decode(add.__code__)

    assert func.qualname.endswith("add")
    assert func.filename == __file__
    assert len(func.blocks) == 1

    block = func.blocks[0]
    assert block.start_index == 0
    assert block.end_index == len(block.instructions)
    assert block.successors == ()

    assert tuple(ins.opname for ins in block.instructions) == (
        "RESUME",
        "LOAD_FAST",
        "LOAD_FAST",
        "BINARY_OP",
        "RETURN_VALUE",
    )

    assert block.source_range is not None
    assert block.source_range.start.line == add.__code__.co_firstlineno
    assert block.source_range.end.line == add.__code__.co_firstlineno + 1


def test_decode_simple_if() -> None:
    def choose(x):
        if x:
            return 1
        return 2

    func = decode(choose.__code__)

    assert func.qualname.endswith("choose")
    assert len(func.blocks) == 3

    block0, block1, block2 = func.blocks

    assert tuple(ins.opname for ins in block0.instructions) == (
        "RESUME",
        "LOAD_FAST",
        "POP_JUMP_IF_FALSE",
    )
    assert block0.successors == (2, 1)

    assert tuple(ins.opname for ins in block1.instructions) == ("RETURN_CONST",)
    assert block1.successors == ()

    assert tuple(ins.opname for ins in block2.instructions) == ("RETURN_CONST",)
    assert block2.successors == ()


def test_decode_while_loop_with_accumulator() -> None:
    def accum(n):
        total = 0
        i = 0
        while i < n:
            total = total + i
            i = i + 1
        return total

    func = decode(accum.__code__)

    assert func.qualname.endswith("accum")
    assert len(func.blocks) == 4

    block0, block1, block2, block3 = func.blocks

    assert tuple(ins.opname for ins in block0.instructions) == (
        "RESUME",
        "LOAD_CONST",
        "STORE_FAST",
        "LOAD_CONST",
        "STORE_FAST",
        "LOAD_FAST",
        "LOAD_FAST",
        "COMPARE_OP",
        "POP_JUMP_IF_FALSE",
    )
    assert block0.successors == (3, 1)

    assert tuple(ins.opname for ins in block1.instructions) == (
        "LOAD_FAST",
        "LOAD_FAST",
        "BINARY_OP",
        "STORE_FAST",
        "LOAD_FAST",
        "LOAD_CONST",
        "BINARY_OP",
        "STORE_FAST",
        "LOAD_FAST",
        "LOAD_FAST",
        "COMPARE_OP",
        "POP_JUMP_IF_FALSE",
    )
    assert block1.successors == (3, 2)

    assert tuple(ins.opname for ins in block2.instructions) == ("JUMP_BACKWARD",)
    assert block2.successors == (1,)

    assert tuple(ins.opname for ins in block3.instructions) == (
        "LOAD_FAST",
        "RETURN_VALUE",
    )
    assert block3.successors == ()
