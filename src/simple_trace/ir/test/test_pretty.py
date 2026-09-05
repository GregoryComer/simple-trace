from simple_trace.ir.block import Block, BlockParam, BlockTarget, Branch, Return
from simple_trace.ir.ids import BlockId, FuncId, NamespaceId, ValueId
from simple_trace.ir.ir import FunctionParam, ParameterKind, TracedFunction
from simple_trace.ir.op import Op, OpId, OpKind
from simple_trace.ir.pretty_print import PrettyPrintOptions, format_function
from simple_trace.tracer.py312.lower import lower


def test_format_function_from_current_lowering() -> None:
    def forward(x):
        return x + x

    program = lower(forward.__code__)
    func = program.functions[program.entry_function]

    assert format_function(func) == "\n".join(
        (
            f"func @{func.qualname}(%x) {{",
            "bb0:",
            "  %v1 = binary_op[add](%x, %x)",
            "  return %v1",
            "}",
        )
    )


def test_format_function_with_branch_and_block_params() -> None:
    func = TracedFunction(
        id=FuncId(0),
        namespace=NamespaceId(0),
        qualname="choose",
        filename=None,
        firstlineno=None,
        entry_block=BlockId(0),
        params=(
            FunctionParam(
                id=ValueId(0),
                name="x",
                kind=ParameterKind.POSITIONAL_OR_KEYWORD,
            ),
        ),
        blocks=(
            Block(
                id=BlockId(0),
                params=(),
                ops=(),
                terminator=Branch(
                    cond=ValueId(0),
                    true_target=BlockTarget(block=BlockId(1), args=(ValueId(0),)),
                    false_target=BlockTarget(block=BlockId(2), args=(ValueId(0),)),
                ),
                source_range=None,
            ),
            Block(
                id=BlockId(1),
                params=(
                    BlockParam(id=ValueId(1), debug_name="then_x"),
                ),
                ops=(
                    Op(
                        id=OpId(0),
                        kind=OpKind.UNARY_OP,
                        results=(ValueId(2),),
                        args=(ValueId(1),),
                        payload=None,
                    ),
                ),
                terminator=Return(ValueId(2)),
                source_range=None,
            ),
            Block(
                id=BlockId(2),
                params=(
                    BlockParam(id=ValueId(3), debug_name="else_x"),
                ),
                ops=(),
                terminator=Return(ValueId(3)),
                source_range=None,
            ),
        ),
    )

    assert format_function(func, options=PrettyPrintOptions(show_ids=True)) == "\n".join(
        (
            "func @choose(%x) [id=0] {",
            "bb0:",
            "  branch %x, bb1(%x), bb2(%x)",
            "",
            "bb1(%then_x):",
            "  %v2 = unary_op(%then_x)",
            "  return %v2",
            "",
            "bb2(%else_x):",
            "  return %else_x",
            "}",
        )
    )
