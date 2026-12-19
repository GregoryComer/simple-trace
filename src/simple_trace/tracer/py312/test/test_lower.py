import types
from dataclasses import replace

import torch

from simple_trace.interpreter import Interpreter
from simple_trace.ir.block import Branch, Jump, Return
from simple_trace.ir.ids import FuncId
from simple_trace.ir.ir import ConstKind, GlobalSource, ParameterKind
from simple_trace.ir.op import BinaryOpKind, BinaryOpPayload, CompareOpKind, CompareOpPayload, ConstPayload, GlobalPayload, Op, OpId, OpKind
from simple_trace.tracer.py312.block_analysis import EntryState, GlobalToken, KnownValue
from simple_trace.tracer.py312.block_lowering import FrameState, _materialize_consts_and_globals
from simple_trace.tracer.py312.context import LoweringContext
from simple_trace.tracer.py312.decode import decode
from simple_trace.tracer.py312.lower import lower
from simple_trace.tracer.py312.early_ir import Global1, TracedProgram1

import dis


def _param_summary(func):
    return [(param.name, param.kind) for param in func.params]


def _builtins_dict(fn):
    raw = fn.__globals__.get("__builtins__", __builtins__)
    if isinstance(raw, dict):
        return raw
    return vars(raw)


def _lower(fn, args=None, kwargs=None):
    program = _lower_program(fn, args=args, kwargs=kwargs)
    return program.functions[program.entry_function]


def _lower_program(fn, args=None, kwargs=None):
    return lower(
        fn.__code__,
        args=args,
        kwargs=kwargs,
        live_globals=fn.__globals__,
        live_builtins=_builtins_dict(fn),
    )


def _lower_and_run(fn, args=(), kwargs=None, allowed_callables=()):
    program = _lower_program(fn, args=args, kwargs=kwargs)
    interp = Interpreter(
        program,
        globals_env=fn.__globals__,
        builtins_env=_builtins_dict(fn),
        allowed_callables=allowed_callables,
    )
    return interp.run_entry(args, kwargs or {})


def _global_python_helper_for_call_test(x):
    return x + 1


def test_lower_branchless_add() -> None:
    def forward(x):
        return x + x

    func = _lower(forward)

    assert func.qualname.endswith("forward")
    assert _param_summary(func) == [
        ("x", ParameterKind.POSITIONAL_OR_KEYWORD),
    ]
    assert len(func.blocks) == 1

    block = func.blocks[0]
    assert block.id == 0
    assert block.params == ()
    assert len(block.ops) == 1

    op = block.ops[0]
    assert op.kind == OpKind.BINARY_OP
    assert op.results == (1,)
    assert op.args == (0, 0)
    assert op.payload == BinaryOpPayload(op=BinaryOpKind.ADD)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 1


def test_lower_branchless_subtract() -> None:
    def subtract(x, y):
        return x - y

    func = _lower(subtract)

    assert _param_summary(func) == [
        ("x", ParameterKind.POSITIONAL_OR_KEYWORD),
        ("y", ParameterKind.POSITIONAL_OR_KEYWORD),
    ]
    assert len(func.blocks) == 1

    block = func.blocks[0]
    assert len(block.ops) == 1
    op = block.ops[0]

    assert op.kind == OpKind.BINARY_OP
    assert op.results == (2,)
    assert op.args == (0, 1)
    assert op.payload == BinaryOpPayload(op=BinaryOpKind.SUBTRACT)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 2


def test_lower_function_params_cover_varargs_and_kwargs() -> None:
    def signature(a, /, b, *args, c, **kwargs):
        return b

    func = _lower(signature)

    assert _param_summary(func) == [
        ("a", ParameterKind.POSITIONAL_ONLY),
        ("b", ParameterKind.POSITIONAL_OR_KEYWORD),
        ("c", ParameterKind.KEYWORD_ONLY),
        ("args", ParameterKind.VAR_POSITIONAL),
        ("kwargs", ParameterKind.VAR_KEYWORD),
    ]
    assert len(func.blocks) == 1
    assert func.blocks[0].ops == ()
    assert isinstance(func.blocks[0].terminator, Return)
    assert func.blocks[0].terminator.value == 1


def test_lower_add_with_const_rhs_materializes_const_table() -> None:
    def add_one(x):
        return x + 1

    func = _lower(add_one)

    assert len(func.consts) == 2
    assert func.consts[0].kind == ConstKind.NONE
    assert func.consts[0].value is None
    assert func.consts[1].kind == ConstKind.INT
    assert func.consts[1].value == 1

    block = func.blocks[0]
    assert len(block.ops) == 2

    const_op, add_op = block.ops

    assert const_op.kind == OpKind.CONST
    assert const_op.results == (1,)
    assert const_op.args == ()
    assert const_op.payload == ConstPayload(id=1)

    assert add_op.kind == OpKind.BINARY_OP
    assert add_op.results == (2,)
    assert add_op.args == (0, 1)
    assert add_op.payload == BinaryOpPayload(op=BinaryOpKind.ADD)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 2


def test_lower_constant_return_normalizes_return_const() -> None:
    def forty_two():
        return 42

    func = _lower(forty_two)

    assert len(func.blocks) == 1
    assert len(func.consts) == 2
    assert func.consts[1].kind == ConstKind.INT
    assert func.consts[1].value == 42

    block = func.blocks[0]
    assert len(block.ops) == 1
    const_op = block.ops[0]

    assert const_op.kind == OpKind.CONST
    assert const_op.results == (0,)
    assert const_op.args == ()
    assert const_op.payload == ConstPayload(id=1)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 0


def test_lower_alias_via_local_temp() -> None:
    def alias(x):
        y = x
        return y

    func = _lower(alias)

    assert len(func.blocks) == 1
    block = func.blocks[0]
    assert block.ops == ()
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 0


def test_lower_local_temp_chain() -> None:
    def chain(x):
        y = x + 1
        return y + 2

    func = _lower(chain)

    assert len(func.consts) == 3
    assert [const.value for const in func.consts] == [None, 1, 2]

    assert len(func.blocks) == 1
    block = func.blocks[0]
    assert len(block.ops) == 4

    const_one, add_one, const_two, add_two = block.ops

    assert const_one.kind == OpKind.CONST
    assert const_one.results == (1,)
    assert const_one.args == ()
    assert const_one.payload == ConstPayload(id=1)

    assert add_one.kind == OpKind.BINARY_OP
    assert add_one.results == (2,)
    assert add_one.args == (0, 1)
    assert add_one.payload == BinaryOpPayload(op=BinaryOpKind.ADD)

    assert const_two.kind == OpKind.CONST
    assert const_two.results == (3,)
    assert const_two.args == ()
    assert const_two.payload == ConstPayload(id=2)

    assert add_two.kind == OpKind.BINARY_OP
    assert add_two.results == (4,)
    assert add_two.args == (2, 3)
    assert add_two.payload == BinaryOpPayload(op=BinaryOpKind.ADD)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 4


def test_lower_branch_with_const_returns() -> None:
    def choose_const(x):
        if x:
            return 1
        return 2

    func = _lower(choose_const)

    assert len(func.consts) == 3
    assert [const.value for const in func.consts] == [None, 1, 2]
    assert len(func.blocks) == 3

    entry, then_block, else_block = func.blocks

    assert entry.ops == (
        Op(
            id=OpId(0),
            kind=OpKind.TO_BOOL,
            results=(1,),
            args=(0,),
            payload=None,
        ),
    )
    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.cond == 1

    assert then_block.ops == (
        Op(
            id=OpId(1),
            kind=OpKind.CONST,
            results=(2,),
            args=(),
            payload=ConstPayload(id=1),
        ),
    )
    assert isinstance(then_block.terminator, Return)
    assert then_block.terminator.value == 2

    assert else_block.ops == (
        Op(
            id=OpId(2),
            kind=OpKind.CONST,
            results=(3,),
            args=(),
            payload=ConstPayload(id=2),
        ),
    )
    assert isinstance(else_block.terminator, Return)
    assert else_block.terminator.value == 3


def test_lower_simple_branch_builds_cfg() -> None:
    def choose(x):
        if x:
            return x
        return x
    
    func = _lower(choose)

    assert func.qualname.endswith("choose")
    assert _param_summary(func) == [
        ("x", ParameterKind.POSITIONAL_OR_KEYWORD),
    ]
    assert len(func.blocks) == 3

    entry, then_block, else_block = func.blocks

    assert entry.id == 0
    assert entry.ops == (
        Op(
            id=OpId(0),
            kind=OpKind.TO_BOOL,
            results=(1,),
            args=(0,),
            payload=None,
        ),
    )
    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.cond == 1
    assert entry.terminator.true_target.block == 1
    assert entry.terminator.true_target.args == ()
    assert entry.terminator.false_target.block == 2
    assert entry.terminator.false_target.args == ()

    assert isinstance(then_block.terminator, Return)
    assert then_block.terminator.value == 0
    assert isinstance(else_block.terminator, Return)
    assert else_block.terminator.value == 0


def test_lower_compare_branch_builds_cfg() -> None:
    def compare(x, y):
        if x < y:
            return x
        return y

    func = _lower(compare)

    assert _param_summary(func) == [
        ("x", ParameterKind.POSITIONAL_OR_KEYWORD),
        ("y", ParameterKind.POSITIONAL_OR_KEYWORD),
    ]
    assert len(func.blocks) == 3

    entry, then_block, else_block = func.blocks

    assert entry.id == 0
    assert len(entry.ops) == 2
    assert entry.ops[0].kind == OpKind.COMPARE_OP
    assert entry.ops[1].kind == OpKind.TO_BOOL
    assert isinstance(entry.terminator, Branch)

    assert isinstance(then_block.terminator, Return)
    assert then_block.terminator.value == 0
    assert isinstance(else_block.terminator, Return)
    assert else_block.terminator.value == 1


def test_lower_pop_jump_if_true_builds_cfg() -> None:
    def choose_not(x):
        if not x:
            return 1
        return 2

    func = _lower(choose_not)

    assert len(func.blocks) == 3

    entry, false_block, true_block = func.blocks

    assert len(entry.ops) == 1
    assert entry.ops[0].kind == OpKind.TO_BOOL
    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.cond == entry.ops[0].results[0]
    assert entry.terminator.true_target.block == 2
    assert entry.terminator.false_target.block == 1

    assert len(false_block.ops) == 1
    assert false_block.ops[0].kind == OpKind.CONST
    assert isinstance(false_block.terminator, Return)

    assert len(true_block.ops) == 1
    assert true_block.ops[0].kind == OpKind.CONST
    assert isinstance(true_block.terminator, Return)


def test_lower_load_fast_check_after_partial_assignment() -> None:
    def maybe_unbound(x):
        if x:
            y = 1
        return y

    assert "LOAD_FAST_CHECK" in [
        ins.opname for ins in dis.get_instructions(maybe_unbound.__code__)
    ]

    func = _lower(maybe_unbound)

    assert len(func.blocks) == 3

    entry, assign_then, join = func.blocks

    assert isinstance(entry.terminator, Branch)
    assert assign_then.ops[0].kind == OpKind.CONST
    assert isinstance(assign_then.terminator, Jump)
    assert isinstance(join.terminator, Return)


def test_lower_none_guard_builds_cfg() -> None:
    def maybe_default(x):
        if x is None:
            return 0
        return x

    func = _lower(maybe_default)

    assert len(func.blocks) == 3

    entry, none_block, value_block = func.blocks

    assert isinstance(entry.terminator, Branch)
    assert len(none_block.ops) == 1
    assert none_block.ops[0].kind == OpKind.CONST
    assert isinstance(none_block.terminator, Return)
    assert value_block.ops == ()
    assert isinstance(value_block.terminator, Return)


def test_lower_not_none_guard_builds_cfg() -> None:
    def maybe_value(x):
        if x is not None:
            return x
        return 0

    assert "POP_JUMP_IF_NONE" in [
        ins.opname for ins in dis.get_instructions(maybe_value.__code__)
    ]

    func = _lower(maybe_value)

    assert len(func.blocks) == 3

    entry, value_block, none_block = func.blocks

    assert isinstance(entry.terminator, Branch)
    assert value_block.ops == ()
    assert isinstance(value_block.terminator, Return)
    assert len(none_block.ops) == 1
    assert none_block.ops[0].kind == OpKind.CONST
    assert isinstance(none_block.terminator, Return)


def test_lower_none_guard_uses_identity_compare_and_jumps_on_true() -> None:
    def maybe_default(x):
        if x is None:
            return 0
        return x

    assert "POP_JUMP_IF_NOT_NONE" in [
        ins.opname for ins in dis.get_instructions(maybe_default.__code__)
    ]

    func = _lower(maybe_default)

    assert len(func.blocks) == 3

    entry, none_block, value_block = func.blocks

    assert len(entry.ops) == 2
    assert entry.ops[0].kind == OpKind.CONST
    assert entry.ops[0].payload == ConstPayload(id=0)
    assert entry.ops[1].kind == OpKind.COMPARE_OP
    assert entry.ops[1].payload == CompareOpPayload(CompareOpKind.IS)
    assert entry.ops[1].args == (0, entry.ops[0].results[0])

    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.cond == entry.ops[1].results[0]
    assert entry.terminator.true_target.block == none_block.id
    assert entry.terminator.false_target.block == value_block.id


def test_lower_not_none_guard_uses_identity_compare_and_jumps_on_true() -> None:
    def maybe_value(x):
        if x is not None:
            return x
        return 0

    assert "POP_JUMP_IF_NONE" in [
        ins.opname for ins in dis.get_instructions(maybe_value.__code__)
    ]

    func = _lower(maybe_value)

    assert len(func.blocks) == 3

    entry, value_block, none_block = func.blocks

    assert len(entry.ops) == 2
    assert entry.ops[0].kind == OpKind.CONST
    assert entry.ops[0].payload == ConstPayload(id=0)
    assert entry.ops[1].kind == OpKind.COMPARE_OP
    assert entry.ops[1].payload == CompareOpPayload(CompareOpKind.IS_NOT)
    assert entry.ops[1].args == (0, entry.ops[0].results[0])

    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.cond == entry.ops[1].results[0]
    assert entry.terminator.true_target.block == value_block.id
    assert entry.terminator.false_target.block == none_block.id


def test_lower_builtin_call_returns_result() -> None:
    def call_helper(x):
        return abs(x)

    func = _lower(call_helper)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    call_ops = [
        op for op in block.ops
        if op.kind == OpKind.DYNAMIC_CALL
    ]
    assert len(call_ops) == 1
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == call_ops[0].results[0]


def test_lower_and_interpret_builtin_call_returns_result() -> None:
    def call_helper(x):
        return abs(x)

    func = _lower(call_helper)
    program = TracedProgram1(
        entry_function=func.id,
        functions={func.id: func},
    )
    interp = Interpreter(program)

    assert interp.run_entry((-3,)) == 3


def test_lower_plain_attribute_read_returns_result() -> None:
    def read_attr(obj):
        return obj.value

    assert any(
        ins.opname == "LOAD_ATTR"
        and "value" in ins.argrepr
        and "NULL|self" not in ins.argrepr
        for ins in dis.get_instructions(read_attr.__code__)
    )

    func = _lower(read_attr)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    attr_ops = [
        op for op in block.ops
        if op.kind == OpKind.GET_ATTR
    ]
    assert len(attr_ops) == 1
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == attr_ops[0].results[0]


def test_lower_and_interpret_plain_attribute_read_returns_result() -> None:
    class Box:
        def __init__(self, value):
            self.value = value

    def read_attr(obj):
        return obj.value

    assert any(
        ins.opname == "LOAD_ATTR"
        and "value" in ins.argrepr
        and "NULL|self" not in ins.argrepr
        for ins in dis.get_instructions(read_attr.__code__)
    )

    func = _lower(read_attr)
    program = TracedProgram1(
        entry_function=func.id,
        functions={func.id: func},
    )
    interp = Interpreter(program)

    assert interp.run_entry((Box(3),)) == 3


def test_lower_fast_self_method_call_returns_result() -> None:
    class Box:
        def inc(self, x):
            return x + 1

    def call_method(box, x):
        return box.inc(x)

    assert any(
        ins.opname == "LOAD_ATTR" and "NULL|self + inc" in ins.argrepr
        for ins in dis.get_instructions(call_method.__code__)
    )

    func = _lower(call_method)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    call_ops = [
        op for op in block.ops
        if op.kind == OpKind.DYNAMIC_CALL
    ]
    assert len(call_ops) == 1
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == call_ops[0].results[0]


def test_lower_and_interpret_fast_self_method_call_returns_result() -> None:
    class Box:
        def inc(self, x):
            return x + 1

    def call_method(box, x):
        return box.inc(x)

    assert any(
        ins.opname == "LOAD_ATTR" and "NULL|self + inc" in ins.argrepr
        for ins in dis.get_instructions(call_method.__code__)
    )

    func = _lower(call_method)
    program = TracedProgram1(
        entry_function=func.id,
        functions={func.id: func},
    )
    interp = Interpreter(program, allowed_callables=(Box.inc,))

    assert interp.run_entry((Box(), 3)) == 4


def test_lower_read_global_returns_global_value() -> None:
    global G_READ_GLOBAL_TEST
    G_READ_GLOBAL_TEST = 3

    def read_global():
        return G_READ_GLOBAL_TEST

    func = _lower(read_global)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    global_ops = [
        op for op in block.ops
        if op.kind == OpKind.GLOBAL
    ]
    assert len(global_ops) == 1
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == global_ops[0].results[0]


def test_lower_subscript_read() -> None:
    def subscript(xs, i):
        return xs[i]

    func = _lower(subscript)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    assert len(block.ops) == 1
    assert block.ops[0].kind == OpKind.GET_ITEM
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == block.ops[0].results[0]


def test_lower_for_iter_accumulator_loop() -> None:
    def sum_items(xs):
        total = 0
        for x in xs:
            total = total + x
        return total

    func = _lower(sum_items)

    assert len(func.blocks) >= 4
    assert any(
        any(op.kind == OpKind.GET_ITER for op in block.ops)
        for block in func.blocks
    )
    assert any(
        any(op.kind == OpKind.BINARY_OP for op in block.ops)
        for block in func.blocks
    )
    assert any(isinstance(block.terminator, Branch) for block in func.blocks)
    assert any(isinstance(block.terminator, Jump) for block in func.blocks)


def test_lower_unpack_sequence_to_multiple_values() -> None:
    def unpack_pair(pair):
        a, b = pair
        return a

    func = _lower(unpack_pair)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    assert len(block.ops) == 1
    assert block.ops[0].kind == OpKind.UNPACK_SEQUENCE
    assert len(block.ops[0].results) == 2
    assert isinstance(block.terminator, Return)


def test_lower_unpack_sequence_then_use_both_values() -> None:
    def unpack_sum(pair):
        a, b = pair
        return a + b

    func = _lower(unpack_sum)

    assert len(func.blocks) == 1
    block = func.blocks[0]

    unpack_ops = [op for op in block.ops if op.kind == OpKind.UNPACK_SEQUENCE]
    binary_ops = [op for op in block.ops if op.kind == OpKind.BINARY_OP]

    assert len(unpack_ops) == 1
    assert len(binary_ops) == 1

    unpack = unpack_ops[0]
    add = binary_ops[0]

    assert len(unpack.results) == 2
    assert set(add.args) == set(unpack.results)
    assert isinstance(block.terminator, Return)
    assert block.terminator.value == add.results[0]


def test_lower_while_accumulator_loop() -> None:
    def accumulate(n):
        i = 0
        total = 0
        while i < n:
            total = total + i
            i = i + 1
        return total
    
    func = _lower(accumulate)

    assert _param_summary(func) == [
        ("n", ParameterKind.POSITIONAL_OR_KEYWORD),
    ]
    assert len(func.blocks) >= 4
    assert any(isinstance(block.terminator, Branch) for block in func.blocks)
    assert any(
        any(op.kind == OpKind.COMPARE_OP for op in block.ops)
        for block in func.blocks
    )
    assert any(
        any(op.kind == OpKind.BINARY_OP for op in block.ops)
        for block in func.blocks
    )


def test_lower_inplace_add_uses_inplace_op() -> None:
    def inplace(x):
        x += 1
        return x
    
    func = _lower(inplace)

    assert len(func.blocks) == 1
    block = func.blocks[0]
    assert len(block.ops) == 2

    const_one, inplace_add = block.ops

    assert const_one.kind == OpKind.CONST
    assert const_one.payload == ConstPayload(id=1)

    assert inplace_add.kind == OpKind.INPLACE_OP
    assert inplace_add.args == (0, 1)
    assert inplace_add.payload == BinaryOpPayload(op=BinaryOpKind.ADD)

    assert isinstance(block.terminator, Return)
    assert block.terminator.value == 2


def test_lower_branch_fallthrough_merge_uses_block_param() -> None:
    def merge_from_fallthrough(x, y):
        z = x
        if y:
            z = y
        return z

    dis.dis(merge_from_fallthrough)

    func = _lower(merge_from_fallthrough)

    assert len(func.blocks) == 3

    entry, assign_then, join = func.blocks

    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.true_target.block == 1
    assert entry.terminator.true_target.args == ()
    assert entry.terminator.false_target.block == 2
    assert entry.terminator.false_target.args == (0,)

    assert assign_then.ops == ()
    assert isinstance(assign_then.terminator, Jump)
    assert assign_then.terminator.target.block == 2
    assert assign_then.terminator.target.args == (1,)

    assert len(join.params) == 1
    assert isinstance(join.terminator, Return)
    assert join.terminator.value == join.params[0].id


def test_lower_branch_jump_forward_merge_uses_block_param() -> None:
    def merge_then_reuse(x, y):
        if x:
            z = y
        else:
            z = x
        a0 = z + 1
        b0 = z + 2
        return a0 + b0

    func = _lower(merge_then_reuse)

    assert len(func.blocks) == 4

    entry, then_block, else_block, join = func.blocks

    assert isinstance(entry.terminator, Branch)
    assert entry.terminator.true_target.block == 1
    assert entry.terminator.true_target.args == ()
    assert entry.terminator.false_target.block == 2
    assert entry.terminator.false_target.args == ()

    assert then_block.ops == ()
    assert isinstance(then_block.terminator, Jump)
    assert then_block.terminator.target.block == 3
    assert then_block.terminator.target.args == (1,)

    assert else_block.ops == ()
    assert isinstance(else_block.terminator, Jump)
    assert else_block.terminator.target.block == 3
    assert else_block.terminator.target.args == (0,)

    assert len(join.params) == 1
    assert sum(op.kind == OpKind.CONST for op in join.ops) == 2
    assert sum(op.kind == OpKind.BINARY_OP for op in join.ops) == 3
    assert isinstance(join.terminator, Return)


def test_lower_same_constant_join_uses_locally_available_values() -> None:
    def same_const_join(x):
        if x:
            y = 1
        else:
            y = 1
        z = y + 2
        return z

    func = _lower(same_const_join)

    assert len(func.blocks) == 4
    join = func.blocks[-1]

    available = {param.id for param in func.params}
    available |= {param.id for param in join.params}

    for op in join.ops:
        assert set(op.args).issubset(available)
        available.update(op.results)

    assert isinstance(join.terminator, Return)
    assert join.terminator.value in available


def test_lower_while_accumulator_uses_loop_carried_block_params() -> None:
    def accumulate(n):
        i = 0
        total = 0
        while i < n:
            total = total + i
            i = i + 1
        return total

    dis.dis(accumulate)

    func = _lower(accumulate)

    assert len(func.blocks) >= 4

    loop_param_blocks = [block for block in func.blocks if len(block.params) >= 2]
    assert loop_param_blocks
    loop_header = loop_param_blocks[0]

    assert any(
        isinstance(block.terminator, Jump)
        and block.terminator.target.block == loop_header.id
        and len(block.terminator.target.args) == len(loop_header.params)
        for block in func.blocks
    )

    return_blocks = [block for block in func.blocks if isinstance(block.terminator, Return)]
    assert len(return_blocks) == 1
    exit_block = return_blocks[0]
    assert len(exit_block.params) == 1
    assert exit_block.terminator.value == exit_block.params[0].id


def test_materialize_globals_uses_dense_global_ids() -> None:
    def dummy():
        return None

    context = LoweringContext(
        code=dummy.__code__,
        func=decode(dummy.__code__),
        globals=(Global1(id=0, name="abs", source=GlobalSource.BUILTIN, live=None),),
        global_map={7: 0},
    )
    entry_state = EntryState(
        locals=[KnownValue(GlobalToken(7))],
        param_bindings=[],
        stack=[],
    )
    frame_state = FrameState(locals=[None], stack=[])

    ops = _materialize_consts_and_globals(entry_state, frame_state, context)

    assert len(ops) == 1
    assert ops[0].kind == OpKind.GLOBAL
    assert ops[0].payload == GlobalPayload(0)


def test_materialize_globals_uses_dense_global_ids_for_stack() -> None:
    def dummy():
        return None

    context = LoweringContext(
        code=dummy.__code__,
        func=decode(dummy.__code__),
        globals=(Global1(id=0, name="abs", source=GlobalSource.BUILTIN, live=None),),
        global_map={7: 0},
    )
    entry_state = EntryState(
        locals=[],
        param_bindings=[],
        stack=[KnownValue(GlobalToken(7))],
    )
    frame_state = FrameState(locals=[], stack=[None])

    ops = _materialize_consts_and_globals(entry_state, frame_state, context)

    assert len(ops) == 1
    assert ops[0].kind == OpKind.GLOBAL
    assert ops[0].payload == GlobalPayload(0)


def test_lower_and_interpret_build_tuple_returns_tuple() -> None:
    def build_pair(x, y):
        return (x, y)

    assert any(
        ins.opname == "BUILD_TUPLE"
        for ins in dis.get_instructions(build_pair.__code__)
    )

    assert _lower_and_run(build_pair, args=(1, 2)) == (1, 2)


def test_lower_and_interpret_build_list_returns_list() -> None:
    def build_list(x, y):
        return [x, y]

    assert any(
        ins.opname == "BUILD_LIST"
        for ins in dis.get_instructions(build_list.__code__)
    )

    assert _lower_and_run(build_list, args=(1, 2)) == [1, 2]


def test_lower_and_interpret_build_map_returns_dict() -> None:
    def build_map(k, v):
        return {k: v}

    assert any(
        ins.opname == "BUILD_MAP"
        for ins in dis.get_instructions(build_map.__code__)
    )

    assert _lower_and_run(build_map, args=("a", 3)) == {"a": 3}


def test_lower_and_interpret_store_attr_updates_object() -> None:
    class Box:
        def __init__(self):
            self.value = 0

    def store_attr(box, x):
        box.value = x
        return box.value

    assert any(
        ins.opname == "STORE_ATTR" and "value" in ins.argrepr
        for ins in dis.get_instructions(store_attr.__code__)
    )

    assert _lower_and_run(store_attr, args=(Box(), 5)) == 5


def test_lower_and_interpret_store_subscr_updates_container() -> None:
    def store_subscr(d, k, v):
        d[k] = v
        return d[k]

    assert any(
        ins.opname == "STORE_SUBSCR"
        for ins in dis.get_instructions(store_subscr.__code__)
    )

    assert _lower_and_run(store_subscr, args=({}, "a", 3)) == 3


def test_lower_and_interpret_call_function_ex_splat_args() -> None:
    def add2(a, b):
        return a + b

    def call_splat(f, args):
        return f(*args)

    assert any(
        ins.opname == "CALL_FUNCTION_EX"
        for ins in dis.get_instructions(call_splat.__code__)
    )

    assert _lower_and_run(call_splat, args=(add2, (1, 2)), allowed_callables=(add2,)) == 3


def test_lower_and_interpret_call_function_ex_splat_kwargs() -> None:
    def add_kw(a, *, b):
        return a + b

    def call_splat_kwargs(f, args, kwargs):
        return f(*args, **kwargs)

    assert any(
        ins.opname == "CALL_FUNCTION_EX" and ins.arg == 1
        for ins in dis.get_instructions(call_splat_kwargs.__code__)
    )

    assert _lower_and_run(
        call_splat_kwargs,
        args=(add_kw, (1,), {"b": 2}),
        allowed_callables=(add_kw,),
    ) == 3


def test_lower_and_interpret_call_function_ex_kwargs_only() -> None:
    def add_kw(a, *, b):
        return a + b

    def call_kwargs_only(f, kwargs):
        return f(**kwargs)

    assert any(
        ins.opname == "CALL_FUNCTION_EX" and ins.arg == 1
        for ins in dis.get_instructions(call_kwargs_only.__code__)
    )

    assert _lower_and_run(
        call_kwargs_only,
        args=(add_kw, {"a": 1, "b": 2}),
        allowed_callables=(add_kw,),
    ) == 3


def test_lower_and_interpret_dict_merge_for_kwargs_only_call() -> None:
    def add_kw(a, *, b):
        return a + b

    def call_kwargs_only(f, kwargs):
        return f(**kwargs)

    instructions = tuple(dis.get_instructions(call_kwargs_only.__code__))
    assert any(
        ins.opname == "DICT_MERGE"
        for ins in instructions
    )
    assert any(
        ins.opname == "CALL_FUNCTION_EX" and ins.arg == 1
        for ins in instructions
    )

    assert _lower_and_run(
        call_kwargs_only,
        args=(add_kw, {"a": 1, "b": 2}),
        allowed_callables=(add_kw,),
    ) == 3


def test_lower_and_interpret_dict_merge_for_args_and_kwargs_call() -> None:
    def add_kw(a, *, b):
        return a + b

    def call_splat_kwargs(f, args, kwargs):
        return f(*args, **kwargs)

    instructions = tuple(dis.get_instructions(call_splat_kwargs.__code__))
    assert any(
        ins.opname == "DICT_MERGE"
        for ins in instructions
    )
    assert any(
        ins.opname == "CALL_FUNCTION_EX" and ins.arg == 1
        for ins in instructions
    )

    assert _lower_and_run(
        call_splat_kwargs,
        args=(add_kw, (1,), {"b": 2}),
        allowed_callables=(add_kw,),
    ) == 3


def test_lower_and_interpret_is_op_identity_compare() -> None:
    def is_same(x, y):
        return x is y

    assert any(
        ins.opname == "IS_OP"
        for ins in dis.get_instructions(is_same.__code__)
    )

    marker = object()
    assert _lower_and_run(is_same, args=(marker, marker)) is True
    assert _lower_and_run(is_same, args=(object(), object())) is False


def test_lower_and_interpret_contains_op_membership() -> None:
    def contains(xs, x):
        return x in xs

    assert any(
        ins.opname == "CONTAINS_OP"
        for ins in dis.get_instructions(contains.__code__)
    )

    assert _lower_and_run(contains, args=([1, 2, 3], 2)) is True
    assert _lower_and_run(contains, args=([1, 2, 3], 4)) is False


def test_lower_and_interpret_contains_op_not_in_membership() -> None:
    def not_contains(xs, x):
        return x not in xs

    assert any(
        ins.opname == "CONTAINS_OP"
        for ins in dis.get_instructions(not_contains.__code__)
    )

    assert _lower_and_run(not_contains, args=([1, 2, 3], 2)) is False
    assert _lower_and_run(not_contains, args=([1, 2, 3], 4)) is True


def test_lower_and_interpret_binary_slice_reads_subsequence() -> None:
    def slice_read(xs, a, b):
        return xs[a:b]

    assert any(
        ins.opname == "BINARY_SLICE"
        for ins in dis.get_instructions(slice_read.__code__)
    )

    assert _lower_and_run(slice_read, args=([0, 1, 2, 3], 1, 3)) == [1, 2]


def test_lower_and_interpret_keyword_call_via_kw_names() -> None:
    def kw_only(*, x):
        return x

    def kw_call(f, x):
        return f(x=x)

    instructions = tuple(dis.get_instructions(kw_call.__code__))
    assert any(ins.opname == "KW_NAMES" for ins in instructions)
    assert any(ins.opname == "CALL" for ins in instructions)

    assert _lower_and_run(kw_call, args=(kw_only, 7), allowed_callables=(kw_only,)) == 7


def test_lower_and_interpret_build_const_key_map_returns_dict() -> None:
    def build_const_key_map(x, y):
        return {"x": x, "y": y}

    assert any(
        ins.opname == "BUILD_CONST_KEY_MAP"
        for ins in dis.get_instructions(build_const_key_map.__code__)
    )

    assert _lower_and_run(build_const_key_map, args=(1, 2)) == {"x": 1, "y": 2}


def test_lower_and_interpret_dict_update_merge_returns_dict() -> None:
    def dict_update_merge(a, b):
        return {**a, **b}

    instructions = tuple(dis.get_instructions(dict_update_merge.__code__))
    assert any(ins.opname == "DICT_UPDATE" for ins in instructions)
    assert any(ins.opname == "BUILD_MAP" for ins in instructions)

    assert _lower_and_run(dict_update_merge, args=({"a": 1}, {"b": 2})) == {"a": 1, "b": 2}


def test_lower_and_interpret_list_append_comprehension_returns_list() -> None:
    def list_append_comp(xs):
        return [x for x in xs]

    instructions = tuple(dis.get_instructions(list_append_comp.__code__))
    assert any(ins.opname == "LIST_APPEND" for ins in instructions)
    assert any(ins.opname == "FOR_ITER" for ins in instructions)

    assert _lower_and_run(list_append_comp, args=([1, 2, 3],)) == [1, 2, 3]


def test_lower_and_interpret_list_extend_unpack_returns_list() -> None:
    def list_extend_unpack(xs):
        return [0, *xs]

    instructions = tuple(dis.get_instructions(list_extend_unpack.__code__))
    assert any(ins.opname == "LIST_EXTEND" for ins in instructions)

    assert _lower_and_run(list_extend_unpack, args=([1, 2],)) == [0, 1, 2]


def test_lower_and_interpret_set_add_comprehension_returns_set() -> None:
    def set_add_comp(xs):
        return {x for x in xs}

    instructions = tuple(dis.get_instructions(set_add_comp.__code__))
    assert any(ins.opname == "SET_ADD" for ins in instructions)
    assert any(ins.opname == "FOR_ITER" for ins in instructions)

    assert _lower_and_run(set_add_comp, args=([1, 2, 2],)) == {1, 2}


def test_lower_and_interpret_set_update_unpack_returns_set() -> None:
    def set_update_unpack(xs):
        return {0, *xs}

    instructions = tuple(dis.get_instructions(set_update_unpack.__code__))
    assert any(ins.opname == "SET_UPDATE" for ins in instructions)

    assert _lower_and_run(set_update_unpack, args=([1, 2],)) == {0, 1, 2}


def test_lower_and_interpret_unpack_ex_returns_prefix_middle_suffix() -> None:
    def unpack_ex(seq):
        a, *mid, b = seq
        return a, mid, b

    instructions = tuple(dis.get_instructions(unpack_ex.__code__))
    assert any(ins.opname == "UNPACK_EX" for ins in instructions)

    assert _lower_and_run(unpack_ex, args=([1, 2, 3, 4],)) == (1, [2, 3], 4)


def test_lower_and_interpret_closure_make_function_returns_value() -> None:
    def closure_outer(x):
        y = 1

        def inner(z):
            return x + y + z

        return inner(2)

    outer_instructions = tuple(dis.get_instructions(closure_outer.__code__))
    assert any(ins.opname == "MAKE_FUNCTION" for ins in outer_instructions)
    assert any(ins.opname == "STORE_DEREF" for ins in outer_instructions)

    inner_code = next(
        const
        for const in closure_outer.__code__.co_consts
        if isinstance(const, types.CodeType)
    )
    inner_instructions = tuple(dis.get_instructions(inner_code))
    assert any(ins.opname == "COPY_FREE_VARS" for ins in inner_instructions)
    assert any(ins.opname == "LOAD_DEREF" for ins in inner_instructions)

    assert _lower_and_run(closure_outer, args=(3,)) == 6


def test_lower_and_interpret_closure_captures_varargs() -> None:
    def closure_outer(*args):
        def inner():
            return args[0]

        return inner()

    assert "args" in closure_outer.__code__.co_cellvars

    assert _lower_and_run(closure_outer, args=(3,)) == 3


def test_lower_and_interpret_closure_captures_varkwargs() -> None:
    def closure_outer(**kwargs):
        def inner():
            return kwargs["x"]

        return inner()

    assert "kwargs" in closure_outer.__code__.co_cellvars

    assert _lower_and_run(closure_outer, kwargs={"x": 3}) == 3


def test_lower_and_interpret_dict_comprehension() -> None:
    def dict_comp(vals):
        return {
            x + "a" : len(x) for x in vals
        }

    test_input: list[str] = ["a", "b", "cd"]
    assert _lower_and_run(dict_comp, args=(test_input,)) == {
        "aa": 1,
        "ba": 1,
        "cda": 2,
    }

def test_lower_and_interpret_nested_closure() -> None:
    def func_w_nested_closure(x: int, **kwargs):
        y = x + 1
        def inner1(a):
            z = kwargs["a"]
            def inner2():
                return x + y + z + kwargs["b"]
            return inner2() + a
        return inner1(3)

    test_kwargs = { "a": 2, "b": 3 }
    assert _lower_and_run(func_w_nested_closure, args=(5,), kwargs=test_kwargs) == 19


def test_lower_and_interpret_nonlocal_cell_mutation() -> None:
    def nonlocal_mutation(x):
        y = x

        def inc():
            nonlocal y
            y += 1
            return y

        return inc() + inc()

    assert _lower_and_run(nonlocal_mutation, args=(3,)) == 9


def test_lower_and_interpret_nested_function_positional_default() -> None:
    def nested_default(x):
        def inner(y=x):
            return y

        return inner()

    assert _lower_and_run(nested_default, args=(3,)) == 3


def test_lower_and_interpret_nested_function_keyword_only_default() -> None:
    def nested_kw_default(x):
        def inner(*, y=x):
            return y

        return inner()

    assert _lower_and_run(nested_kw_default, args=(3,)) == 3


def test_lower_and_interpret_lambda_closure() -> None:
    def lambda_closure(x):
        f = lambda y: x + y
        return f(2)

    assert any(ins.opname == "MAKE_FUNCTION" for ins in dis.get_instructions(lambda_closure.__code__))

    assert _lower_and_run(lambda_closure, args=(3,)) == 5


def test_lower_and_interpret_list_comprehension_captures_freevar() -> None:
    def list_comp_closure(x, vals):
        return [x + v for v in vals]

    assert _lower_and_run(list_comp_closure, args=(3, [1, 2, 3])) == [4, 5, 6]


def test_lower_and_interpret_returned_closure_remains_callable() -> None:
    def make_adder(x):
        def inner(y):
            return x + y

        return inner

    returned = _lower_and_run(make_adder, args=(3,))

    assert returned(4) == 7


def test_lower_and_interpret_closure_captures_branch_assigned_cell() -> None:
    def branch_assigned_cell(flag):
        if flag:
            x = 1
        else:
            x = 2

        def inner():
            return x

        return inner()

    assert _lower_and_run(branch_assigned_cell, args=(True,)) == 1
    assert _lower_and_run(branch_assigned_cell, args=(False,)) == 2


def test_lower_and_interpret_global_python_helper_call_returns_result() -> None:
    def call_helper(x):
        return _global_python_helper_for_call_test(x)

    assert _lower_and_run(
        call_helper,
        args=(3,),
        allowed_callables=(_global_python_helper_for_call_test,),
    ) == 4


def test_lower_and_interpret_traced_global_python_helper_call_returns_result() -> None:
    def call_helper(x):
        return _global_python_helper_for_call_test(x)

    call_program = _lower_program(call_helper, args=(3,))
    helper_program = _lower_program(_global_python_helper_for_call_test, args=(3,))
    call_func = call_program.functions[call_program.entry_function]
    helper_func = replace(
        helper_program.functions[helper_program.entry_function],
        id=FuncId(1),
    )
    program = TracedProgram1(
        entry_function=call_func.id,
        functions={
            call_func.id: call_func,
            helper_func.id: helper_func,
        },
    )
    interp = Interpreter(
        program,
        globals_env=call_helper.__globals__,
        builtins_env=_builtins_dict(call_helper),
    )

    assert interp.run_entry((3,)) == 4


def test_lower_captures_global_python_helper_call_target() -> None:
    def call_helper(x):
        return _global_python_helper_for_call_test(x)

    program = _lower_program(call_helper, args=(3,))
    interp = Interpreter(
        program,
        globals_env=call_helper.__globals__,
        builtins_env=_builtins_dict(call_helper),
    )

    assert len(program.functions) == 2
    assert interp.run_entry((3,)) == 4


def test_lower_and_interpret_tensor_add_relu() -> None:
    def forward(x, y):
        return torch.nn.functional.relu(x + y)

    a = torch.tensor([-1.0, 2.0, -3.0])
    b = torch.tensor([0.5, -1.0, 1.0])

    result = _lower_and_run(
        forward,
        args=(a, b),
        allowed_callables=(torch.nn.functional.relu,),
    )

    assert torch.equal(result, torch.nn.functional.relu(a + b))

