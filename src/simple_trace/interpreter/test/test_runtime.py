from simple_trace.interpreter import Interpreter
from simple_trace.ir.ir import TracedProgram
from simple_trace.tracer.py312.lower import lower


def _builtins_dict(fn):
    raw = fn.__globals__.get("__builtins__", __builtins__)
    if isinstance(raw, dict):
        return raw
    return vars(raw)


def _lower(fn):
    return lower(
        fn.__code__,
        live_globals=fn.__globals__,
        live_builtins=_builtins_dict(fn),
    )


def _single_function_program(func) -> TracedProgram:
    return TracedProgram(
        entry_function=func.id,
        functions=(func,),
    )


def test_interpreter_runs_branchless_add() -> None:
    def forward(x):
        return x + x

    traced = _lower(forward)
    interp = Interpreter(_single_function_program(traced))

    assert interp.run_entry((3,)) == 6
    assert interp.run_method(traced.qualname, (5,)) == 10


def test_interpreter_runs_simple_branch() -> None:
    def choose_const(x):
        if x:
            return 1
        return 2

    traced = _lower(choose_const)
    interp = Interpreter(_single_function_program(traced))

    assert interp.run_entry((True,)) == 1
    assert interp.run_entry((False,)) == 2


def test_interpreter_runs_while_accumulator() -> None:
    def accumulate(n):
        i = 0
        total = 0
        while i < n:
            total = total + i
            i = i + 1
        return total

    traced = _lower(accumulate)
    interp = Interpreter(_single_function_program(traced))

    assert interp.run_entry((0,)) == 0
    assert interp.run_entry((1,)) == 0
    assert interp.run_entry((5,)) == 10


def test_interpreter_binds_varargs_and_kwargs() -> None:
    def signature(a, /, b, *args, c, **kwargs):
        return b

    traced = _lower(signature)
    interp = Interpreter(_single_function_program(traced))

    assert interp.run_entry((1, 2, 3, 4), {"c": 5, "extra": 9}) == 2


def test_interpreter_reads_frozen_global_binding() -> None:
    global G_INTERPRETER_TEST
    G_INTERPRETER_TEST = 3

    def read_global():
        return G_INTERPRETER_TEST

    traced = _lower(read_global)
    interp = Interpreter(
        _single_function_program(traced),
        globals_env=read_global.__globals__,
        builtins_env=_builtins_dict(read_global),
    )

    assert interp.run_entry(()) == 3


def test_interpreter_runs_unpack_sequence_sum() -> None:
    def unpack_sum(pair):
        a, b = pair
        return a + b

    traced = _lower(unpack_sum)
    interp = Interpreter(_single_function_program(traced))

    assert interp.run_entry(((2, 3),)) == 5
