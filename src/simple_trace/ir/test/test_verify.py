from dataclasses import replace

import pytest

from simple_trace.ir.block import Block, BlockTarget, Jump, Return
from simple_trace.ir.ids import BlockId, ConstId, FuncId, GlobalId, NamespaceId, ValueId
from simple_trace.ir.ir import (
    ConstBinding,
    ConstKind,
    Constant,
    FunctionParam,
    Global,
    GlobalSource,
    ParameterKind,
    TracedFunction2,
    TracedNamespace,
    TracedProgram2,
)
from simple_trace.ir.verify import IRVerificationError, verify_program


def _make_func() -> TracedFunction2:
    return TracedFunction2(
        id=FuncId(0),
        namespace=NamespaceId(0),
        qualname="f",
        filename=None,
        firstlineno=None,
        entry_block=BlockId(0),
        params=(FunctionParam(id=ValueId(0), name="x", kind=ParameterKind.POSITIONAL_OR_KEYWORD),),
        blocks=(
            Block(id=BlockId(0), params=(), ops=(), terminator=Return(ValueId(0)), source_range=None),
        ),
    )


def _make_namespace() -> TracedNamespace:
    return TracedNamespace(
        id=NamespaceId(0),
        name="test",
        subnamespaces=(),
        functions=(FuncId(0),),
        types=(),
        globals=(),
        consts=(),
    )


def _make_program() -> TracedProgram2:
    return TracedProgram2(
        entry_function=FuncId(0),
        root_namespace=NamespaceId(0),
        namespaces={NamespaceId(0): _make_namespace()},
        functions={FuncId(0): _make_func()},
        externs={},
        types={},
    )


def test_verify_accepts_well_formed_program() -> None:
    verify_program(_make_program())


def test_verify_rejects_dangling_root_namespace() -> None:
    program = replace(_make_program(), root_namespace=NamespaceId(99))

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "namespace-ids-resolve"


def test_verify_rejects_cyclic_namespace_graph() -> None:
    namespace = replace(_make_namespace(), subnamespaces=(NamespaceId(0),))
    program = replace(_make_program(), namespaces={NamespaceId(0): namespace})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "namespace-graph-acyclic"


def test_verify_rejects_dangling_func_id_in_namespace() -> None:
    namespace = replace(_make_namespace(), functions=(FuncId(0), FuncId(99)))
    program = replace(_make_program(), namespaces={NamespaceId(0): namespace})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "func-ids-resolve"


def test_verify_rejects_live_code_object_in_const() -> None:
    def dummy() -> None:
        pass

    const = Constant(id=ConstId(0), kind=ConstKind.CODE, value=dummy.__code__)
    namespace = replace(_make_namespace(), consts=(const,))
    program = replace(_make_program(), namespaces={NamespaceId(0): namespace})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "no-live-code-objects"


def test_verify_rejects_dangling_const_binding() -> None:
    global_ = Global(
        id=GlobalId(0),
        name="g",
        source=GlobalSource.GLOBAL,
        binding=ConstBinding(id=ConstId(99)),
    )
    namespace = replace(_make_namespace(), globals=(global_,))
    program = replace(_make_program(), namespaces={NamespaceId(0): namespace})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "const-bindings-resolve"


def test_verify_rejects_dangling_block_target() -> None:
    func = replace(
        _make_func(),
        blocks=(
            Block(
                id=BlockId(0),
                params=(),
                ops=(),
                terminator=Jump(BlockTarget(block=BlockId(99))),
                source_range=None,
            ),
        ),
    )
    program = replace(_make_program(), functions={FuncId(0): func})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "block-targets-resolve"


def test_verify_rejects_undefined_value_id() -> None:
    func = replace(
        _make_func(),
        blocks=(
            Block(id=BlockId(0), params=(), ops=(), terminator=Return(ValueId(99)), source_range=None),
        ),
    )
    program = replace(_make_program(), functions={FuncId(0): func})

    with pytest.raises(IRVerificationError) as exc_info:
        verify_program(program)
    assert exc_info.value.failure.rule == "value-ids-defined-before-use"
