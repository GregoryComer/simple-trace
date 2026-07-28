from simple_trace.ir.ids import ValueId
from simple_trace.ir.type_exprs import (
    Any,
    CallableRef,
    Callable,
    ClassObject,
    InstanceOf,
    Union,
    merge_type_expr,
)


def test_equal_members_are_equal_and_hashable() -> None:
    assert InstanceOf(int) == InstanceOf(int)
    assert hash(InstanceOf(int)) == hash(InstanceOf(int))
    assert InstanceOf(int) != InstanceOf(str)
    assert InstanceOf(int) != ClassObject(int)


def test_any_absorbs_left() -> None:
    assert merge_type_expr(Any(), InstanceOf(int)) == Any()


def test_any_absorbs_right() -> None:
    assert merge_type_expr(InstanceOf(int), Any()) == Any()


def test_identical_members_dedupe_to_single_member() -> None:
    assert merge_type_expr(InstanceOf(int), InstanceOf(int)) == InstanceOf(int)


def test_distinct_members_form_union() -> None:
    assert merge_type_expr(InstanceOf(int), InstanceOf(str)) == Union(
        (InstanceOf(int), InstanceOf(str))
    )


def test_class_object_and_instance_of_stay_distinct() -> None:
    assert merge_type_expr(InstanceOf(int), ClassObject(int)) == Union(
        (InstanceOf(int), ClassObject(int))
    )


def test_nested_union_flattens() -> None:
    two_member = Union((InstanceOf(int), InstanceOf(str)))
    assert merge_type_expr(two_member, InstanceOf(bytes)) == Union(
        (InstanceOf(int), InstanceOf(str), InstanceOf(bytes))
    )


def test_flattening_still_dedupes() -> None:
    two_member = Union((InstanceOf(int), InstanceOf(str)))
    assert merge_type_expr(two_member, InstanceOf(str)) == Union(
        (InstanceOf(int), InstanceOf(str))
    )


def test_singleton_union_collapses_to_member() -> None:
    assert merge_type_expr(Union((InstanceOf(int),)), InstanceOf(int)) == InstanceOf(int)


def test_callable_ref_merges_candidates() -> None:
    def f() -> None: ...
    def g() -> None: ...

    a = CallableRef(frozenset({f}), None)
    b = CallableRef(frozenset({g}), None)
    assert merge_type_expr(a, b) == CallableRef(frozenset({f, g}), None)


def test_callable_ref_matching_bound_self_preserved() -> None:
    def f() -> None: ...
    def g() -> None: ...

    a = CallableRef(frozenset({f}), ValueId(1))
    b = CallableRef(frozenset({g}), ValueId(1))
    assert merge_type_expr(a, b) == CallableRef(frozenset({f, g}), ValueId(1))


def test_callable_ref_conflicting_bound_self_becomes_none() -> None:
    def f() -> None: ...
    def g() -> None: ...

    a = CallableRef(frozenset({f}), ValueId(1))
    b = CallableRef(frozenset({g}), ValueId(2))
    assert merge_type_expr(a, b) == CallableRef(frozenset({f, g}), None)


def test_callable_ref_one_sided_bound_self_becomes_none() -> None:
    def f() -> None: ...
    def g() -> None: ...

    a = CallableRef(frozenset({f}), None)
    b = CallableRef(frozenset({g}), ValueId(1))
    assert merge_type_expr(a, b) == CallableRef(frozenset({f, g}), None)


def test_callable_shape_merges_returns() -> None:
    a = Callable(InstanceOf(int))
    b = Callable(InstanceOf(str))
    assert merge_type_expr(a, b) == Callable(Union((InstanceOf(int), InstanceOf(str))))


def test_callable_shape_same_returns_dedupes() -> None:
    a = Callable(InstanceOf(int))
    b = Callable(InstanceOf(int))
    assert merge_type_expr(a, b) == Callable(InstanceOf(int))


def test_mismatched_kinds_form_union_not_any() -> None:
    def f() -> None: ...

    ref = CallableRef(frozenset({f}), None)
    assert merge_type_expr(ref, InstanceOf(int)) == Union((InstanceOf(int), ref))
