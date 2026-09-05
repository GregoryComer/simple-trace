import types
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

from .block import Block, Branch, BlockTarget, Jump, Return, Terminator, Trap
from .ids import BlockId, FuncId, NamespaceId, OpId, ValueId
from .ir import (
    ConstBinding,
    Constant,
    ConstValue,
    FuncConstant,
    Global,
    TracedFunction2,
    TracedNamespace,
    TracedProgram2,
)


@dataclass(frozen=True, slots=True)
class VerificationFailure:
    rule: str
    message: str
    namespace: NamespaceId | None = None
    func: FuncId | None = None
    block: BlockId | None = None
    op: OpId | None = None


class IRVerificationError(AssertionError):
    def __init__(self, failure: VerificationFailure) -> None:
        self.failure = failure
        super().__init__(f"[{failure.rule}] {failure.message}")


def _walk_const_value(value: ConstValue) -> Iterator[ConstValue]:
    yield value
    if isinstance(value, tuple):
        for item in value:
            yield from _walk_const_value(item)
    elif isinstance(value, frozenset):
        for item in value:
            yield from _walk_const_value(item)


def _terminator_targets(terminator: Terminator) -> tuple[BlockTarget, ...]:
    match terminator:
        case Branch(true_target=t, false_target=f):
            return (t, f)
        case Jump(target=t):
            return (t,)
        case Return() | Trap():
            return ()


def _namespace_ids_resolve(program: TracedProgram2) -> Iterator[VerificationFailure]:
    if program.root_namespace not in program.namespaces:
        yield VerificationFailure(
            rule="namespace-ids-resolve",
            message=f"root_namespace {program.root_namespace} is not in program.namespaces",
        )

    for namespace in program.namespaces.values():
        if not isinstance(namespace, TracedNamespace):
            continue
        for sub_id in namespace.subnamespaces:
            if sub_id not in program.namespaces:
                yield VerificationFailure(
                    rule="namespace-ids-resolve",
                    message=f"namespace {namespace.id} references unknown subnamespace {sub_id}",
                    namespace=namespace.id,
                )


def _namespace_graph_acyclic(program: TracedProgram2) -> Iterator[VerificationFailure]:
    if program.root_namespace not in program.namespaces:
        return

    path: set[NamespaceId] = set()

    def visit(namespace_id: NamespaceId) -> Iterator[VerificationFailure]:
        if namespace_id in path:
            yield VerificationFailure(
                rule="namespace-graph-acyclic",
                message=f"namespace {namespace_id} is reachable from itself",
                namespace=namespace_id,
            )
            return

        namespace = program.namespaces.get(namespace_id)
        if not isinstance(namespace, TracedNamespace):
            return

        path.add(namespace_id)
        for sub_id in namespace.subnamespaces:
            yield from visit(sub_id)
        path.discard(namespace_id)

    yield from visit(program.root_namespace)


def _func_ids_resolve(program: TracedProgram2) -> Iterator[VerificationFailure]:
    if program.entry_function not in program.functions:
        yield VerificationFailure(
            rule="func-ids-resolve",
            message=f"entry_function {program.entry_function} is not in program.functions",
        )

    for namespace in program.namespaces.values():
        if not isinstance(namespace, TracedNamespace):
            continue

        for func_id in namespace.functions:
            if func_id not in program.functions:
                yield VerificationFailure(
                    rule="func-ids-resolve",
                    message=f"namespace {namespace.id} references unknown function {func_id}",
                    namespace=namespace.id,
                )

        for const in namespace.consts:
            for value in _walk_const_value(const.value):
                if isinstance(value, FuncConstant) and value.id not in program.functions:
                    yield VerificationFailure(
                        rule="func-ids-resolve",
                        message=f"constant {const.id} in namespace {namespace.id} references unknown function {value.id}",
                        namespace=namespace.id,
                    )

        for global_ in namespace.globals:
            if isinstance(global_.binding, FuncConstant) and global_.binding.id not in program.functions:
                yield VerificationFailure(
                    rule="func-ids-resolve",
                    message=f"global {global_.name!r} in namespace {namespace.id} references unknown function {global_.binding.id}",
                    namespace=namespace.id,
                )


def _no_live_code_objects(program: TracedProgram2) -> Iterator[VerificationFailure]:
    for namespace in program.namespaces.values():
        if not isinstance(namespace, TracedNamespace):
            continue
        for const in namespace.consts:
            for value in _walk_const_value(const.value):
                if isinstance(value, types.CodeType):
                    yield VerificationFailure(
                        rule="no-live-code-objects",
                        message=f"constant {const.id} in namespace {namespace.id} contains a live code object",
                        namespace=namespace.id,
                    )


def _const_bindings_resolve(program: TracedProgram2) -> Iterator[VerificationFailure]:
    for namespace in program.namespaces.values():
        if not isinstance(namespace, TracedNamespace):
            continue
        const_ids = {c.id for c in namespace.consts}
        for global_ in namespace.globals:
            if isinstance(global_.binding, ConstBinding) and global_.binding.id not in const_ids:
                yield VerificationFailure(
                    rule="const-bindings-resolve",
                    message=f"global {global_.name!r} in namespace {namespace.id} references unknown const {global_.binding.id}",
                    namespace=namespace.id,
                )


def _block_targets_resolve(program: TracedProgram2) -> Iterator[VerificationFailure]:
    for func in program.functions.values():
        block_ids = {b.id for b in func.blocks}

        if func.entry_block not in block_ids:
            yield VerificationFailure(
                rule="block-targets-resolve",
                message=f"entry_block {func.entry_block} is not a block of function {func.id}",
                func=func.id,
            )

        for block in func.blocks:
            for target in _terminator_targets(block.terminator):
                if target.block not in block_ids:
                    yield VerificationFailure(
                        rule="block-targets-resolve",
                        message=f"block {block.id} targets unknown block {target.block}",
                        func=func.id,
                        block=block.id,
                    )


def _value_ids_defined_before_use(program: TracedProgram2) -> Iterator[VerificationFailure]:
    for func in program.functions.values():
        defined: set[ValueId] = {p.id for p in func.params}
        for block in func.blocks:
            defined.update(p.id for p in block.params)
            defined.update(vid for op in block.ops for vid in op.results)

        for block in func.blocks:
            for op in block.ops:
                for arg in op.args:
                    if arg not in defined:
                        yield VerificationFailure(
                            rule="value-ids-defined-before-use",
                            message=f"op {op.id} in block {block.id} uses undefined value {arg}",
                            func=func.id,
                            block=block.id,
                            op=op.id,
                        )

            for target in _terminator_targets(block.terminator):
                for arg in target.args:
                    if arg not in defined:
                        yield VerificationFailure(
                            rule="value-ids-defined-before-use",
                            message=f"block {block.id} terminator targets undefined value {arg}",
                            func=func.id,
                            block=block.id,
                        )

            match block.terminator:
                case Branch(cond=cond):
                    if cond not in defined:
                        yield VerificationFailure(
                            rule="value-ids-defined-before-use",
                            message=f"block {block.id} branch condition {cond} is undefined",
                            func=func.id,
                            block=block.id,
                        )
                case Return(value=value):
                    if value not in defined:
                        yield VerificationFailure(
                            rule="value-ids-defined-before-use",
                            message=f"block {block.id} return value {value} is undefined",
                            func=func.id,
                            block=block.id,
                        )


type Rule = Callable[[TracedProgram2], Iterable[VerificationFailure]]

_RULES: tuple[Rule, ...] = (
    _namespace_ids_resolve,
    _namespace_graph_acyclic,
    _func_ids_resolve,
    _no_live_code_objects,
    _const_bindings_resolve,
    _block_targets_resolve,
    _value_ids_defined_before_use,
)


def verify_program(program: TracedProgram2) -> None:
    for rule in _RULES:
        for failure in rule(program):
            raise IRVerificationError(failure)
