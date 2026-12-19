from typing import Any

from simple_trace.ir import type_exprs
from simple_trace.ir.block import Block, BlockTarget, Branch, Jump, Return, Trap
from simple_trace.ir.ids import BlockId, ValueId
from simple_trace.ir.ir import Constant, ParameterKind
from simple_trace.ir.op import AttrPayload, ConstPayload, GlobalPayload, Op, OpKind
from simple_trace.ir.type_exprs import Bottom, CallableRef, ClassObject, InstanceOf, ModuleRef, merge_type_expr
from simple_trace.tracer.py312.early_ir import TracedFunction1, TracerType

import functools
import types

import torch

type PredsDict = dict[BlockId, list[tuple[BlockId, BlockTarget]]]


def infer_types(
    func: TracedFunction1,
    args: tuple[TracerType, ...] | None,
    kwargs: dict[str, TracerType] | None,
) -> None:
    """
    Generate type metadata for a given traced function.
    """

    preds = _find_predecessors(func)
    worklist: set[BlockId] = { func.entry_block }
    visited: set[BlockId] = set()

    _update_arg_types(func, args, kwargs)

    while worklist:
        block_id = worklist.pop()
        block = func.blocks[block_id]

        changed = _merge_block_param_types(block, preds, func.value_types)

        if block_id in visited and not changed:
            continue
        visited.add(block_id)

        for op in block.ops:
            in_types = [func.value_types.get(arg, Bottom()) for arg in op.args]
            result_types: list[TracerType] = _infer_op_result_types(op, in_types, func)

            assert len(result_types) == len(op.results)
            for result_id, result_type in zip(op.results, result_types):
                func.value_types[result_id] = result_type
        
        worklist.update(block.successors())


def resolve_getattr_type(obj_type: TracerType, attr: str, receiver: ValueId) -> TracerType:
    """
    Return the type of an attr read.
    """
    match obj_type:
        case ModuleRef(module=module):
            return resolve_live_object_type(getattr(module, attr))
        case ClassObject(cls=cls):
            return resolve_live_object_type(getattr(cls, attr))
        case InstanceOf(cls=cls):
            return _resolve_instance_attr(cls, attr, receiver)
        case type_exprs.Union(members=members):
            return functools.reduce(
                merge_type_expr,
                (resolve_getattr_type(member, attr, receiver) for member in members),
            )
        case _:
            return type_exprs.Any()


def _resolve_instance_attr(cls: type, attr: str, receiver: ValueId) -> TracerType:
    # Bail if custom getattribute
    if cls.__getattribute__ is not object.__getattribute__:
        return type_exprs.Any()

    if getattr(cls, "__getattr__", None) is not None:
        if issubclass(cls, torch.nn.Module):
            return _resolve_nn_module_attr(cls, attr, receiver)
        return type_exprs.Any()

    for base in cls.__mro__:
        if attr in base.__dict__:
            raw = base.__dict__[attr]
            break
    else:
        return type_exprs.Any()

    if isinstance(raw, staticmethod):
        return CallableRef(raw.__func__, bound_self=None)
    if isinstance(raw, classmethod):
        # TODO: this should bind to the class (type(receiver)), not a ValueId - bound_self
        # doesn't currently have a way to express "bound to a class" rather than a value.
        return CallableRef(raw.__func__, bound_self=None)
    if callable(raw):
        return CallableRef(raw, bound_self=receiver)
    if hasattr(raw, "__get__"):
        return type_exprs.Any()

    return resolve_live_object_type(raw)


def _resolve_nn_module_attr(cls: type, attr: str, receiver: ValueId) -> TracerType:
    raise NotImplementedError


def resolve_live_object_type(obj: object) -> TracerType:
    """
    Return the type of a global value.
    """

    if isinstance(obj, types.ModuleType):
        return ModuleRef(obj)
    elif isinstance(obj, type):
        return ClassObject(obj) 
    elif isinstance(obj, types.FunctionType):
        return CallableRef(obj, bound_self=None)
    else:
        return InstanceOf(type(obj))


def _find_predecessors(func: TracedFunction1) -> PredsDict:
    """
    Build a map of predecessors for each block. Returns a dict keyed by target BlockId, where the
    value is a list of (source BlockId, BlockTarget).
    """

    preds: dict[BlockId, list[tuple[BlockId, BlockTarget]]] = {
        b.id:[] for b in func.blocks
    }

    for block in func.blocks:
        term = block.terminator

        def add_pred(target: BlockTarget):
            preds[target.block].append((block.id, target))

        match term:
            case Branch():
                add_pred(term.false_target)
                add_pred(term.true_target)
            case Jump():
                add_pred(term.target)
            case Return():
                pass
            case Trap():
                pass
        
    return preds


def _infer_op_result_types(
        op: Op, 
        in_types: list[TracerType],
        func: TracedFunction1,
    ) -> list[TracerType]:
    match op.kind:
        case OpKind.CONST:
            assert(isinstance(op.payload, ConstPayload))
            return [_resolve_const_type(func.consts[op.payload.id])]
        case OpKind.GLOBAL:
            assert(isinstance(op.payload, GlobalPayload))
            return [resolve_live_object_type(func.globals[op.payload.id].live)]
        case OpKind.GET_ATTR:
            assert(isinstance(op.payload, AttrPayload))
            return [resolve_getattr_type(in_types[0], op.payload.name, op.args[0])]
        case OpKind.MAKE_TUPLE:
            return [InstanceOf(tuple)]
        case OpKind.MAKE_LIST:
            return [InstanceOf(list)]
        case OpKind.MAKE_DICT:
            return [InstanceOf(dict)]
        case OpKind.MAKE_SET:
            return [InstanceOf(set)]
        case OpKind.MAKE_SLICE:
            return [InstanceOf(slice)]
        case OpKind.TO_BOOL:
            return [InstanceOf(bool)]
        case OpKind.CONTAINS:
            return [InstanceOf(bool)]
        case _:
            return [type_exprs.Any()] * len(op.results)


def _merge_block_param_types(block: Block, preds: PredsDict, types: dict[ValueId, TracerType]) -> bool:
    """
    Update types for block params according the union of the incoming types from each predecessor.
    """

    changed = False
    incoming_targets: list[BlockTarget] = list(target for (_, target) in preds[block.id])

    for param_index, param in enumerate(block.params):
        incoming_types = (types.get(target.args[param_index], Bottom()) for target in incoming_targets)
        merged_type = functools.reduce(merge_type_expr, incoming_types)

        if types.get(param.id, Bottom()) != merged_type:
            changed = True
            types[param.id] = merged_type

    return changed


def _resolve_const_type(const: Constant) -> TracerType:
    """
    Return the type of a constant value.
    """

    # TODO Is this sufficient?
    return InstanceOf(type(const.value))


def _bind_func_params[T](
    func: TracedFunction1,
    args: tuple[T, ...] | None,
    kwargs: dict[str, T] | None,
) -> list[T | None]:

    # TODO Default value handling

    bound: list[T | None] = [None] * len(func.params)

    next_arg = 0
    consumed_kwargs: set[str] = set()

    for i, param in enumerate(func.params):
        match param.kind:
            case ParameterKind.POSITIONAL_ONLY:
                if args is not None:
                    bound[i] = args[next_arg]
                    next_arg += 1
            case ParameterKind.POSITIONAL_OR_KEYWORD:
                if args is not None and next_arg < len(args):
                    bound[i] = args[next_arg]
                    next_arg += 1
                elif kwargs is not None and param.name in kwargs:
                    bound[i] = kwargs[param.name]
                    consumed_kwargs.add(param.name)
            case ParameterKind.VAR_POSITIONAL:
                if args is not None:
                    # TODO Typing for varargs?
                    next_arg = len(args)
            case ParameterKind.KEYWORD_ONLY:
                if kwargs is not None and param.name in kwargs:
                    bound[i] = kwargs[param.name]
                    consumed_kwargs.add(param.name)
            case ParameterKind.VAR_KEYWORD:
                if kwargs is not None:
                    # TODO typing for kwargs?
                    consumed_kwargs = set(kwargs.keys())

    # Sanity check bindings
    if args is not None and len(args) != next_arg:
        raise RuntimeError("Positional arg count mismatch.")

    if kwargs is not None and consumed_kwargs != set(kwargs.keys()):
        raise RuntimeError("Kwarg mismatch.")

    return bound


def _update_arg_types(
    func: TracedFunction1,
    args: tuple[TracerType, ...] | None,
    kwargs: dict[str, TracerType] | None,
) -> bool:
    """
    Merge types for function arguments with the given args.
    """

    arg_types = _bind_func_params(func, args, kwargs)
    changed = False

    for param, arg_type in zip(func.params, arg_types):
        if arg_type is not None:
            old_type = func.value_types.get(param.id, Bottom())
            new_type = merge_type_expr(old_type, arg_type)
            changed = changed or (old_type != new_type)
            func.value_types[param.id] = new_type

    return changed