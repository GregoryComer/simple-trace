from typing import Any

from simple_trace.ir.block import Block, BlockTarget, Branch, Jump, Return, Trap
from simple_trace.ir.ids import BlockId, ValueId
from simple_trace.ir.ir import Constant, Global
from simple_trace.ir.op import ConstPayload, GlobalPayload, Op, OpKind
from simple_trace.ir.type_exprs import ClassObject, InstanceOf, ModuleRef, merge_type_expr
from simple_trace.tracer.type_exprs import TracedFunction1, TracerType

import functools
import types

type PredsDict = dict[BlockId, list[tuple[BlockId, BlockTarget]]]


def infer_types(func: TracedFunction1) -> dict[ValueId, TracerType]:
    """
    Generate type metadata for a given traced function.
    """

    types: dict[ValueId, TracerType] = {}
    preds = _find_predecessors(func)
    worklist: set[BlockId] = { func.entry_block }
    visited: set[BlockId] = set()

    while worklist:
        block_id = worklist.pop()
        block = func.blocks[block_id]

        changed = _merge_block_param_types(block, preds, types)

        if block_id in visited and not changed:
            continue
        visited.add(block_id)

        for op in block.ops:
            in_types = [types[arg] for arg in op.args]
            result_types: list[TracerType] = _infer_op_result_types(op, in_types, func)

            assert len(result_types) == len(op.results)
            for result_id, result_type in zip(op.results, result_types):
                types[result_id] = result_type
        
        worklist.update(block.successors())

    return types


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
            return [_resolve_global_type(func.globals[op.payload.id])]
            pass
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
            return [Any()] * len(op.results)


def _merge_block_param_types(block: Block, preds: PredsDict, types: dict[ValueId, TracerType]) -> bool:
    """
    Update types for block params according the union of the incoming types from each predecessor.
    """

    changed = False
    incoming_targets: list[BlockTarget] = list(target for (_, target) in preds[block.id])

    for param_index, param in enumerate(block.params):
        incoming_types = (types[target.args[param_index]] for target in incoming_targets)
        merged_type = functools.reduce(merge_type_expr, incoming_types)

        if types[param.id] != merged_type:
            changed = True
            types[param.id] = merged_type

    return changed


def _resolve_const_type(const: Constant) -> TracerType:
    """
    Return the type of a constant value.
    """

    # TODO Is this sufficient?
    return InstanceOf(type(const.value))


def _resolve_global_type(global_obj: Global) -> TracerType:
    """
    Return the type of a global value.
    """

    if isinstance(global_obj.live, types.ModuleType):
        return ModuleRef(global_obj.live)
    elif isinstance(global_obj.live, type):
        return ClassObject(global_obj.live) 
    else:
        return InstanceOf(type(global_obj.live))
