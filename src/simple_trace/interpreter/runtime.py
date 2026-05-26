from __future__ import annotations

import builtins as py_builtins
import itertools
import operator
from dataclasses import dataclass
from typing import Any

from simple_trace.ir.block import Block, BlockTarget, Branch, Jump, Return, Trap
from simple_trace.ir.ids import BlockId, ConstId, FuncId, GlobalId, ValueId
from simple_trace.ir.ir import (
    FunctionParam,
    Global,
    GlobalSource,
    ParameterKind,
    TracedFunction,
    TracedProgram,
)
from simple_trace.ir.op import (
    AttrPayload,
    BinaryOpKind,
    BinaryOpPayload,
    CallPayload,
    CompareOpKind,
    CompareOpPayload,
    ConstPayload,
    ContainsPayload,
    GlobalPayload,
    Op,
    OpKind,
    UnpackExPayload,
)


class InterpreterTrap(RuntimeError):
    pass


@dataclass(slots=True)
class _Frame:
    func: TracedFunction
    values: dict[ValueId, Any]
    block_id: BlockId
    block_args: tuple[Any, ...]


class Interpreter:
    def __init__(
        self,
        program: TracedProgram,
        *,
        globals_env: dict[str, Any] | None = None,
        builtins_env: dict[str, Any] | None = None,
    ) -> None:
        self.program = program
        self.globals_env = globals_env if globals_env is not None else {}
        if builtins_env is None:
            self.builtins_env = vars(py_builtins)
        else:
            self.builtins_env = builtins_env

        self._functions_by_id: dict[FuncId, TracedFunction] = {}
        self._functions_by_name: dict[str, TracedFunction] = {}
        self._blocks_by_func: dict[FuncId, dict[BlockId, Block]] = {}
        self._consts_by_func: dict[FuncId, dict[ConstId, Any]] = {}
        self._globals_by_func: dict[FuncId, dict[GlobalId, Global]] = {}

        for func in program.functions:
            if func.id in self._functions_by_id:
                raise ValueError(f"Duplicate function id {func.id}")
            if func.qualname in self._functions_by_name:
                raise ValueError(f"Duplicate function qualname {func.qualname!r}")

            self._functions_by_id[func.id] = func
            self._functions_by_name[func.qualname] = func
            self._blocks_by_func[func.id] = {block.id: block for block in func.blocks}
            self._consts_by_func[func.id] = {const.id: const.value for const in func.consts}
            self._globals_by_func[func.id] = {glob.id: glob for glob in func.globals}

    def run_entry(
        self,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        return self.run_function(self.program.entry_function, args, kwargs)

    def run_function(
        self,
        fn: FuncId | str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        func = self._resolve_function(fn)
        bound_values = self._bind_arguments(func, args, kwargs or {})
        frame = _Frame(
            func=func,
            values=bound_values,
            block_id=func.entry_block,
            block_args=(),
        )
        return self._run_frame(frame)

    def run_method(
        self,
        method_name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        return self.run_function(method_name, args, kwargs)

    def _resolve_function(self, fn: FuncId | str) -> TracedFunction:
        if isinstance(fn, str):
            try:
                return self._functions_by_name[fn]
            except KeyError as exc:
                raise KeyError(f"Unknown function {fn!r}") from exc
        try:
            return self._functions_by_id[fn]
        except KeyError as exc:
            raise KeyError(f"Unknown function id {fn!r}") from exc

    def _run_frame(self, frame: _Frame) -> Any:
        while True:
            block = self._blocks_by_func[frame.func.id][frame.block_id]
            self._bind_block_params(frame, block, frame.block_args)

            for op in block.ops:
                self._execute_op(frame, op)

            terminator = block.terminator
            if isinstance(terminator, Jump):
                frame.block_id, frame.block_args = self._jump_target(frame, terminator.target)
                continue
            if isinstance(terminator, Branch):
                cond = self._get_value(frame, terminator.cond)
                target = terminator.true_target if cond else terminator.false_target
                frame.block_id, frame.block_args = self._jump_target(frame, target)
                continue
            if isinstance(terminator, Return):
                return self._get_value(frame, terminator.value)
            if isinstance(terminator, Trap):
                payload = None if terminator.payload is None else self._get_value(frame, terminator.payload)
                raise InterpreterTrap(f"{terminator.reason}: {payload!r}")

            raise NotImplementedError(f"Unsupported terminator type {type(terminator).__name__}")

    def _bind_block_params(self, frame: _Frame, block: Block, block_args: tuple[Any, ...]) -> None:
        if len(block.params) != len(block_args):
            raise RuntimeError(
                f"Block {block.id} expected {len(block.params)} args, got {len(block_args)}"
            )
        for param, arg in zip(block.params, block_args):
            frame.values[param.id] = arg

    def _jump_target(self, frame: _Frame, target: BlockTarget) -> tuple[BlockId, tuple[Any, ...]]:
        return target.block, tuple(self._get_value(frame, value_id) for value_id in target.args)

    def _get_value(self, frame: _Frame, value_id: ValueId) -> Any:
        try:
            return frame.values[value_id]
        except KeyError as exc:
            raise KeyError(
                f"Value %{value_id} is not available in block {frame.block_id} of {frame.func.qualname}"
            ) from exc

    def _execute_op(self, frame: _Frame, op: Op) -> None:
        if op.kind == OpKind.CONST:
            payload = self._expect_payload(op, ConstPayload)
            self._store_single_result(frame, op, self._consts_by_func[frame.func.id][payload.id])
            return

        if op.kind == OpKind.GLOBAL:
            payload = self._expect_payload(op, GlobalPayload)
            binding = self._globals_by_func[frame.func.id][payload.id]

            match binding.source:
                case GlobalSource.GLOBAL:
                    try:
                        value = self.globals_env[binding.name]
                    except KeyError as exc:
                        raise KeyError(
                            f"Global {binding.name!r} was captured as a global binding but is missing at runtime"
                        ) from exc
                case GlobalSource.BUILTIN:
                    try:
                        value = self.builtins_env[binding.name]
                    except KeyError as exc:
                        raise KeyError(
                            f"Global {binding.name!r} was captured as a builtin binding but is missing at runtime"
                        ) from exc
                case _:
                    raise NotImplementedError(f"Unsupported global source {binding.source}")

            self._store_single_result(frame, op, value)
            return

        if op.kind == OpKind.TO_BOOL:
            (arg,) = op.args
            self._store_single_result(frame, op, bool(self._get_value(frame, arg)))
            return

        if op.kind == OpKind.BINARY_OP:
            payload = self._expect_payload(op, BinaryOpPayload)
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            self._store_single_result(frame, op, self._eval_binary_op(payload.op, lhs, rhs))
            return

        if op.kind == OpKind.INPLACE_OP:
            payload = self._expect_payload(op, BinaryOpPayload)
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            self._store_single_result(frame, op, self._eval_inplace_op(payload.op, lhs, rhs))
            return

        if op.kind == OpKind.COMPARE_OP:
            payload = self._expect_payload(op, CompareOpPayload)
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            self._store_single_result(frame, op, self._eval_compare_op(payload.op, lhs, rhs))
            return
        
        if op.kind == OpKind.CONTAINS:
            payload = self._expect_payload(op, ContainsPayload)
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            result = lhs not in rhs if payload.invert else lhs in rhs
            self._store_single_result(frame, op, result)
            return

        if op.kind == OpKind.GET_ITEM:
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            self._store_single_result(frame, op, lhs[rhs])
            return

        if op.kind == OpKind.GET_ITER:
            (arg,) = op.args
            self._store_single_result(frame, op, iter(self._get_value(frame, arg)))
            return

        if op.kind == OpKind.ITER_NEXT:
            if len(op.args) != 1:
                raise RuntimeError("ITER_NEXT expects exactly one input")
            if len(op.results) != 2:
                raise RuntimeError("ITER_NEXT expects exactly two results")

            iterator = self._get_value(frame, op.args[0])
            try:
                item = next(iterator)
                frame.values[op.results[0]] = True
                frame.values[op.results[1]] = item
            except StopIteration:
                frame.values[op.results[0]] = False
                frame.values[op.results[1]] = None
            return

        if op.kind == OpKind.UNPACK_SEQUENCE:
            if len(op.args) != 1:
                raise RuntimeError("UNPACK_SEQUENCE expects exactly one input")
            seq = self._get_value(frame, op.args[0])
            unpacked = tuple(seq)
            if len(unpacked) != len(op.results):
                raise ValueError(
                    f"Cannot unpack sequence of length {len(unpacked)} into {len(op.results)} values"
                )
            for value_id, value in zip(op.results, unpacked):
                frame.values[value_id] = value
            return

        if op.kind == OpKind.UNPACK_EX:
            if len(op.args) != 1:
                raise RuntimeError("UNPACK_EX expects exactly one input")

            payload = self._expect_payload(op, UnpackExPayload)
            seq = tuple(self._get_value(frame, op.args[0]))

            expected_results = payload.before + 1 + payload.after
            if len(op.results) != expected_results:
                raise RuntimeError(
                    f"UNPACK_EX expected {expected_results} results, got {len(op.results)}"
                )

            if len(seq) < payload.before + payload.after:
                raise ValueError(
                    "Cannot unpack sequence: not enough values for UNPACK_EX"
                )

            prefix = seq[:payload.before]
            if payload.after:
                suffix = seq[-payload.after:]
                middle = list(seq[payload.before:-payload.after])
            else:
                suffix = ()
                middle = list(seq[payload.before:])

            values = (*prefix, middle, *suffix)
            for value_id, value in zip(op.results, values):
                frame.values[value_id] = value
            return

        if op.kind == OpKind.MAKE_TUPLE:
            self._store_single_result(frame, op, tuple(self._get_value(frame, arg) for arg in op.args))
            return

        if op.kind == OpKind.MAKE_LIST:
            self._store_single_result(frame, op, [self._get_value(frame, arg) for arg in op.args])
            return

        if op.kind == OpKind.MAKE_DICT:
            chunked_args = itertools.batched((self._get_value(frame, arg) for arg in op.args), 2)
            self._store_single_result(frame, op, {k:v for k,v in chunked_args})
            return

        if op.kind == OpKind.MAKE_SET:
            self._store_single_result(frame, op, {self._get_value(frame, arg) for arg in op.args})
            return

        if op.kind == OpKind.MAKE_SLICE:
            args = tuple(self._get_value(frame, arg) for arg in op.args)
            self._store_single_result(frame, op, slice(*args))
            return

        if op.kind == OpKind.LEN:
            (arg,) = op.args
            self._store_single_result(frame, op, len(self._get_value(frame, arg)))
            return

        if op.kind == OpKind.TYPE_OF:
            (arg,) = op.args
            self._store_single_result(frame, op, type(self._get_value(frame, arg)))
            return

        if op.kind == OpKind.ISINSTANCE:
            lhs = self._get_value(frame, op.args[0])
            rhs = self._get_value(frame, op.args[1])
            self._store_single_result(frame, op, isinstance(lhs, rhs))
            return

        if op.kind == OpKind.CALL:
            payload = self._expect_payload(op, CallPayload) if op.payload is not None else CallPayload()
            callee, argv = self._resolve_call(frame, op)
            kw_count = len(payload.kw_names)
            if kw_count > len(argv):
                raise RuntimeError(
                    f"CALL keyword payload has {kw_count} names for only {len(argv)} values"
                )
            positional = argv[:-kw_count] if kw_count else argv
            keyword_vals = argv[-kw_count:] if kw_count else ()
            kwargs = dict(zip(payload.kw_names, keyword_vals))
            self._store_single_result(frame, op, callee(*positional, **kwargs))
            return
        if op.kind == OpKind.CALL_EX:
            callee, args_pack, kwargs_map = self._resolve_call_ex(frame, op)
            self._store_single_result(frame, op, callee(*args_pack, **kwargs_map))
            return
        if op.kind == OpKind.CALL_EXTERN:
            raise NotImplementedError("CALL_EXTERN interpretation is not supported yet")
        if op.kind == OpKind.GET_ATTR:
            payload = self._expect_payload(op, AttrPayload)
            (arg,) = op.args
            self._store_single_result(frame, op, getattr(self._get_value(frame, arg), payload.name))
            return
        if op.kind == OpKind.SET_ATTR:
            payload = self._expect_payload(op, AttrPayload)
            obj = self._get_value(frame, op.args[0])
            value = self._get_value(frame, op.args[1])
            setattr(obj, payload.name, value)
            return
        if op.kind == OpKind.SET_ITEM:
            container = self._get_value(frame, op.args[0])
            key = self._get_value(frame, op.args[1])
            value = self._get_value(frame, op.args[2])
            container[key] = value
            return
        if op.kind == OpKind.DICT_MERGE:
            base = dict(self._get_value(frame, op.args[0]))
            mapping = self._get_value(frame, op.args[1])
            for k, v in mapping.items():
                base[k] = v
            self._store_single_result(frame, op, base)
            return
        if op.kind == OpKind.DICT_UPDATE:
            base = dict(self._get_value(frame, op.args[0]))
            mapping = self._get_value(frame, op.args[1])
            base.update(mapping)
            self._store_single_result(frame, op, base)
            return
        if op.kind == OpKind.LIST_EXTEND:
            base = list(self._get_value(frame, op.args[0]))
            iterable = self._get_value(frame, op.args[1])
            base.extend(iterable)
            self._store_single_result(frame, op, base)
            return
        if op.kind == OpKind.LIST_APPEND:
            base = list(self._get_value(frame, op.args[0]))
            value = self._get_value(frame, op.args[1])
            base.append(value)
            self._store_single_result(frame, op, base)
            return
        if op.kind == OpKind.SET_UPDATE:
            base = set(self._get_value(frame, op.args[0]))
            iterable = self._get_value(frame, op.args[1])
            base.update(iterable)
            self._store_single_result(frame, op, base)
            return
        if op.kind == OpKind.SET_ADD:
            base = set(self._get_value(frame, op.args[0]))
            value = self._get_value(frame, op.args[1])
            base.add(value)
            self._store_single_result(frame, op, base)
            return
        if op.kind in {
            OpKind.DEL_ATTR,
            OpKind.DEL_ITEM,
            OpKind.UNARY_OP,
            OpKind.MAKE_FUNCTION,
        }:
            raise NotImplementedError(f"{op.kind} interpretation is not supported yet")

        raise NotImplementedError(f"Unsupported op kind {op.kind}")

    def _store_single_result(self, frame: _Frame, op: Op, value: Any) -> None:
        if len(op.results) != 1:
            raise RuntimeError(f"{op.kind} expected exactly one result, got {len(op.results)}")
        frame.values[op.results[0]] = value

    def _resolve_call(self, frame: _Frame, op: Op) -> tuple[Any, tuple[Any, ...]]:
        if not op.args:
            raise RuntimeError("CALL op has no callee operand")

        callee = self._get_value(frame, op.args[0])

        # Current lowerer shape is temporarily `(callable, [arg_ids...])`.
        # Support that, while also accepting a future flat `(callable, *arg_ids)` form.
        if len(op.args) == 2 and isinstance(op.args[1], (list, tuple)):
            argv = tuple(self._get_value(frame, arg) for arg in op.args[1])
        else:
            argv = tuple(self._get_value(frame, arg) for arg in op.args[1:])

        return callee, argv

    def _resolve_call_ex(self, frame: _Frame, op: Op) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
        if len(op.args) not in (2, 3):
            raise RuntimeError(
                f"CALL_EX expected 2 or 3 operands, got {len(op.args)}"
            )

        callee = self._get_value(frame, op.args[0])
        args_pack = self._get_value(frame, op.args[1])
        if not isinstance(args_pack, tuple):
            args_pack = tuple(args_pack)

        kwargs_map: dict[str, Any]
        if len(op.args) == 3:
            raw_kwargs = self._get_value(frame, op.args[2])
            kwargs_map = dict(raw_kwargs)
        else:
            kwargs_map = {}

        return callee, args_pack, kwargs_map

    def _expect_payload(self, op: Op, ty: type[Any]) -> Any:
        if not isinstance(op.payload, ty):
            raise TypeError(f"{op.kind} expected payload {ty.__name__}, got {type(op.payload).__name__}")
        return op.payload

    def _bind_arguments(
        self,
        func: TracedFunction,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> dict[ValueId, Any]:
        values: dict[ValueId, Any] = {}
        remaining_args = list(args)
        remaining_kwargs = dict(kwargs)

        for param in func.params:
            match param.kind:
                case ParameterKind.POSITIONAL_ONLY:
                    if remaining_args:
                        values[param.id] = remaining_args.pop(0)
                    elif param.name in remaining_kwargs:
                        raise TypeError(f"{func.qualname}() got positional-only arg {param.name!r} as keyword")
                    else:
                        raise TypeError(f"{func.qualname}() missing required positional-only arg {param.name!r}")

                case ParameterKind.POSITIONAL_OR_KEYWORD:
                    if remaining_args:
                        values[param.id] = remaining_args.pop(0)
                    elif param.name in remaining_kwargs:
                        values[param.id] = remaining_kwargs.pop(param.name)
                    else:
                        raise TypeError(f"{func.qualname}() missing required argument {param.name!r}")

                case ParameterKind.KEYWORD_ONLY:
                    if param.name in remaining_kwargs:
                        values[param.id] = remaining_kwargs.pop(param.name)
                    else:
                        raise TypeError(f"{func.qualname}() missing required keyword-only arg {param.name!r}")

                case ParameterKind.VAR_POSITIONAL:
                    values[param.id] = tuple(remaining_args)
                    remaining_args.clear()

                case ParameterKind.VAR_KEYWORD:
                    values[param.id] = dict(remaining_kwargs)
                    remaining_kwargs.clear()

                case _:
                    raise NotImplementedError(f"Unsupported parameter kind {param.kind}")

        if remaining_args:
            raise TypeError(f"{func.qualname}() got unexpected positional arguments")
        if remaining_kwargs:
            raise TypeError(
                f"{func.qualname}() got unexpected keyword arguments: {sorted(remaining_kwargs)}"
            )

        return values

    def _eval_binary_op(self, kind: BinaryOpKind, lhs: Any, rhs: Any) -> Any:
        match kind:
            case BinaryOpKind.ADD:
                return lhs + rhs
            case BinaryOpKind.AND:
                return lhs & rhs
            case BinaryOpKind.FLOOR_DIVIDE:
                return lhs // rhs
            case BinaryOpKind.LSHIFT:
                return lhs << rhs
            case BinaryOpKind.MATMUL:
                return lhs @ rhs
            case BinaryOpKind.MULTIPLY:
                return lhs * rhs
            case BinaryOpKind.REMAINDER:
                return lhs % rhs
            case BinaryOpKind.OR:
                return lhs | rhs
            case BinaryOpKind.POWER:
                return lhs**rhs
            case BinaryOpKind.RSHIFT:
                return lhs >> rhs
            case BinaryOpKind.SUBTRACT:
                return lhs - rhs
            case BinaryOpKind.TRUE_DIVIDE:
                return lhs / rhs
            case BinaryOpKind.XOR:
                return lhs ^ rhs
        raise NotImplementedError(f"Unsupported binary op {kind}")

    def _eval_inplace_op(self, kind: BinaryOpKind, lhs: Any, rhs: Any) -> Any:
        match kind:
            case BinaryOpKind.ADD:
                return operator.iadd(lhs, rhs)
            case BinaryOpKind.AND:
                return operator.iand(lhs, rhs)
            case BinaryOpKind.FLOOR_DIVIDE:
                return operator.ifloordiv(lhs, rhs)
            case BinaryOpKind.LSHIFT:
                return operator.ilshift(lhs, rhs)
            case BinaryOpKind.MATMUL:
                return operator.imatmul(lhs, rhs)
            case BinaryOpKind.MULTIPLY:
                return operator.imul(lhs, rhs)
            case BinaryOpKind.REMAINDER:
                return operator.imod(lhs, rhs)
            case BinaryOpKind.OR:
                return operator.ior(lhs, rhs)
            case BinaryOpKind.POWER:
                return operator.ipow(lhs, rhs)
            case BinaryOpKind.RSHIFT:
                return operator.irshift(lhs, rhs)
            case BinaryOpKind.SUBTRACT:
                return operator.isub(lhs, rhs)
            case BinaryOpKind.TRUE_DIVIDE:
                return operator.itruediv(lhs, rhs)
            case BinaryOpKind.XOR:
                return operator.ixor(lhs, rhs)
        raise NotImplementedError(f"Unsupported inplace op {kind}")

    def _eval_compare_op(self, kind: CompareOpKind, lhs: Any, rhs: Any) -> bool:
        match kind:
            case CompareOpKind.LT:
                return lhs < rhs
            case CompareOpKind.LE:
                return lhs <= rhs
            case CompareOpKind.EQ:
                return lhs == rhs
            case CompareOpKind.NE:
                return lhs != rhs
            case CompareOpKind.GT:
                return lhs > rhs
            case CompareOpKind.GE:
                return lhs >= rhs
            case CompareOpKind.IS:
                return lhs is rhs
            case CompareOpKind.IS_NOT:
                return lhs is not rhs
        raise NotImplementedError(f"Unsupported compare op {kind}")
