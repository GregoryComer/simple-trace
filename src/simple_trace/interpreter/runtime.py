from __future__ import annotations

import builtins as py_builtins
import itertools
import operator
import types
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from simple_trace.ir.block import Block, BlockTarget, Branch, Jump, Return, Trap
from simple_trace.ir.ids import BlockId, ConstId, FuncId, GlobalId, ValueId
from simple_trace.ir.ir import (
    GlobalSource,
    ParameterKind,
)
from simple_trace.ir.op import (
    AttrPayload,
    BinaryOpKind,
    BinaryOpPayload,
    CellPayload,
    CompareOpKind,
    CompareOpPayload,
    ConstPayload,
    ContainsPayload,
    DynamicCallExPayload,
    DynamicCallPayload,
    GlobalPayload,
    Op,
    OpKind,
    UnpackExPayload,
)
from simple_trace.tracer.py312.early_ir import Global1, TracedFunction1, TracedProgram1

"""
Test interpreter. Note that this interpreter exists primarily for progressive testing 
of the IR. The output IR must be interpretable by a standalone runtime.
"""

class InterpreterTrap(RuntimeError):
    pass


_UNBOUND_CELL = object()


@dataclass(slots=True)
class _Cell:
    value: Any = _UNBOUND_CELL


@dataclass(slots=True)
class _Frame:
    func: TracedFunction1
    values: dict[ValueId, Any]
    cells: list[_Cell]
    block_id: BlockId
    block_args: tuple[Any, ...]


@dataclass(slots=True)
class _InterpretedFunction:
    interpreter: Interpreter
    func: TracedFunction1
    closure: tuple[_Cell, ...]
    pos_defaults: tuple[Any, ...]
    kw_defaults: dict[str, Any]
    annotations: Any

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.interpreter._call_function(
            self.func,
            args,
            kwargs,
            closure=self.closure,
            pos_defaults=self.pos_defaults,
            kw_defaults=self.kw_defaults,
        )


class Interpreter:
    def __init__(
        self,
        program: TracedProgram1,
        *,
        globals_env: dict[str, Any] | None = None,
        builtins_env: dict[str, Any] | None = None,
        allowed_callables: Iterable[Any] | None = None,
    ) -> None:
        self.program = program
        self.globals_env = globals_env if globals_env is not None else {}
        if builtins_env is None:
            self.builtins_env = vars(py_builtins)
        else:
            self.builtins_env = builtins_env
        self._builtin_callable_keys = {
            self._callable_key(value)
            for value in self.builtins_env.values()
            if callable(value)
        }
        self._allowed_callable_keys = {
            self._callable_key(value)
            for value in (allowed_callables or ())
            if callable(value)
        }

        self._functions_by_id: dict[FuncId, TracedFunction1] = {}
        self._functions_by_name: dict[str, TracedFunction1] = {}
        self._blocks_by_func: dict[FuncId, dict[BlockId, Block]] = {}
        self._consts_by_func: dict[FuncId, dict[ConstId, Any]] = {}
        self._globals_by_func: dict[FuncId, dict[GlobalId, Global1]] = {}
        self._lowered_code_by_code: dict[types.CodeType, TracedFunction1] = {}
        self._next_dynamic_func_id = 0

        for func in program.functions.values():
            self._register_function(func)
            self._next_dynamic_func_id = max(self._next_dynamic_func_id, int(func.id) + 1)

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
        return self._call_function(func, args, kwargs or {})

    def _call_function(
        self,
        func: TracedFunction1,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        closure: tuple[_Cell, ...] = (),
        pos_defaults: tuple[Any, ...] = (),
        kw_defaults: dict[str, Any] | None = None,
    ) -> Any:
        bound_values = self._bind_arguments(func, args, kwargs, pos_defaults, kw_defaults or {})
        frame = _Frame(
            func=func,
            values=bound_values,
            cells=self._make_cells(func, bound_values, closure),
            block_id=func.entry_block,
            block_args=(),
        )
        return self._run_frame(frame)

    def _register_function(self, func: TracedFunction1) -> None:
        if func.id in self._functions_by_id:
            raise ValueError(f"Duplicate function id {func.id}")
        if func.qualname in self._functions_by_name:
            raise ValueError(f"Duplicate function qualname {func.qualname!r}")

        self._functions_by_id[func.id] = func
        self._functions_by_name[func.qualname] = func
        self._blocks_by_func[func.id] = {block.id: block for block in func.blocks}
        self._consts_by_func[func.id] = {const.id: const.value for const in func.consts}
        self._globals_by_func[func.id] = {glob.id: glob for glob in func.globals}

    def _register_dynamic_function(self, func: TracedFunction1) -> TracedFunction1:
        assigned = replace(func, id=FuncId(self._next_dynamic_func_id))
        self._next_dynamic_func_id += 1

        self._functions_by_id[assigned.id] = assigned
        self._functions_by_name.setdefault(assigned.qualname, assigned)
        self._blocks_by_func[assigned.id] = {block.id: block for block in assigned.blocks}
        self._consts_by_func[assigned.id] = {const.id: const.value for const in assigned.consts}
        self._globals_by_func[assigned.id] = {glob.id: glob for glob in assigned.globals}
        return assigned

    def run_method(
        self,
        method_name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        return self.run_function(method_name, args, kwargs)

    def _resolve_function(self, fn: FuncId | str) -> TracedFunction1:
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

        if op.kind == OpKind.GET_CELL_REF:
            payload = self._expect_payload(op, CellPayload)
            self._store_single_result(frame, op, self._get_cell(frame, payload.index))
            return

        if op.kind == OpKind.LOAD_CELL:
            payload = self._expect_payload(op, CellPayload)
            self._store_single_result(frame, op, self._read_cell(frame, payload.index))
            return

        if op.kind == OpKind.STORE_CELL:
            payload = self._expect_payload(op, CellPayload)
            (arg,) = op.args
            value = self._get_value(frame, arg)
            self._get_cell(frame, payload.index).value = value
            if len(op.results) == 1:
                frame.values[op.results[0]] = value
            elif op.results:
                raise RuntimeError(f"STORE_CELL expected zero or one result, got {len(op.results)}")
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

        if op.kind == OpKind.DYNAMIC_CALL:
            payload = self._expect_payload(op, DynamicCallPayload)
            callee, argv = self._resolve_call(frame, op)
            kw_count = len(payload.kw_names)
            if kw_count > len(argv):
                raise RuntimeError(
                    f"DYNAMIC_CALL keyword payload has {kw_count} names for only {len(argv)} values"
                )
            positional = argv[:-kw_count] if kw_count else argv
            keyword_vals = argv[-kw_count:] if kw_count else ()
            kwargs = dict(zip(payload.kw_names, keyword_vals))
            self._store_single_result(frame, op, self._invoke_callable(callee, positional, kwargs))
            return
        if op.kind == OpKind.DYNAMIC_CALL_EX:
            self._expect_payload(op, DynamicCallExPayload)
            callee, args_pack, kwargs_map = self._resolve_call_ex(frame, op)
            self._store_single_result(frame, op, self._invoke_callable(callee, args_pack, kwargs_map))
            return
        if op.kind == OpKind.MAKE_FUNCTION:
            self._store_single_result(frame, op, self._make_function(frame, op))
            return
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
            OpKind.STATIC_CALL,
            OpKind.STATIC_CALL_EX,
        }:
            raise NotImplementedError(f"{op.kind} interpretation is not supported yet")

        raise NotImplementedError(f"Unsupported op kind {op.kind}")

    def _store_single_result(self, frame: _Frame, op: Op, value: Any) -> None:
        if len(op.results) != 1:
            raise RuntimeError(f"{op.kind} expected exactly one result, got {len(op.results)}")
        frame.values[op.results[0]] = value

    def _resolve_call(self, frame: _Frame, op: Op) -> tuple[Any, tuple[Any, ...]]:
        if not op.args:
            raise RuntimeError("DYNAMIC_CALL op has no callee operand")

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
                f"DYNAMIC_CALL_EX expected 2 or 3 operands, got {len(op.args)}"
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

    def _invoke_callable(self, callee: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if isinstance(callee, _InterpretedFunction):
            return callee(*args, **kwargs)

        traced_call = self._resolve_traced_python_callable(callee, args)
        if traced_call is not None:
            func, traced_args = traced_call
            return self._call_function(func, traced_args, kwargs)

        if self._is_allowed_native_callable(callee):
            return callee(*args, **kwargs)

        raise InterpreterTrap(f"Unsupported call target: {self._callable_name(callee)}")

    def _resolve_traced_python_callable(
        self,
        callee: Any,
        args: tuple[Any, ...],
    ) -> tuple[TracedFunction1, tuple[Any, ...]] | None:
        if isinstance(callee, types.FunctionType):
            func = self._lookup_traced_python_function(callee)
            if func is not None:
                return func, args

        if isinstance(callee, types.MethodType) and isinstance(callee.__func__, types.FunctionType):
            func = self._lookup_traced_python_function(callee.__func__)
            if func is not None:
                return func, (callee.__self__, *args)

        return None

    def _lookup_traced_python_function(self, py_func: types.FunctionType) -> TracedFunction1 | None:
        code = py_func.__code__
        for func in self._functions_by_id.values():
            if (
                func.qualname == py_func.__qualname__
                and func.filename == code.co_filename
                and func.firstlineno == code.co_firstlineno
            ):
                return func
        return None

    def _is_allowed_native_callable(self, callee: Any) -> bool:
        if not callable(callee):
            return False
        key = self._callable_key(callee)
        return key in self._builtin_callable_keys or key in self._allowed_callable_keys

    def _callable_key(self, callee: Any) -> int:
        if isinstance(callee, types.MethodType):
            return id(callee.__func__)
        return id(callee)

    def _callable_name(self, callee: Any) -> str:
        module = getattr(callee, "__module__", None)
        qualname = getattr(callee, "__qualname__", None)
        if module and qualname:
            return f"{module}.{qualname}"
        if qualname:
            return qualname
        return repr(callee)

    def _make_function(self, frame: _Frame, op: Op) -> _InterpretedFunction:
        if len(op.args) != 5:
            raise RuntimeError(f"MAKE_FUNCTION expected 5 operands, got {len(op.args)}")

        # Technically, this code doesn't distinguish between int and FuncId.
        # This is sound, so long as the original bytecode is... But ideally
        # we'ed introduce a runtime type (not just newtype) for fund IDs.
        func_id = self._get_value(frame, op.args[0])
        pos_defaults = self._get_value(frame, op.args[1])
        kw_defaults = self._get_value(frame, op.args[2])
        annotations = self._get_value(frame, op.args[3])
        freevars = self._get_value(frame, op.args[4])

        if not isinstance(func_id, int):
            raise TypeError(f"MAKE_FUNCTION expected a FuncId (int), got {type(func_id).__name__}")

        if pos_defaults is None:
            normalized_pos_defaults: tuple[Any, ...] = ()
        else:
            normalized_pos_defaults = tuple(pos_defaults)

        if kw_defaults is None:
            normalized_kw_defaults: dict[str, Any] = {}
        else:
            normalized_kw_defaults = dict(kw_defaults)

        if freevars is None:
            closure: tuple[_Cell, ...] = ()
        else:
            closure = tuple(freevars)
            for cell in closure:
                if not isinstance(cell, _Cell):
                    raise TypeError(
                        f"MAKE_FUNCTION closure expected cell refs, got {type(cell).__name__}"
                    )

        return _InterpretedFunction(
            interpreter=self,
            func=self._functions_by_id[func_id],
            closure=closure,
            pos_defaults=normalized_pos_defaults,
            kw_defaults=normalized_kw_defaults,
            annotations=annotations,
        )

    def _lower_code_object(self, code: types.CodeType) -> TracedFunction1:
        try:
            return self._lowered_code_by_code[code]
        except KeyError:
            pass

        from simple_trace.tracer.py312.lower import lower

        program = lower(
            code,
            live_globals=self.globals_env,
            live_builtins=self.builtins_env,
        )
        lowered = program.functions[program.entry_function]
        registered = self._register_dynamic_function(lowered)
        self._lowered_code_by_code[code] = registered
        return registered

    def _get_cell(self, frame: _Frame, index: int) -> _Cell:
        try:
            return frame.cells[index]
        except IndexError as exc:
            raise IndexError(
                f"Cell %{index} is not available in function {frame.func.qualname}"
            ) from exc

    def _read_cell(self, frame: _Frame, index: int) -> Any:
        cell = self._get_cell(frame, index)
        if cell.value is _UNBOUND_CELL:
            raise NameError(f"cannot access unbound cell {index} in {frame.func.qualname}")
        return cell.value

    def _make_cells(
        self,
        func: TracedFunction1,
        values: dict[ValueId, Any],
        closure: tuple[_Cell, ...],
    ) -> list[_Cell]:
        cell_count = max(self._cell_count(func), len(closure))
        cells = [_Cell() for _ in range(cell_count)]

        if closure:
            freevar_count = len(func.freevars) if func.freevars else len(closure)
            if len(closure) != freevar_count:
                raise TypeError(
                    f"{func.qualname} expected {freevar_count} closure cells, got {len(closure)}"
                )
            start = cell_count - freevar_count
            for offset, cell in enumerate(closure):
                cells[start + offset] = cell

        for param in func.params:
            if param.cell_slot is not None:
                cells[param.cell_slot].value = values[param.id]

        return cells

    def _cell_count(self, func: TracedFunction1) -> int:
        max_cell = -1

        for param in func.params:
            if param.cell_slot is not None:
                max_cell = max(max_cell, param.cell_slot)

        for block in func.blocks:
            for op in block.ops:
                if isinstance(op.payload, CellPayload):
                    max_cell = max(max_cell, op.payload.index)

        return max_cell + 1

    def _expect_payload(self, op: Op, ty: type[Any]) -> Any:
        if not isinstance(op.payload, ty):
            raise TypeError(f"{op.kind} expected payload {ty.__name__}, got {type(op.payload).__name__}")
        return op.payload

    def _bind_arguments(
        self,
        func: TracedFunction1,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        pos_defaults: tuple[Any, ...] = (),
        kw_defaults: dict[str, Any] | None = None,
    ) -> dict[ValueId, Any]:
        values: dict[ValueId, Any] = {}
        remaining_args = list(args)
        remaining_kwargs = dict(kwargs)
        kw_defaults = kw_defaults or {}

        positional_params = [
            param
            for param in func.params
            if param.kind
            in {
                ParameterKind.POSITIONAL_ONLY,
                ParameterKind.POSITIONAL_OR_KEYWORD,
            }
        ]
        default_start = len(positional_params) - len(pos_defaults)
        positional_defaults = {
            param.name: pos_defaults[i - default_start]
            for i, param in enumerate(positional_params)
            if i >= default_start
        }

        for param in func.params:
            match param.kind:
                case ParameterKind.POSITIONAL_ONLY:
                    if remaining_args:
                        values[param.id] = remaining_args.pop(0)
                    elif param.name in remaining_kwargs:
                        raise TypeError(f"{func.qualname}() got positional-only arg {param.name!r} as keyword")
                    elif param.name in positional_defaults:
                        values[param.id] = positional_defaults[param.name]
                    else:
                        raise TypeError(f"{func.qualname}() missing required positional-only arg {param.name!r}")

                case ParameterKind.POSITIONAL_OR_KEYWORD:
                    if remaining_args:
                        values[param.id] = remaining_args.pop(0)
                    elif param.name in remaining_kwargs:
                        values[param.id] = remaining_kwargs.pop(param.name)
                    elif param.name in positional_defaults:
                        values[param.id] = positional_defaults[param.name]
                    else:
                        raise TypeError(f"{func.qualname}() missing required argument {param.name!r}")

                case ParameterKind.KEYWORD_ONLY:
                    if param.name in remaining_kwargs:
                        values[param.id] = remaining_kwargs.pop(param.name)
                    elif param.name in kw_defaults:
                        values[param.id] = kw_defaults[param.name]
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
