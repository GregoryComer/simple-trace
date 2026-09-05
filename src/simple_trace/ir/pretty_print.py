from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .block import Block, BlockParam, BlockTarget, Branch, Jump, Return, Terminator, Trap
from .ids import BlockId, ConstId, ValueId
from .ir import Constant, FunctionFlags, FunctionParam, TracedFunction, TracedProgram
from .op import BinaryOpKind, BinaryOpPayload, ConstPayload, ContainsPayload, DynamicCallPayload, Op
from .provenance import SourcePosition, SourceRange
from .types import IRType


@dataclass(frozen=True, slots=True)
class PrettyPrintOptions:
    show_ids: bool = False
    show_types: bool = False
    show_source_ranges: bool = False
    indent: str = "  "


@dataclass(slots=True)
class _FormatContext:
    options: PrettyPrintOptions
    value_names: dict[ValueId, str]
    block_labels: dict[BlockId, str]
    consts: dict[ConstId, Constant]
    used_names: set[str]


def format_program(
    prog: TracedProgram,
    *,
    options: PrettyPrintOptions | None = None,
) -> str:
    opts = options or PrettyPrintOptions()
    funcs = tuple(prog.functions.values())
    return "\n\n".join(format_function(func, options=opts) for func in funcs)


def format_function(
    func: TracedFunction,
    *,
    options: PrettyPrintOptions | None = None,
) -> str:
    opts = options or PrettyPrintOptions()
    ctx = _build_context(func, opts)

    lines = [_format_function_header(func, ctx)]
    blocks = _ordered_blocks(func)

    for i, block in enumerate(blocks):
        lines.extend(_format_block(block, ctx))
        if i + 1 < len(blocks):
            lines.append("")

    lines.append("}")
    return "\n".join(lines)


def _build_context(func: TracedFunction, options: PrettyPrintOptions) -> _FormatContext:
    ctx = _FormatContext(
        options=options,
        value_names={},
        block_labels={},
        consts={},
        used_names=set(),
    )

    for block in _ordered_blocks(func):
        ctx.block_labels[block.id] = f"bb{int(block.id)}"

    for const in func.consts:
        ctx.consts[const.id] = const

    for param in func.params:
        _assign_value_name(ctx, param.id, param.name or f"arg{int(param.id)}")

    for block in _ordered_blocks(func):
        for i, param in enumerate(_iter_block_params(block)):
            suggested = param.debug_name or f"{ctx.block_labels[block.id]}_arg{i}"
            _assign_value_name(ctx, param.id, suggested)

    for block in _ordered_blocks(func):
        for op in _iter_ops(block):
            for result in _normalize_values(op.results):
                if result not in ctx.value_names:
                    _assign_value_name(ctx, result, f"v{int(result)}")

    return ctx


def _format_function_header(func: TracedFunction, ctx: _FormatContext) -> str:
    params = ", ".join(_format_function_param(param, ctx) for param in func.params)
    suffix: list[str] = []

    if ctx.options.show_ids:
        suffix.append(f"id={int(func.id)}")

    if func.flags != FunctionFlags.NONE:
        suffix.append(f"flags={_format_flags(func.flags)}")

    header = f"func @{func.qualname}({params})"
    if suffix:
        header += " [" + ", ".join(suffix) + "]"
    header += " {"
    return header


def _format_function_param(param: FunctionParam, ctx: _FormatContext) -> str:
    name = _format_value(param.id, ctx)
    if ctx.options.show_types:
        return f"{name}: {_format_type(param.type)}"
    return name


def _format_block(block: Block, ctx: _FormatContext) -> list[str]:
    params = tuple(_iter_block_params(block))
    if params:
        rendered_params = ", ".join(_format_block_param(param, ctx) for param in params)
        header = f"{ctx.block_labels[block.id]}({rendered_params}):"
    else:
        header = f"{ctx.block_labels[block.id]}:"

    lines = [header]

    if ctx.options.show_source_ranges and block.source_range is not None:
        lines.append(f"{ctx.options.indent}# loc {_format_source_range(block.source_range)}")

    for op in _iter_ops(block):
        lines.append(f"{ctx.options.indent}{_format_op(op, ctx)}")

    lines.append(f"{ctx.options.indent}{_format_terminator(block.terminator, ctx)}")
    return lines


def _format_block_param(param: BlockParam, ctx: _FormatContext) -> str:
    name = _format_value(param.id, ctx)
    if ctx.options.show_types:
        return f"{name}: {_format_type(param.type)}"
    return name


def _format_op(op: Op, ctx: _FormatContext) -> str:
    results = tuple(_normalize_values(op.results))
    expr = _format_op_expr(op, ctx)

    if len(results) == 0:
        return expr

    rendered_results = ", ".join(_format_value(result, ctx) for result in results)
    return f"{rendered_results} = {expr}"


def _format_op_expr(op: Op, ctx: _FormatContext) -> str:
    payload_suffix = _format_payload(op.payload, ctx)
    args = ", ".join(_format_value(arg, ctx) for arg in _normalize_values(op.args))
    if args:
        return f"{op.kind.value}{payload_suffix}({args})"
    return f"{op.kind.value}{payload_suffix}"


def _format_payload(payload: object, ctx: _FormatContext) -> str:
    if payload is None:
        return ""

    match payload:
        case BinaryOpPayload(op=op):
            return f"[{op.name.lower()}]"
        case DynamicCallPayload(kw_names=kw_names):
            if not kw_names:
                return ""
            return f"[kw={','.join(kw_names)}]"
        case ContainsPayload(invert=invert):
            return "[not_in]" if invert else "[in]"
        case ConstPayload(id=const_id):
            return f"[{_format_const_id(const_id, ctx)}]"
        case BinaryOpKind() as op:
            return f"[{op.name.lower()}]"
        case _:
            return f"[{payload!r}]"


def _format_const_id(const_id: ConstId, ctx: _FormatContext) -> str:
    const = ctx.consts.get(const_id)
    if const is None:
        return f"#{int(const_id)}"
    return f"#{int(const_id)}={const.value!r}"


def _format_terminator(term: Terminator, ctx: _FormatContext) -> str:
    match term:
        case Jump(target=target):
            return f"jump {_format_block_target(target, ctx)}"
        case Branch(cond=cond, true_target=true_target, false_target=false_target):
            return (
                f"branch {_format_value(cond, ctx)}, "
                f"{_format_block_target(true_target, ctx)}, "
                f"{_format_block_target(false_target, ctx)}"
            )
        case Return(value=value):
            return f"return {_format_value(value, ctx)}"
        case Trap(reason=reason, payload=payload):
            if payload is None:
                return f'trap "{reason}"'
            return f'trap "{reason}", {_format_value(payload, ctx)}'
        case _:
            return "<invalid-terminator>"


def _format_block_target(target: BlockTarget, ctx: _FormatContext) -> str:
    args = tuple(_normalize_values(target.args))
    label = ctx.block_labels.get(target.block, f"bb{int(target.block)}")
    if not args:
        return label
    rendered_args = ", ".join(_format_value(arg, ctx) for arg in args)
    return f"{label}({rendered_args})"


def _format_value(value: ValueId, ctx: _FormatContext) -> str:
    name = ctx.value_names.get(value)
    if name is None:
        return f"%?{int(value)}"
    return f"%{name}"


def _format_flags(flags: FunctionFlags) -> str:
    parts: list[str] = []
    for flag in FunctionFlags:
        if flag is FunctionFlags.NONE:
            continue
        if flags & flag:
            parts.append(flag.name.lower())
    return "|".join(parts) if parts else "none"


def _format_type(type_: IRType) -> str:
    if type_ == IRType.UNKNOWN:
        return "unknown"
    parts = [flag.name.lower() for flag in IRType if flag is not IRType.UNKNOWN and flag in type_]
    return "|".join(parts) if parts else "unknown"


def _format_source_range(source_range: SourceRange) -> str:
    return f"{_format_source_pos(source_range.start)}-{_format_source_pos(source_range.end)}"


def _format_source_pos(pos: SourcePosition) -> str:
    if pos.col is None:
        return str(pos.line)
    return f"{pos.line}:{pos.col}"


def _ordered_blocks(func: TracedFunction) -> list[Block]:
    blocks = list(func.blocks)
    entry_id = func.entry_block
    blocks.sort(key=lambda block: (block.id != entry_id, int(block.id)))
    return blocks


def _iter_block_params(block: Block) -> tuple[BlockParam, ...]:
    return tuple(block.params)


def _iter_ops(block: Block) -> tuple[Op, ...]:
    return tuple(block.ops)


def _normalize_values(values: object) -> tuple[ValueId, ...]:
    if values is None:
        return ()
    if isinstance(values, tuple):
        return values
    if isinstance(values, list):
        return tuple(values)
    return (values,)


def _assign_value_name(ctx: _FormatContext, value: ValueId, suggested: str) -> None:
    if value in ctx.value_names:
        return

    base = _sanitize_name(suggested)
    name = base
    suffix = 1
    while name in ctx.used_names:
        name = f"{base}_{suffix}"
        suffix += 1

    ctx.value_names[value] = name
    ctx.used_names.add(name)


def _sanitize_name(name: str) -> str:
    if not name:
        return "v"

    chars: list[str] = []
    for i, ch in enumerate(name):
        if ch.isalnum() or ch == "_":
            chars.append(ch)
        else:
            chars.append("_")

    if chars[0].isdigit():
        chars.insert(0, "v")

    return "".join(chars)
