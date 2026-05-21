import bisect
import dis
import types

from typing import Sequence

from .bytecode_types import BytecodeBlock, BytecodeFunction
from .instr import DecodedInstruction
from ...ir.provenance import SourcePosition, SourceRange


def decode(code: types.CodeType) -> BytecodeFunction:
    # Convert dis.Instructions to our DecodedInstruction type.
    decoded_instrs = tuple(
        _decode_instr(ins) for ins in dis.get_instructions(code)
    )

    # Map bytecode offsets to instruction indices.
    offset_to_instr_index: dict[int, int] = {
      ins.offset: i
      for i, ins in enumerate(decoded_instrs)
    }

    # Build blocks.
    leaders = _find_leaders(decoded_instrs)
    blocks = _build_raw_blocks(decoded_instrs, leaders, offset_to_instr_index)

    func = BytecodeFunction(
        qualname=code.co_qualname,
        filename=code.co_filename,
        firstlineno=code.co_firstlineno,
        blocks=blocks
    )
    
    return func

def _decode_instr(ins: dis.Instruction) -> DecodedInstruction:
    return DecodedInstruction(
        offset=ins.offset,
        opname=ins.opname,
        opcode=ins.opcode,
        arg=ins.arg,
        argval=ins.argval,
        argrepr=ins.argrepr,
        is_jump_target=ins.is_jump_target,
        starts_line=ins.starts_line,
        source_range=_decode_position(ins.positions),
    )

def _decode_position(pos: dis.Positions | None) -> SourceRange | None:
    if pos is None or pos.lineno is None:
        return None
    return SourceRange(
        start=SourcePosition(pos.lineno, pos.col_offset),
        end=SourcePosition(pos.end_lineno or pos.lineno, pos.end_col_offset),
    )

def _find_leaders(instrs: Sequence[DecodedInstruction]) -> list[int]:
    """ Find the list of block leader instruction indices. """

    leaders: list[int] = []

    last_ins_was_terminator: bool = True

    # Scan through the instruction list and find leaders.
    for i in range(len(instrs)):
        # Jump targets are leaders, as are instructions following a terminator.
        if instrs[i].is_jump_target or last_ins_was_terminator:
            leaders.append(i)
        
        last_ins_was_terminator = instrs[i].is_terminator()
    
    return leaders

def _build_raw_blocks(
        instrs: Sequence[DecodedInstruction],
        leaders: Sequence[int],
        offset_to_instrs: dict[int, int],
    ) -> list[BytecodeBlock]:
    blocks: list[BytecodeBlock] = []

    for i in range(len(leaders)):
        start_idx = leaders[i]
        end_idx = leaders[i + 1] if i + 1 < len(leaders) else len(instrs)
        block_instrs = tuple(instrs[start_idx:end_idx])

        blocks.append(BytecodeBlock(
            block_index=i,
            start_index=start_idx,
            end_index=end_idx,
            instructions=block_instrs,
            successors=(),
            source_range=_merge_source_ranges(block_instrs),
        ))

    return [
        BytecodeBlock(
            block_index=i,
            start_index=block.start_index,
            end_index=block.end_index,
            instructions=block.instructions,
            successors=_find_successors(i, block, offset_to_instrs, leaders),
            source_range=block.source_range,
        )
        for i, block in enumerate(blocks)
    ]

def _merge_source_ranges(instrs: Sequence[DecodedInstruction]) -> SourceRange | None:
      ranges = [ins.source_range for ins in instrs if ins.source_range is not None]
      if not ranges:
          return None

      start = min((r.start for r in ranges), key=_pos_key)
      end = max((r.end for r in ranges), key=_pos_key)
      return SourceRange(start=start, end=end)
    
def _pos_key(pos: SourcePosition) -> tuple[int, int]:
    return (pos.line, -1 if pos.col is None else pos.col)

def _find_successors(
    block_index: int,
    block: BytecodeBlock,
    offset_to_instrs: dict[int, int],
    leaders: Sequence[int],
) -> tuple[int, ...]:
    last = block.instructions[-1]
    jump_target: int | None = last.jump_target()

    if last.is_unconditional_jump():
        return (_find_block_index_from_offset(jump_target, offset_to_instrs, leaders),)
    
    if last.is_conditional_jump():
        if block_index + 1 < len(leaders):
            return (
                _find_block_index_from_offset(jump_target, offset_to_instrs, leaders),
                block_index + 1,
            )
        return (_find_block_index_from_offset(jump_target, offset_to_instrs, leaders),)

    if last.is_terminator():
        return ()

    if block_index + 1 < len(leaders):
        return (block_index + 1,)
    return ()

def _find_block_index_from_offset(
    offset: int,
    offset_to_instrs: dict[int, int],
    leaders: Sequence[int],
) -> int:
    instr_index = offset_to_instrs[offset]
    return bisect.bisect_right(leaders, instr_index) - 1
