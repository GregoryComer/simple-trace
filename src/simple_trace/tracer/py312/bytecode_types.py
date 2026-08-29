from dataclasses import dataclass

from simple_trace.ir.ids import BlockId

from .instr import DecodedInstruction
from ...ir.provenance import SourceRange


@dataclass(frozen=True, slots=True)
class BytecodeBlock:
    """
    Represents a bytecode block. This is an intermediate type before we've
    fully built the IR ops.
    """

    block_index: int
    start_index: int
    end_index: int  # exclusive

    instructions: tuple[DecodedInstruction, ...]

    successors: tuple[BlockId, ...] = ()
    source_range: SourceRange | None = None


@dataclass(frozen=True, slots=True)
class BytecodeFunction:
    """
    Represents a bytecode function. This is an intermediate type before we've
    fully built the IR ops.
    """

    qualname: str
    filename: str
    firstlineno: int | None
    blocks: list[BytecodeBlock]
