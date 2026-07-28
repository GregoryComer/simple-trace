from dataclasses import dataclass
from typing import TypeAlias

from .ids import BlockId, ValueId
from .op import Op
from .provenance import SourceRange
from .types import IRType

@dataclass(frozen=True, slots=True)
class BlockParam:
    id: ValueId
    type: IRType = IRType.UNKNOWN
    debug_name: str | None = None

@dataclass(frozen=True, slots=True)
class BlockTarget:
    block: BlockId
    args: tuple[ValueId, ...] = ()

@dataclass(frozen=True, slots=True)
class Jump:
    target: BlockTarget


@dataclass(frozen=True, slots=True)
class Branch:
    cond: ValueId
    true_target: BlockTarget
    false_target: BlockTarget


@dataclass(frozen=True, slots=True)
class Return:
    value: ValueId


@dataclass(frozen=True, slots=True)
class Trap:
    reason: str
    payload: ValueId | None = None

Terminator: TypeAlias = Jump | Branch | Return | Trap

@dataclass(frozen=True, slots=True)
class Block:
    """ CFG Basic block. """
    id: BlockId
    params: tuple[BlockParam, ...]
    ops: tuple[Op, ...]
    terminator: Terminator
    source_range: SourceRange | None

    def successors(self) -> tuple[BlockId]:
        match self.terminator:
            case Branch(true_target=t, false_target=f):
                return (t.block, f.block)
            case Jump(target=t):
                return (t.block,)
            case Return():
                return ()
            case Trap():
                return ()