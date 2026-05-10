from dataclasses import dataclass
from enum import IntFlag, StrEnum

from .block import Block
from .ids import BlockId, FuncId, ValueId
from .provenance import SourceRange
from .types import IRType

class ParameterKind(StrEnum):
    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"

class FunctionFlags(IntFlag):
      NONE = 0
      LAMBDA = 1 << 0
      NESTED = 1 << 1
      GENERATOR = 1 << 2
      COROUTINE = 1 << 3
      COMPREHENSION = 1 << 4

@dataclass(frozen=True, slots=True)
class FunctionParam:
    id: ValueId
    name: str
    kind: ParameterKind
    type: IRType = IRType.UNKNOWN

@dataclass(frozen=True, slots=True)
class TracedFunction:
    """ Represents a traced python function. """
    id: FuncId
    qualname: str
    filename: str | None
    firstlineno: int | None
    entry_block: BlockId
    params: tuple[FunctionParam, ...]
    blocks: tuple[Block, ...]
    freevars: tuple[str, ...] = ()
    cellvars: tuple[str, ...] = ()
    flags: FunctionFlags = FunctionFlags.NONE
    source_range: SourceRange | None = None

@dataclass(frozen=True, slots=True)
class TracedProgram:
    """ Top-level type for a traced program. """
    entry_function: FuncId
    functions: tuple[TracedFunction, ...]