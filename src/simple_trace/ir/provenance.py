from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourcePosition:
    line: int
    col: int | None


@dataclass(frozen=True, slots=True)
class SourceRange:
    start: SourcePosition
    end: SourcePosition
