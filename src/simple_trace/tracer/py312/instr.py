import dis

from dataclasses import dataclass

from ...ir.provenance import SourceRange

_RETURN_OPS = {
    dis.opmap["RETURN_VALUE"],
    dis.opmap["RETURN_CONST"],
}

_RAISE_OPS = {
    dis.opmap["RAISE_VARARGS"],
    dis.opmap["RERAISE"],
}

@dataclass(frozen=True, slots=True)
class InstructEffects:
    # Change in stack size
    stack_delta: int

    # Index of write to local, if any
    local_write: int | None

@dataclass(frozen=True, slots=True)
class DecodedInstruction:
    offset: int
    opname: str
    opcode: int

    arg: int | None
    argval: object | None
    argrepr: str

    is_jump_target: bool
    starts_line: int | None

    source_range: SourceRange | None

    def is_jump(self) -> bool:
        """ Returns True if this instruction is a jump. """
        return self.opcode in dis.hasjrel or self.opcode in dis.hasjabs

    def is_conditional_jump(self) -> bool:
        """ Returns True if this instruction is a conditional jump. """
        return self.opname.startswith("POP_JUMP") or self.opname == "FOR_ITER"

    def is_unconditional_jump(self) -> bool:
        """ Returns True if this instruction is an unconditional jump. """
        return self.is_jump() and not self.is_conditional_jump()

    def is_terminator(self) -> bool:
        """ Returns True if this instruction ends a basic block. """
        return (
            self.is_jump()
            or self.opcode in _RETURN_OPS
            or self.opcode in _RAISE_OPS
        )
    
    def jump_target(self) -> int | None:
        """ Returns the target bytecode offset of the jump, if any. """
        if not self.is_jump():
            return None

        if not isinstance(self.argval, int):
            raise TypeError(
                f"expected jump argval to be an int offset for {self.opname}, got {type(self.argval).__name__}"
            )

        return self.argval