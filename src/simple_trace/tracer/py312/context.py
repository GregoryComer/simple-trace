from dataclasses import dataclass, field
from typing import Any
import types

from simple_trace.ir.ids import ConstId, GlobalId, OpId, ValueId
from simple_trace.ir.ir import ConstKind, Constant
from simple_trace.tracer.py312.bytecode_types import BytecodeFunction
from simple_trace.tracer.py312.early_ir import Global1


# ------ Locals plus layout -------
# Represents how the CPython f_localsplus array is laid out. We need to map
# flat indices into this array into our locals and cells arrays.


@dataclass(frozen=True, slots=True)
class LocalSlotRef:
    index: int

@dataclass(frozen=True, slots=True)
class CellSlotRef:
    index: int

# Represents how a single slot in the CPython localsplus space
# maps into our discrete locals and cell arrays.
LocalsPlusRef = LocalSlotRef | CellSlotRef

@dataclass(frozen=True, slots=True)
class LocalsPlusLayout:
    map: tuple[LocalsPlusRef, ...] # Flat index to our locals/cell arrays
    num_locals: int # Number of non-cell locals
    num_cells: int # Number of cells (including freevars)
    freevar_cells: tuple[int, ...] # Cell indices for freevars
    params_to_cells: dict[str, int] # Cell indices for cells initialized from params


@dataclass(slots=True)
class LoweringContext:

    code: types.CodeType
    func: BytecodeFunction

    consts: list[Constant] = field(default_factory=list)
    const_value_map: dict[ValueId, ConstId] = field(default_factory=dict)
    localsplus_layout: LocalsPlusLayout | None = None
    globals: tuple[Global1, ...] = ()
    global_map: dict[int, GlobalId] = field(default_factory=dict)

    _next_global_id: GlobalId = 0
    _next_op_id: OpId = 0
    _next_value_id: ValueId = 0

    def get_or_add_constant(self, kind: ConstKind, value: Any) -> ConstId:
        """ 
        Return the constant ID for the given constant, adding to the
        constants table if necessary.
        """

        # Scan the existing constants table
        const_id: ConstId | None = None
        for c in self.consts:
            if c.value == value:
                assert c.kind == kind
                const_id = c.id
                break
        
        # Insert if needed
        if const_id is None:
            const_id = len(self.consts)
            self.consts.append(Constant(
                id = const_id,
                kind = kind,
                value = value
            ))
        
        return const_id
    
    def take_global_id(self) -> GlobalId:
        new_id = self._next_global_id
        self._next_global_id += 1
        return new_id
    
    def take_op_id(self) -> OpId:
        new_id = self._next_op_id
        self._next_op_id += 1
        return new_id

    def take_value_id(self) -> ValueId:
        new_id = self._next_value_id
        self._next_value_id += 1
        return new_id
    
