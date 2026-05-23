from dataclasses import dataclass

from simple_trace.ir.ids import GlobalId, OpId, ValueId

@dataclass(slots=True)
class ValueAllocator:
    next_global_id: GlobalId = 0
    next_op_id: OpId = 0
    next_value_id: ValueId = 0
    
    def take_global_id(self) -> GlobalId:
        new_id = self.next_global_id
        self.next_global_id += 1
        return new_id
    
    def take_op_id(self) -> OpId:
        new_id = self.next_op_id
        self.next_op_id += 1
        return new_id

    def take_value_id(self) -> ValueId:
        new_id = self.next_value_id
        self.next_value_id += 1
        return new_id
