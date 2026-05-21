from simple_trace.ir.ids import BlockId
from simple_trace.tracer.py312.bytecode_types import BytecodeBlock, BytecodeFunction


def find_live_in_locals(func: BytecodeFunction) -> dict[BlockId, set[int]]:
    """ Determine the set of local slot IDs live going into each block. """

    # Find the set of local slots used and re-assigned by each block.
    use: dict[BlockId, set[int]] = {}
    defs: dict[BlockId, set[int]] = {}

    for block in func.blocks:
        use[block.block_index], defs[block.block_index] = _find_use_def_in_block(block)

    # Iterate to find find fixed point live in list.
    live_in: dict[BlockId, set[int]] = { b.block_index: set() for b in func.blocks }
    live_out: dict[BlockId, set[int]] = { b.block_index: set() for b in func.blocks }

    changed = True
    while changed:
        changed = False

        # Note - since we're doing fixed point iteration , we can iterate in
        # any order without breaking correctness. Reverse index isn't guaranteed 
        # to be a true reverse topo order traversal, but will be faster than 
        # forward in general.
        for block in reversed(func.blocks):
            idx = block.block_index

            # Live out is union of successor live in - i.e. value is live if
            # it's used by any successor.
            new_live_out: set[int] = set()

            for successor_id in block.successors:
                new_live_out |= live_in[successor_id]
            
            # Value is live on input if it's directly used in this block or
            # it's live in a successor and not redefined in this block.
            new_live_in = use[idx] | (new_live_out - defs[idx])

            if new_live_in != live_in[idx] or new_live_out != live_out[idx]:
                changed = True
                live_in[idx] = new_live_in
                live_out[idx] = new_live_out

    return live_in


def _find_use_def_in_block(block: BytecodeBlock) -> tuple[set[int], set[int]]:
    """ 
    Find the set of used and defined (assigned) local slots in a given block.
    """

    use = set()
    defs = set()

    for ins in block.instructions:
        slot = ins.arg
        match ins.opname:
            case "LOAD_FAST" | "LOAD_FAST_CHECK":
                # Only used if not re-assigned
                if slot not in defs:
                    use.add(slot)
            case "STORE_FAST" | "DELETE_FAST":
                defs.add(slot)

    return use, defs
