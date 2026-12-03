import torch

from imitation_learning.models.memory.gate_memory import GateMemoryBank, MemorySlot


class LongDPMemoryBank(GateMemoryBank):
    """Keep the most recent valid anchors in chronological order."""

    def __init__(self, capacity: int):
        super().__init__(capacity, keep_first=False, keep_recent=0)

    def append(
        self, latent: torch.Tensor, frame_index: int, gate_scores: None = None,
        raw_features: torch.Tensor | None = None,
        raw_state: dict[str, torch.Tensor] | None = None,
        *, record_eviction_scores: bool = False,
    ) -> None:
        if len(self.slots) == self.capacity:
            self.slots.pop(0)
        self.slots.append(MemorySlot(
            self.next_slot_id, int(frame_index), latent, raw_features, raw_state=raw_state,
        ))
        self.next_slot_id += 1
        self.next_anchor_index += 1
