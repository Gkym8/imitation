import torch

from imitation_learning.models.memory.gate_memory import GateMemoryBank, MemorySlot


class LongDPMemoryBank(GateMemoryBank):
    """Evict the oldest unprotected anchor when the bank is full."""

    def __init__(self, capacity: int, keep_first: bool = False, keep_recent: int = 0):
        super().__init__(capacity, keep_first=keep_first, keep_recent=keep_recent)

    def append(
        self, latent: torch.Tensor, frame_index: int, gate_scores: None = None,
        raw_features: torch.Tensor | None = None,
        raw_state: dict[str, torch.Tensor] | None = None,
        *, record_eviction_scores: bool = False,
    ) -> None:
        if len(self.slots) == self.capacity:
            # The protected suffix follows the oldest candidate. The base
            # capacity check guarantees at least one eligible slot before it.
            self.slots.pop(1 if self.keep_first else 0)
        self.slots.append(MemorySlot(
            self.next_slot_id, int(frame_index), latent, raw_features, raw_state=raw_state,
        ))
        self.next_slot_id += 1
        self.next_anchor_index += 1
