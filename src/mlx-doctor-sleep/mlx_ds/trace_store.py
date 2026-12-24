"""Compact fp16 rank-1 trace store and LRU eviction queue for Active Forgetting."""

from __future__ import annotations

from collections import OrderedDict
import numpy as np


class Rank1TraceStore:
    """Stores per-layer (b, a) fp16 rank-1 factors (~40 KB/fact across 5 layers at d=2048)."""

    def __init__(self):
        self._traces: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}

    def put(self, edit_id: int, factors: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        self._traces[edit_id] = {
            l: (b.astype(np.float16), a.astype(np.float16))
            for l, (b, a) in factors.items()
        }

    def pop(self, edit_id: int) -> dict[int, tuple[np.ndarray, np.ndarray]] | None:
        return self._traces.pop(edit_id, None)

    def __len__(self) -> int:
        return len(self._traces)


class LRUQueue:
    """Fixed-capacity LRU queue tracking active edit IDs."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._od: OrderedDict[int, None] = OrderedDict()

    def touch(self, edit_id: int) -> list[int]:
        if edit_id in self._od:
            self._od.move_to_end(edit_id)
        else:
            self._od[edit_id] = None
        evicted = []
        while len(self._od) > self.capacity:
            old_id, _ = self._od.popitem(last=False)
            evicted.append(old_id)
        return evicted

    def remove(self, edit_id: int) -> bool:
        return self._od.pop(edit_id, None) is not None

    def __len__(self) -> int:
        return len(self._od)
