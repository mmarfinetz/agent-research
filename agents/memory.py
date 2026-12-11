"""Per-agent rolling memory (harness side; the environment has no memory).

Each agent, keyed by its persistent ``uid``, keeps its last ``memory_length`` entries.
An entry is a JSON-serializable dict::

    {"episode", "step", "view", "food_here", "action", "energy_before", "energy_after", "heard"}

``view`` is the compact observation summary from :func:`agents.render.summarize_view`,
``action`` the action label, ``heard`` a list of strings like ``"2@-1,+0"``
(symbol @ row offset, column offset of the sender).

``memory_inheritance``:
  * ``"none"``        child starts with an empty buffer
  * ``"copy_parent"`` child starts with a copy of the parent's buffer at birth. The
                      runner records the parent's entry for the step in which it
                      reproduced before resolving the birth, so that entry is included.
  * ``"parent_note"`` reserved for a later LLM-written note from parent to child;
                      raises ``NotImplementedError``.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Deque, Dict, List

INHERITANCE_MODES = ("none", "copy_parent", "parent_note")


class MemoryBank:
    def __init__(self, memory_length: int = 8, inheritance: str = "none") -> None:
        if inheritance not in INHERITANCE_MODES:
            raise ValueError(f"Unknown memory_inheritance: {inheritance}")
        if inheritance == "parent_note":
            raise NotImplementedError("memory_inheritance='parent_note' is reserved for a later LLM-written note")
        if int(memory_length) < 0:
            raise ValueError("memory_length must be >= 0")
        self.memory_length = int(memory_length)
        self.inheritance = inheritance
        self.buffers: Dict[int, Deque[Dict[str, object]]] = {}

    def _new_buffer(self, entries=()) -> Deque[Dict[str, object]]:
        return deque((deepcopy(e) for e in entries), maxlen=self.memory_length)

    def add_founder(self, uid: int) -> None:
        self.buffers[int(uid)] = self._new_buffer()

    def on_birth(self, parent_uid: int, child_uid: int) -> None:
        if self.inheritance == "none":
            self.buffers[int(child_uid)] = self._new_buffer()
        elif self.inheritance == "copy_parent":
            self.buffers[int(child_uid)] = self._new_buffer(self.buffers.get(int(parent_uid), ()))
        else:  # pragma: no cover - rejected in __init__
            raise NotImplementedError("parent_note")

    def record(self, uid: int, entry: Dict[str, object]) -> None:
        self.buffers.setdefault(int(uid), self._new_buffer()).append(deepcopy(entry))

    def entries(self, uid: int) -> List[Dict[str, object]]:
        return [deepcopy(e) for e in self.buffers.get(int(uid), ())]

    def to_dict(self) -> Dict[str, object]:
        return {
            "memory_length": self.memory_length,
            "inheritance": self.inheritance,
            "buffers": {str(uid): [deepcopy(e) for e in buf] for uid, buf in sorted(self.buffers.items())},
        }

    @classmethod
    def from_dict(cls, state: Dict[str, object]) -> "MemoryBank":
        bank = cls(memory_length=int(state["memory_length"]), inheritance=str(state["inheritance"]))
        bank.buffers = {int(uid): bank._new_buffer(entries) for uid, entries in state["buffers"].items()}
        return bank
