import json
import unittest

from test_support import PROJECT_ROOT  # noqa: F401
from agents.memory import MemoryBank


def entry(i):
    return {"episode": 1, "step": i, "view": ".", "food_here": False, "action": "Z",
            "energy_before": 1.0, "energy_after": 0.97, "heard": []}


class TestMemory(unittest.TestCase):
    def test_buffer_length_respected(self):
        bank = MemoryBank(memory_length=3)
        bank.add_founder(0)
        for i in range(7):
            bank.record(0, entry(i))
        self.assertEqual([e["step"] for e in bank.entries(0)], [4, 5, 6])

    def test_inheritance_none(self):
        bank = MemoryBank(memory_length=4, inheritance="none")
        bank.add_founder(0)
        bank.record(0, entry(0))
        bank.on_birth(0, 5)
        self.assertEqual(bank.entries(5), [])

    def test_inheritance_copy_parent_is_a_copy(self):
        bank = MemoryBank(memory_length=4, inheritance="copy_parent")
        bank.add_founder(0)
        for i in range(6):
            bank.record(0, entry(i))
        bank.on_birth(0, 5)
        self.assertEqual(bank.entries(5), bank.entries(0))
        bank.record(0, entry(99))
        bank.record(5, entry(42))
        self.assertEqual([e["step"] for e in bank.entries(5)], [3, 4, 5, 42])
        self.assertEqual([e["step"] for e in bank.entries(0)], [3, 4, 5, 99])

    def test_parent_note_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            MemoryBank(inheritance="parent_note")

    def test_serialization_round_trip(self):
        bank = MemoryBank(memory_length=2, inheritance="copy_parent")
        bank.add_founder(3)
        bank.record(3, entry(1))
        state = json.loads(json.dumps(bank.to_dict()))
        restored = MemoryBank.from_dict(state)
        self.assertEqual(restored.entries(3), bank.entries(3))
        restored.record(3, entry(2))
        restored.record(3, entry(3))
        self.assertEqual(len(restored.entries(3)), 2)
        self.assertEqual(len(bank.entries(3)), 1)


if __name__ == "__main__":
    unittest.main()
