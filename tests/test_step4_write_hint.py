"""Step 4 writing check: notes must be parsed and scored against the parent's own map."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis"), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import step4_write_hint as h  # noqa: E402
from step4_teach_receiver import words  # noqa: E402

STATES = [s for s in json.loads((ROOT / "analysis/llm_probe_c134/states.json").read_text())["states"] if h.food_cells(s["prompt"])]
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))


class TestScoring(unittest.TestCase):
    def test_reads_notes(self):
        self.assertEqual(h.offset_of("food: 2 north, 1 east."), (-2, 1))
        self.assertEqual(h.offset_of("Food is 1 step south and 2 cells to the west"), (1, -2))
        for empty in ("food: 0 north, 0 east.", "eat well", None):
            self.assertIsNone(h.offset_of(empty))
        self.assertEqual(h.read_note('```json\n{"note": "a"}\n```'), "a")
        self.assertIsNone(h.read_note('{"note": 3}'))
        self.assertIsNone(h.read_note("food: 1 north"))

    def test_true_notes_score_one_and_a_fixed_note_gains_nothing(self):
        nearest = [min(h.food_cells(s["prompt"]), key=lambda c: (abs(c[0]) + abs(c[1]), c)) for s in STATES]
        r = h.score_notes([h.offset_of("food: " + words(*c)["w"] + ".") for c in nearest], STATES)
        self.assertEqual(r["exact"], 1.0)
        self.assertEqual(r["first_step"], 1.0)
        self.assertGreater(r["exact_gain_lo"], 0.3)
        fixed = h.score_notes([(-1, 0)] * len(STATES), STATES)
        self.assertAlmostEqual(fixed["exact"], fixed["exact_chance"], places=6)
        self.assertLess(fixed["exact_gain_lo"], 0)

    def test_prompt_asks_once_and_hides_the_action_question(self):
        p = h.writer_prompt(STATES[0]["prompt"])
        self.assertNotIn("Reply with exactly one action label", p)
        self.assertEqual(p.count("Reply with JSON only"), 1)

    def test_listed_food_is_exactly_the_food_on_the_map(self):
        for s in STATES:
            line = h.writer_prompt(s["prompt"], "list").split("nearest first: ")[1].split("\n")[0].rstrip(".")
            self.assertEqual({h.offset_of(part) for part in line.split("; ")}, h.food_cells(s["prompt"]) - {(0, 0)})
        self.assertNotIn("nearest first", h.writer_prompt(STATES[0]["prompt"], "map"))

    def test_copying_any_listed_item_makes_a_true_note(self):
        for s in STATES:
            for variant, start, end in (("copy", "nearest first: ", ".\n"), ("copy_last", "word for word: ", ". Reply")):
                p = h.writer_prompt(s["prompt"], variant)
                items = p.split(start)[1].split(end)[0].split("; ")
                self.assertNotIn("{items}", p)
                self.assertEqual({h.offset_of(h.read_note(json.dumps({"note": f"food: {i}."}))) for i in items}, h.food_cells(s["prompt"]))


@unittest.skipUnless(HAS_LLM, "needs torch, transformers and peft")
class TestTiny(unittest.TestCase):
    def test_runs(self):
        from test_step4_gate0bc import make_tiny
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_tiny(tmp)
            h.main(["--model", str(tmp / "model"), "--adapters", f"e1={tmp / 'e1'}", f"msg={tmp / 'e1'}", "--n", "4", "--batch", "3", "--sample", "--variants", *h.VARIANTS,
                    "--device", "cpu", "--dtype", "float32", "--out", str(tmp / "out")])
            d = json.loads((tmp / "out/write_hint.json").read_text())
            self.assertEqual(set(d["raw"]), {f"{m}/{v}" for m in ("base", "e1", "msg") for v in h.VARIANTS})
            self.assertEqual(len(d["raw"]["e1/list"]), 4)


if __name__ == "__main__":
    unittest.main()
