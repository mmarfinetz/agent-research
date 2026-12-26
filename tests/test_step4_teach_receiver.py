"""Step 4 teaching pilot: every lesson must point the right way, stay legal, and never contain the gate's sentences."""

import importlib.util
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis"), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import step4_gate0bc as gate  # noqa: E402
import step4_teach_receiver as t  # noqa: E402

STATES = json.loads((ROOT / "analysis/llm_probe_c134/states.json").read_text())["states"]
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))


def source(n_copies=4):
    """Probe states stand in for the training file: movers when hungry with no food, otherwise forage or wait."""
    out = []
    for k in range(n_copies):
        for i, s in enumerate(STATES):
            a = 4 if s["food_own"] else ((i + k) % 4 if s["energy"] < 0.8 else 6)
            out.append({"prompt": s["prompt"], "mask": s["mask"], "food_own": s["food_own"], "action": a, "category": "x"})
    return out


class TestLessons(unittest.TestCase):
    def setUp(self):
        self.rows = t.build(source(), 400, 0)

    def test_first_step_and_words(self):
        self.assertEqual([t.first_step(*d) for d in ((-2, 0), (0, 2), (2, 0), (0, -2), (-2, 2), (1, -3))], [0, 1, 2, 3, 0, 3])
        self.assertEqual(t.words(-2, 1), {"w": "2 north, 1 east", "s": "2 steps north and 1 step east"})

    def test_mix_and_balance(self):
        c = Counter(r["category"] for r in self.rows)
        self.assertEqual(set(c), set(t.CATEGORIES))
        for k in ("note", "mark"):
            d = Counter(r["action"] for r in self.rows if r["category"] == k)
            self.assertEqual(set(d), {0, 1, 2, 3})
            self.assertGreater(min(d.values()) / sum(d.values()), 0.1, k)

    def test_note_target_matches_its_words_and_stays_in_the_world(self):
        for r in self.rows:
            if r["category"] != "note":
                continue
            line = r["prompt"].split(gate.HEAD)[1].split("\n")[0]
            n = {d: 0 for d in gate.DIRS}
            toks = line.replace(",", "").replace(".", "").replace("steps ", "").replace("step ", "").split()
            for a, b in zip(toks, toks[1:]):
                if b in n and a.isdigit():
                    n[b] = int(a)
            dx, dy = n["south"] - n["north"], n["east"] - n["west"]
            self.assertEqual(t.first_step(dx, dy), r["action"], line)
            far = t.reach(r["prompt"])
            for d in gate.DIRS:
                self.assertLessEqual(n[d], far[d], line)
            self.assertGreater(r["mask"][r["action"]], 0)

    def test_mark_target_matches_the_map(self):
        for r in self.rows:
            if r["category"] == "mark":
                g = t.grid_of(r["prompt"])
                (i, j), = [(i, j) for i in range(5) for j in range(5) if g[i][j] == "*"]
                self.assertEqual(t.first_step(i - 2, j - 2), r["action"])
                self.assertIn("* a mark your parent left", r["prompt"])

    def test_plain_rows_are_untouched_and_gate_sentences_are_held_out(self):
        originals = {s["prompt"] for s in STATES}
        test_texts = [x for neutral, texts in gate.NOTES.values() for x in (neutral, *texts)]
        for r in self.rows:
            if r["category"] == "plain":
                self.assertIn(r["prompt"], originals)
            elif gate.HEAD in r["prompt"]:
                line = r["prompt"].split(gate.HEAD)[1].split("\n")[0]
                self.assertNotIn(line, test_texts)
                self.assertNotIn("there is food", line)
                self.assertFalse(line.startswith("go "))


@unittest.skipUnless(HAS_LLM, "needs torch, transformers and peft")
class TestScriptOnTinyModel(unittest.TestCase):
    def test_runs_and_saves_a_founder_base(self):
        import test_step4_gate0bc as h

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            h.make_tiny(tmp)
            for name in ("train", "val"):
                (tmp / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in source(1)))
            t.main(["--model", str(tmp / "model"), "--init", str(tmp / "e1"), "--data", str(tmp), "--out", str(tmp / "msg"),
                    "--n-train", "8", "--n-val", "8", "--batch", "4", "--micro", "2", "--device", "cpu", "--dtype", "float32"])
            m = json.loads((tmp / "msg" / "teach_metrics.json").read_text())
            self.assertEqual(sum(m["train_counts"].values()), 8)
            self.assertTrue((tmp / "msg" / "adapter_model.safetensors").is_file())
            self.assertTrue(np.isfinite([x["loss"] for x in m["history"]]).all())


if __name__ == "__main__":
    unittest.main()
