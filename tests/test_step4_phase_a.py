"""Phase A runner: notes must be true to what was written, up to date, and invisible to everything they should not touch."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis"), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import step4_phase_a as a  # noqa: E402
import step4_phase_a_report as rep  # noqa: E402
from agents.runner import LineageRunner  # noqa: E402
from step4_gate0bc import HEAD  # noqa: E402
from step4_teach_receiver import first_step  # noqa: E402
from step4_write_hint import offset_of  # noqa: E402

HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))


class Follower:
    """Reads its prompt only: reproduce if legal, eat if on food, else take the note's step, else a random legal move."""

    def __init__(self, follow=1.0):
        self.follow, self.seen = follow, []

    def action_probs(self, prompts, masks, views=None, genome_ids=None):
        out = np.zeros_like(masks, dtype=float)
        for i, (p, m) in enumerate(zip(prompts, masks)):
            food = "Food on your cell: yes" in p
            if HEAD in p:
                note = p.split(HEAD)[1].split("\n")[0]
                self.seen.append(note)
            if m[7] > 0:
                out[i, 7] = 1
            elif food:
                out[i, 4] = 1
            else:
                out[i, :4] = 0.25
                if HEAD in p:
                    out[i, :4] *= 1 - self.follow
                    out[i, first_step(*offset_of(note))] += self.follow
        return out


def copier(prompts, genomes, seeds):
    """Copies the first listed place, as an honest writer would."""
    return [json.dumps({"note": "food: " + p.split("nearest first: ")[1].split(".\n")[0].split("; ")[0] + "."}) for p in prompts]


def config(seed=1, episodes=2, **note):
    c = a.build_config(seed, "unused", "unused", note=note)
    c["run"]["episodes"] = episodes
    c["harness"]["genome"] = {"dim": 4}
    return c


def run(seed=1, writer=copier, follow=1.0, episodes=2, **note):
    r = a.NoteRunner(config(seed, episodes, **note), policy=Follower(follow), output_dir=Path("unused"), writer=writer)
    r.run()
    return r


class TestNotes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run()

    def test_only_the_four_intended_changes(self):
        old, new = a.load_config(str(a.BASE_CONFIG)), a.build_config(4000, "out", "taught")
        self.assertEqual(old["env"], new["env"])
        self.assertEqual(old["policy"], new["policy"])
        g_old, g_new = dict(old["harness"]["genome"]), dict(new["harness"]["genome"])
        self.assertEqual((g_old.pop("founder_base"), g_new.pop("founder_base")), ("runs/llm_gpu/bc_adapter", "taught"))
        self.assertEqual(g_old, g_new)
        self.assertEqual(new["harness"]["memory_inheritance"], "none")
        self.assertEqual(new["run"]["episodes"], 5)

    def test_without_notes_the_run_is_the_ordinary_run(self):
        plain = LineageRunner(config(3), policy=Follower())
        plain.run()
        noted = run(3, arms=["none"])
        self.assertGreater(len(plain.env.birth_log), 20)
        self.assertEqual(plain.step_rows, noted.step_rows)
        self.assertEqual(plain.env.lineage, noted.env.lineage)
        self.assertEqual(noted.shown_rows, [])

    def test_written_notes_name_food_the_parent_saw(self):
        rows = [r for r in self.r.note_rows if r["has_note"]]
        self.assertGreater(len(rows), 30)
        self.assertTrue(all(r["listed_ok"] and r["food_there"] for r in rows))
        self.assertTrue(all(max(abs(r["place_row"] - r["parent_row"]), abs(r["place_col"] - r["parent_col"])) <= 2 for r in rows))

    def test_arms(self):
        rows = self.r.note_rows
        self.assertEqual({r["arm"] for r in rows}, set(a.ARMS))
        by = {r["child_uid"]: r for r in rows}
        for r in rows:
            given = (r["given_row"], r["given_col"])
            if r["arm"] == "none":
                self.assertEqual(given, ("", ""))
            elif r["arm"] == "own" and r["has_note"]:
                self.assertEqual(given, (r["place_row"], r["place_col"]))
            elif r["arm"] == "shuffled" and r["has_donor"]:
                d = by[r["donor_child_uid"]]
                self.assertNotEqual(d["parent_uid"], r["parent_uid"])
                self.assertEqual(d["episode"], r["episode"])
                self.assertLessEqual(r["global_step"] - d["global_step"], 50)
                off = tuple(map(int, d["offset"].split(",")))
                self.assertEqual(given, (r["parent_row"] + off[0], r["parent_col"] + off[1]))

    def test_directions_always_lead_to_the_place(self):
        pos = {(s["global_step"], s["uid"]): (s["row_before"], s["col_before"]) for s in self.r.step_rows}
        given = {r["child_uid"]: (r["given_row"], r["given_col"]) for r in self.r.note_rows if r["given_row"] != ""}
        self.assertGreater(len(self.r.shown_rows), 200)
        self.assertEqual(len(self.r.shown_rows), len(self.r.policy._policy.seen))
        for s, text in zip(self.r.shown_rows, self.r.policy._policy.seen):
            self.assertEqual(offset_of(text), (s["rows"], s["cols"]))
            x, y = pos[(s["global_step"], s["uid"])]
            self.assertEqual((x + s["rows"], y + s["cols"]), given[s["uid"]])
            self.assertNotEqual((s["rows"], s["cols"]), (0, 0))
        shown = {(s["global_step"], s["uid"]) for s in self.r.shown_rows}
        episode = {r["child_uid"]: r["episode"] for r in self.r.note_rows}
        for s in self.r.step_rows:  # a child with a place has a note exactly when it is elsewhere, in its birth episode only
            if s["uid"] in given:
                want = s["episode"] == episode[s["uid"]] and (s["row_before"], s["col_before"]) != given[s["uid"]]
                self.assertEqual((s["global_step"], s["uid"]) in shown, want)

    def test_bad_notes_are_logged_and_given_to_nobody(self):
        r = run(2, writer=lambda p, g, s: ["Your little hero"] * len(p), episodes=1)
        self.assertTrue(any(x["raw"] for x in r.note_rows))
        self.assertEqual(sum(x["has_note"] for x in r.note_rows), 0)
        self.assertEqual(r.shown_rows, [])

    def test_report_on_an_obedient_population(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for seed in (11, 12, 13):
                r = run(seed, episodes=5)
                d = Path(tmp) / f"seed{seed}"
                r.write_logs(d)
                (d / "run_summary.json").write_text(json.dumps(r.summary(5)))
            res = rep.main([str(d) for d in sorted(Path(tmp).iterdir())] + ["--out", tmp + "/report"])
        self.assertEqual(res["notes_naming_food"], 1.0)
        self.assertTrue(all(f["takes_note_step"] == 1.0 for f in res["following"]))
        self.assertGreater(res["births_eligible"], 100)
        self.assertEqual({c["contrast"] for c in res["contrasts"]}, {"own - none", "own - shuffled", "shuffled - none"})


@unittest.skipUnless(HAS_LLM, "needs torch, transformers and peft")
class TestTinyModel(unittest.TestCase):
    def test_whole_run_with_lora_genomes(self):
        from test_step4_gate0bc import make_tiny
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            tmp = Path(tmp)
            make_tiny(tmp)
            c = a.build_config(5, str(tmp / "out"), str(tmp / "e1"))
            c["env"]["max_steps"], c["run"]["episodes"] = 12, 1
            c["env"].update(birth_threshold=0.6, birth_cost=0.01, child_endowment=0.3, birth_cooldown=1)
            c["harness"]["genome"]["base_model"] = str(tmp / "model")
            c["policy"]["kwargs"].update(model_name_or_path=str(tmp / "model"), backend="transformers",
                                         backend_kwargs={"device": "cpu", "dtype": "float32"})
            r = a.NoteRunner(c, output_dir=tmp / "out")
            r.run()
            r.write_logs(tmp / "out")
            self.assertGreater(len(r.note_rows), 0)
            self.assertTrue(any(x["raw"] for x in r.note_rows))
            self.assertTrue((tmp / "out/notes.csv").exists())


if __name__ == "__main__":
    unittest.main()
