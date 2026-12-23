import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.llm_selection_analysis import (TRAITS, family_level, load_run, permutation_p, run_stats,
                                             trait_matrix)


def states():
    out = []
    for i in range(8):
        mask = [1.0] * 12
        mask[7] = 1.0 if i < 2 else 0.0
        out.append({"mask": mask, "food_own": i % 2 == 0, "energy_bin": 3 if i >= 4 else 1,
                    "toward": [0] if i % 2 == 1 else []})
    return out


def make_run(d: Path, n=60, planted=True, seed=0):
    rng = np.random.RandomState(seed)
    probs = rng.dirichlet(np.ones(12), size=(n, 8))
    forage = rng.uniform(0.1, 0.9, size=n)
    probs[:, :, 4] = forage[:, None]
    probs /= probs.sum(axis=2, keepdims=True)
    ids = [f"g{i:06d}" for i in range(n)]
    np.savez(d / "genome_probs.npz", genome_ids=np.array(ids), probs=probs.astype(np.float32))
    # Offspring: agents 0..n-1; children are appended as rows whose parent is chosen with weight ~ forage^4.
    rows = [{"uid": i, "parent_uid": "", "generation": 0, "birth_step": 0, "death_step": 100, "death_cause": "age",
             "genome_id": ids[i]} for i in range(n)]
    lin = forage.argsort()[::-1] if planted else rng.permutation(n)
    k = 0
    for rank, p in enumerate(lin[: n // 2]):
        for _ in range(3 if rank < n // 4 else 1):
            rows.append({"uid": n + k, "parent_uid": int(p), "generation": 1, "birth_step": 50, "death_step": "",
                         "death_cause": "", "genome_id": ids[int(p)]})
            k += 1
    with (d / "lineage.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TestSelection(unittest.TestCase):
    def test_trait_definitions(self):
        p = np.zeros((1, 8, 12))
        p[0, :, 4] = 0.5
        p[0, :, 0] = 0.5
        t = trait_matrix(p, states())
        self.assertAlmostEqual(t["forage_on_food"][0], 0.5)
        self.assertAlmostEqual(t["move"][0], 0.5)
        self.assertAlmostEqual(t["toward_given_move"][0], 1.0)  # all move mass on the toward move
        self.assertAlmostEqual(t["reproduce_given_legal"][0], 0.0)

    def test_planted_selection_is_detected_and_shuffled_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir(); b.mkdir()
            make_run(a, planted=True)
            make_run(b, planted=False, seed=1)
            ra, rb = load_run(a, states()), load_run(b, states())
            sa, sb = run_stats(ra), run_stats(rb)
            self.assertGreater(sa["S_forage_on_food"], 0.3)
            self.assertLess(abs(sb["S_forage_on_food"]), 0.3)
            rng = np.random.RandomState(0)
            self.assertLess(permutation_p([ra], "forage_on_food", 500, rng), 0.01)
            # Only completed lives count: the children are alive at the end.
            self.assertEqual(sa["completed"], 60)


def make_family_run(d: Path, seed=0):
    """6 founder families; a family's forage level sets how many children each member has (family-level effect
    only). Within a family, forage deviations are random noise unrelated to offspring."""
    rng = np.random.RandomState(seed)
    rows, probs, ids, uid = [], [], [], 0
    for f in range(6):
        level = 0.2 + 0.1 * f
        members = []
        for m in range(10):
            p = rng.dirichlet(np.ones(12), size=8)
            p[:, 4] = level + rng.normal(0, 0.01)
            p /= p.sum(axis=1, keepdims=True)
            probs.append(p)
            ids.append(f"g{uid:06d}")
            parent = "" if m == 0 else members[0]
            rows.append({"uid": uid, "parent_uid": parent, "generation": 0 if m == 0 else 1, "birth_step": 0,
                         "death_step": 100, "death_cause": "age", "genome_id": ids[-1]})
            members.append(uid)
            uid += 1
        for m in members[1:]:  # f extra children for every member of family f (alive at the end)
            for _ in range(f):
                probs.append(probs[members.index(m) - len(members)])
                ids.append(f"g{uid:06d}")
                rows.append({"uid": uid, "parent_uid": m, "generation": 2, "birth_step": 50, "death_step": "",
                             "death_cause": "", "genome_id": ids[-1]})
                uid += 1
    np.savez(d / "genome_probs.npz", genome_ids=np.array(ids), probs=np.array(probs, dtype=np.float32))
    with (d / "lineage.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TestFamilyLevels(unittest.TestCase):
    def test_family_effect_is_not_reported_as_within_family_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make_family_run(d)
            rows = load_run(d, states())
            st = run_stats(rows)
            self.assertGreater(st["S_forage_on_food"], 0.2)  # pooled over families: strong apparent selection
            self.assertGreater(st["between_founder_var_frac_forage_on_food"], 0.9)
            rng = np.random.RandomState(0)
            self.assertGreater(permutation_p([rows], "forage_on_food", 500, rng, within_families=True), 0.05)
            rho, p, n = family_level([rows], "forage_on_food", 500, rng)
            self.assertEqual(n, 6)
            self.assertGreater(rho, 0.9)


if __name__ == "__main__":
    unittest.main()
