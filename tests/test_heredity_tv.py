import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.llm_heredity_tv import analyze_run, bootstrap_ci, pairs_for


def genomes():
    # founders A (seed 1), B (seed 2); A -> a1, a2; a1 -> a11; B -> b1
    return [
        {"genome_id": "gA", "parent_genome_id": "", "generation": 0, "seed_chain": [1]},
        {"genome_id": "gB", "parent_genome_id": "", "generation": 0, "seed_chain": [2]},
        {"genome_id": "ga1", "parent_genome_id": "gA", "generation": 1, "seed_chain": [1, 10]},
        {"genome_id": "ga2", "parent_genome_id": "gA", "generation": 1, "seed_chain": [1, 11]},
        {"genome_id": "gb1", "parent_genome_id": "gB", "generation": 1, "seed_chain": [2, 12]},
        {"genome_id": "ga11", "parent_genome_id": "ga1", "generation": 2, "seed_chain": [1, 10, 13]},
    ]


class TestPairs(unittest.TestCase):
    def test_pair_types(self):
        p = pairs_for(genomes(), 100, 0)
        self.assertEqual(sorted(p["parent_child"]), sorted([("gA", "ga1"), ("gA", "ga2"), ("gB", "gb1"), ("ga1", "ga11")]))
        self.assertEqual(p["siblings"], [("ga1", "ga2")])
        self.assertEqual(p["grandparent_grandchild"], [("gA", "ga11")])
        self.assertEqual(sorted(p["unrelated_same_generation"]),
                         sorted([("gA", "gB"), ("ga1", "gb1"), ("ga2", "gb1")]))
        self.assertEqual(len(pairs_for(genomes(), 2, 0)["unrelated_same_generation"]), 2)

    def test_analyze_run_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with (d / "genomes.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["genome_id", "parent_genome_id", "generation", "seed_chain"])
                w.writeheader()
                for g in genomes():
                    w.writerow({**g, "seed_chain": ";".join(map(str, g["seed_chain"]))})
            ids = [g["genome_id"] for g in genomes()]
            probs = np.zeros((len(ids), 3, 12), dtype=np.float32)
            probs[:, :, 0] = 1.0
            probs[ids.index("gB"), :, :] = 0
            probs[ids.index("gB"), :, 1] = 1.0  # gB differs completely (TV 1) from everyone else
            np.savez_compressed(d / "genome_probs.npz", genome_ids=np.array(ids), probs=probs)
            row = analyze_run(d, 100, 0)
            self.assertAlmostEqual(row["tv_parent_child"], 0.25)  # gB -> gb1 differs: 1 of 4 pairs has TV 1
            self.assertEqual(row["n_parent_child"], 4)
        lo, hi = bootstrap_ci([0.1, 0.1, 0.1])
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)


if __name__ == "__main__":
    unittest.main()
