from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.search_hardcoded_seed04_margin import (
    CeilingCandidate,
    _empty_pair_accumulator,
    _parse_csv_values,
    _pair_score,
    apply_candidate_to_config,
    build_candidate_pool,
    candidate_from_config,
    load_shared_targets,
    score_candidate,
    shard_candidate_pool,
)


class HardcodedSeed04MarginSearchTests(unittest.TestCase):
    def test_apply_candidate_to_config_overrides_only_target_fields(self) -> None:
        config = {
            "env": {"alpha": 8.0, "grid_size": 6},
            "train": {
                "total_updates": 24,
                "share_credit_update_epochs": 16,
                "entropy_coef": 0.005,
                "learning_rate": 0.0003,
                "share_credit_update_learning_rate": 0.02,
                "share_credit_stride": 4,
            },
            "evaluation": {"mode": "deterministic_argmax"},
        }
        candidate = CeilingCandidate(
            alpha=14.0,
            total_updates=36,
            share_credit_update_epochs=24,
            entropy_coef=0.003,
            learning_rate=0.00015,
            share_credit_update_learning_rate=0.005,
            share_credit_stride=2,
        )
        updated = apply_candidate_to_config(config, candidate)
        self.assertEqual(updated["env"]["alpha"], 14.0)
        self.assertEqual(updated["train"]["total_updates"], 36)
        self.assertEqual(updated["train"]["share_credit_update_epochs"], 24)
        self.assertEqual(updated["train"]["entropy_coef"], 0.003)
        self.assertEqual(updated["train"]["learning_rate"], 0.00015)
        self.assertEqual(updated["train"]["share_credit_update_learning_rate"], 0.005)
        self.assertEqual(updated["train"]["share_credit_stride"], 2)
        self.assertEqual(updated["evaluation"]["mode"], "stochastic_sample")
        self.assertEqual(config["env"]["alpha"], 8.0)

    def test_pair_score_requires_both_conditions(self) -> None:
        stats = _empty_pair_accumulator()
        stats.distressed_prob_sum += np.array([0.1] * 7, dtype=np.float64)
        stats.distressed_count = 1
        self.assertTrue(np.isnan(_pair_score(stats.distressed_prob_sum, stats.distressed_count, stats.setpoint_prob_sum, stats.setpoint_count)))
        stats.setpoint_prob_sum += np.array([0.2] * 7, dtype=np.float64)
        stats.setpoint_count = 1
        self.assertTrue(np.isfinite(_pair_score(stats.distressed_prob_sum, stats.distressed_count, stats.setpoint_prob_sum, stats.setpoint_count)))

    def test_score_candidate_uses_min_margin(self) -> None:
        candidate = CeilingCandidate(alpha=14.0, total_updates=24, share_credit_update_epochs=24, entropy_coef=0.005)
        metrics = {
            0: {"C_policy_alive": 0.08, "C_policy_interacting_alive": 0.05, "lifetime_sampled": 130.0},
            4: {"C_policy_alive": 0.06, "C_policy_interacting_alive": 0.07, "lifetime_sampled": 140.0},
        }
        shared = {0: 0.07, 4: 0.05}
        score = score_candidate(candidate, metrics, shared)
        self.assertAlmostEqual(score["seed0_margin"], 0.01)
        self.assertAlmostEqual(score["seed4_margin"], 0.01)
        self.assertAlmostEqual(score["min_margin"], 0.01)
        self.assertAlmostEqual(score["objective_min_margin"], 0.01)

    def test_score_candidate_can_target_repair_seeds_with_guardrail(self) -> None:
        candidate = CeilingCandidate(alpha=14.0, total_updates=24, share_credit_update_epochs=24, entropy_coef=0.005)
        metrics = {
            0: {"C_policy_alive": 0.07, "C_policy_interacting_alive": 0.05, "lifetime_sampled": 130.0},
            3: {"C_policy_alive": 0.06, "C_policy_interacting_alive": 0.04, "lifetime_sampled": 140.0},
            4: {"C_policy_alive": 0.09, "C_policy_interacting_alive": 0.07, "lifetime_sampled": 150.0},
        }
        shared = {0: 0.06, 3: 0.065, 4: 0.08}
        score = score_candidate(candidate, metrics, shared, objective_seeds=[0, 4])
        self.assertAlmostEqual(score["objective_min_margin"], 0.01)
        self.assertAlmostEqual(score["guardrail_min_margin"], -0.005)
        self.assertAlmostEqual(score["min_margin"], -0.005)

    def test_build_candidate_pool_includes_anchors(self) -> None:
        base_candidate = CeilingCandidate(alpha=13.0, total_updates=24, share_credit_update_epochs=28, entropy_coef=0.004)
        pool = build_candidate_pool(max_candidates=6, rng=np.random.RandomState(0), base_candidate=base_candidate)
        self.assertGreaterEqual(len(pool), 4)
        self.assertEqual(pool[0], base_candidate)
        self.assertIn(CeilingCandidate(alpha=14.0, total_updates=36, share_credit_update_epochs=24, entropy_coef=0.003), pool)
        self.assertEqual(pool.count(base_candidate), 1)

    def test_candidate_from_config_reads_current_schedule(self) -> None:
        config = {
            "env": {"alpha": 13.0},
            "train": {
                "total_updates": 24,
                "share_credit_update_epochs": 28,
                "entropy_coef": 0.004,
                "learning_rate": 0.00015,
                "share_credit_update_learning_rate": 0.005,
                "share_credit_stride": 3,
            },
        }
        candidate = candidate_from_config(config)
        self.assertEqual(
            candidate,
            CeilingCandidate(
                alpha=13.0,
                total_updates=24,
                share_credit_update_epochs=28,
                entropy_coef=0.004,
                learning_rate=0.00015,
                share_credit_update_learning_rate=0.005,
                share_credit_stride=3,
            ),
        )

    def test_parse_csv_values_handles_empty_and_casts(self) -> None:
        self.assertIsNone(_parse_csv_values(None, float))
        self.assertIsNone(_parse_csv_values("", float))
        self.assertEqual(_parse_csv_values("13, 13.25", float), [13.0, 13.25])

    def test_build_candidate_pool_uses_custom_grid(self) -> None:
        base_candidate = CeilingCandidate(alpha=13.0, total_updates=24, share_credit_update_epochs=28, entropy_coef=0.004)
        pool = build_candidate_pool(
            max_candidates=4,
            rng=np.random.RandomState(0),
            base_candidate=base_candidate,
            alpha_values=[13.0],
            total_update_values=[24],
            share_credit_epoch_values=[26, 27],
            entropy_values=[0.004],
        )
        self.assertEqual(pool[0], base_candidate)
        self.assertIn(CeilingCandidate(alpha=13.0, total_updates=24, share_credit_update_epochs=26, entropy_coef=0.004), pool)
        self.assertIn(CeilingCandidate(alpha=13.0, total_updates=24, share_credit_update_epochs=27, entropy_coef=0.004), pool)
        self.assertLessEqual(len(pool), 4)

    def test_build_candidate_pool_sweeps_stability_knobs(self) -> None:
        base_candidate = CeilingCandidate(alpha=16.0, total_updates=20, share_credit_update_epochs=8, entropy_coef=0.001)
        pool = build_candidate_pool(
            max_candidates=4,
            rng=np.random.RandomState(0),
            base_candidate=base_candidate,
            alpha_values=[16.0],
            total_update_values=[20],
            share_credit_epoch_values=[8],
            entropy_values=[0.001],
            learning_rate_values=[0.0001, 0.0002],
            share_credit_learning_rate_values=[0.003, 0.01],
            share_credit_stride_values=[2],
        )
        self.assertEqual(pool[0], base_candidate)
        self.assertIn(
            CeilingCandidate(
                alpha=16.0,
                total_updates=20,
                share_credit_update_epochs=8,
                entropy_coef=0.001,
                learning_rate=0.0001,
                share_credit_update_learning_rate=0.003,
                share_credit_stride=2,
            ),
            pool,
        )

    def test_build_candidate_pool_can_exclude_base_candidate(self) -> None:
        base_candidate = CeilingCandidate(alpha=13.0, total_updates=24, share_credit_update_epochs=28, entropy_coef=0.004)
        pool = build_candidate_pool(
            max_candidates=3,
            rng=np.random.RandomState(0),
            base_candidate=base_candidate,
            include_base_candidate=False,
            alpha_values=[13.0],
            total_update_values=[24],
            share_credit_epoch_values=[26, 27, 28],
            entropy_values=[0.004],
        )
        self.assertNotIn(base_candidate, pool)
        self.assertTrue(pool)

    def test_shard_candidate_pool_preserves_global_indices(self) -> None:
        pool = [
            CeilingCandidate(alpha=float(idx), total_updates=20, share_credit_update_epochs=8, entropy_coef=0.001)
            for idx in range(6)
        ]
        shard = shard_candidate_pool(pool, candidate_index_modulo=3, candidate_index_remainder=1)
        self.assertEqual([idx for idx, _ in shard], [1, 4])
        self.assertEqual([candidate.alpha for _, candidate in shard], [1.0, 4.0])

    def test_load_shared_targets_reads_seed_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path0 = Path(tmpdir) / "seed0.csv"
            path4 = Path(tmpdir) / "seed4.csv"
            frame0 = pd.DataFrame([{"seed": 0, "C_policy_alive": 0.1}])
            frame4 = pd.DataFrame([{"seed": 4, "C_policy_alive": 0.2}])
            frame0.to_csv(path0, index=False)
            frame4.to_csv(path4, index=False)
            targets = load_shared_targets([path0, path4])
            self.assertEqual(targets, {0: 0.1, 4: 0.2})


if __name__ == "__main__":
    unittest.main()
