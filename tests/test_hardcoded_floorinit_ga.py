from __future__ import annotations

import unittest

from analysis.search_hardcoded_floorinit_ga import (
    FloorInitGenome,
    apply_genome_to_config,
    normalize_genome,
    score_metrics,
)


class HardcodedFloorInitGATests(unittest.TestCase):
    def test_normalize_zero_update_epochs_disables_auxiliary_credit(self) -> None:
        genome = normalize_genome(
            FloorInitGenome(
                alpha=12.0,
                total_updates=12,
                learning_rate=0.0003,
                entropy_coef=0.003,
                share_credit_aux_coef=1.0,
                share_credit_stride=1,
                share_credit_margin=0.02,
                share_credit_mode="hybrid_future_partner_delta",
                share_credit_positive_only=False,
                share_credit_update_epochs=0,
                share_credit_update_learning_rate=0.01,
            )
        )
        self.assertEqual(genome.share_credit_aux_coef, 0.0)
        self.assertEqual(genome.share_credit_stride, 0)
        self.assertEqual(genome.share_credit_margin, 0.0)

    def test_normalize_rollout_future_forces_positive_only(self) -> None:
        genome = normalize_genome(
            FloorInitGenome(
                alpha=12.0,
                total_updates=12,
                learning_rate=0.0003,
                entropy_coef=0.003,
                share_credit_aux_coef=1.0,
                share_credit_stride=1,
                share_credit_margin=0.0,
                share_credit_mode="rollout_future_own_value_delta",
                share_credit_positive_only=False,
                share_credit_update_epochs=4,
                share_credit_update_learning_rate=0.01,
            )
        )
        self.assertTrue(genome.share_credit_positive_only)

    def test_apply_genome_to_config_overrides_train_and_env_fields(self) -> None:
        base_config = {
            "env": {"alpha": 8.0},
            "train": {
                "total_updates": 8,
                "learning_rate": 0.0001,
                "entropy_coef": 0.002,
                "share_credit_aux_coef": 0.0,
                "share_credit_stride": 0,
                "share_credit_margin": 0.0,
                "share_credit_mode": "rollout_future_own_value_delta",
                "share_credit_positive_only": True,
                "share_credit_update_epochs": 0,
                "share_credit_update_learning_rate": 0.005,
            },
            "evaluation": {"mode": "deterministic_argmax"},
        }
        genome = FloorInitGenome(
            alpha=14.0,
            total_updates=24,
            learning_rate=0.0003,
            entropy_coef=0.004,
            share_credit_aux_coef=2.5,
            share_credit_stride=1,
            share_credit_margin=0.02,
            share_credit_mode="hybrid_future_partner_delta",
            share_credit_positive_only=False,
            share_credit_update_epochs=8,
            share_credit_update_learning_rate=0.02,
        )
        config = apply_genome_to_config(base_config, genome)
        self.assertEqual(config["env"]["alpha"], 14.0)
        self.assertEqual(config["train"]["total_updates"], 24)
        self.assertEqual(config["train"]["share_credit_update_epochs"], 8)
        self.assertEqual(config["train"]["share_credit_mode"], "hybrid_future_partner_delta")
        self.assertEqual(config["evaluation"]["mode"], "stochastic_sample")

    def test_score_metrics_reports_per_seed_margins(self) -> None:
        metrics_by_seed = {
            0: {"C_policy_alive": 0.08, "C_policy_interacting_alive": 0.1, "lifetime_sampled": 130.0},
            3: {"C_policy_alive": 0.06, "C_policy_interacting_alive": 0.09, "lifetime_sampled": 125.0},
            4: {"C_policy_alive": 0.09, "C_policy_interacting_alive": 0.11, "lifetime_sampled": 140.0},
        }
        shared_targets = {0: 0.07, 3: 0.055, 4: 0.08}
        score = score_metrics(metrics_by_seed=metrics_by_seed, shared_targets=shared_targets)
        self.assertAlmostEqual(score["seed0_margin"], 0.01)
        self.assertAlmostEqual(score["seed3_margin"], 0.005)
        self.assertAlmostEqual(score["seed4_margin"], 0.01)
        self.assertGreater(score["fitness"], 0.0)


if __name__ == "__main__":
    unittest.main()
