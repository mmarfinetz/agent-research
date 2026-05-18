import unittest

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.search_architectures_ga import (
    SEARCH_SPACE,
    CandidateGenome,
    _aggregate_metrics,
    apply_genome_to_config,
    mutate_genome,
    normalize_genome,
    score_candidate_metrics,
)


class TestArchitectureSearch(unittest.TestCase):
    def test_normalize_genome_clamps_nonrollout_horizon(self):
        genome = CandidateGenome(
            actor_mode="share_trigger",
            hidden_size=64,
            observation_stack=3,
            use_centralized_critic=True,
            learning_rate=0.0003,
            entropy_coef=0.005,
            ppo_epochs=6,
            warmstart_policy="greedy_forage",
            warmstart_balance_actions=False,
            warmstart_learning_rate=0.003,
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
            share_credit_mode="future_own_value_delta",
            share_credit_aux_coef=0.0,
            share_credit_rollout_horizon=6,
            share_credit_positive_only=True,
            share_credit_margin=0.0,
            share_credit_update_epochs=8,
            share_credit_update_learning_rate=0.01,
        )
        normalized = normalize_genome(genome)
        self.assertEqual(normalized.share_credit_rollout_horizon, 1)
        self.assertEqual(normalized.observation_stack, 2)

    def test_mutate_genome_keeps_values_in_search_space(self):
        rng = np.random.RandomState(0)
        genome = CandidateGenome(
            actor_mode="share_trigger",
            hidden_size=64,
            observation_stack=1,
            use_centralized_critic=True,
            learning_rate=0.0003,
            entropy_coef=0.005,
            ppo_epochs=6,
            warmstart_policy="greedy_forage",
            warmstart_balance_actions=False,
            warmstart_learning_rate=0.003,
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
            share_credit_mode="rollout_future_own_value_delta",
            share_credit_aux_coef=0.0,
            share_credit_rollout_horizon=4,
            share_credit_positive_only=True,
            share_credit_margin=0.0,
            share_credit_update_epochs=8,
            share_credit_update_learning_rate=0.01,
        )
        mutated = mutate_genome(genome=genome, rng=rng, mutation_rate=1.0)
        for key, options in SEARCH_SPACE.items():
            self.assertIn(getattr(mutated, key), options)

    def test_apply_genome_to_config_sets_stochastic_eval(self):
        base_config = {
            "env": {"condition": "shared_regen"},
            "train": {"actor_mode": "share_trigger"},
            "evaluation": {"mode": "deterministic_argmax"},
        }
        genome = CandidateGenome(
            actor_mode="share_context_joint_trigger",
            hidden_size=96,
            observation_stack=3,
            use_centralized_critic=False,
            learning_rate=0.0001,
            entropy_coef=0.003,
            ppo_epochs=8,
            warmstart_policy="homeostatic_forage",
            warmstart_balance_actions=True,
            warmstart_learning_rate=0.001,
            share_trigger_threshold=0.12,
            share_gate_bias_init=-2.0,
            share_credit_mode="rollout_future_own_value_delta",
            share_credit_aux_coef=2.5,
            share_credit_rollout_horizon=4,
            share_credit_positive_only=False,
            share_credit_margin=0.02,
            share_credit_update_epochs=12,
            share_credit_update_learning_rate=0.02,
        )
        config = apply_genome_to_config(
            base_config=base_config,
            genome=genome,
            train_total_updates=5,
            train_episodes_per_update=2,
            warmstart_epochs=10,
            warmstart_episodes=3,
        )
        self.assertEqual(config["train"]["actor_mode"], "share_context_joint_trigger")
        self.assertEqual(config["train"]["learning_rate"], 0.0001)
        self.assertEqual(config["train"]["warmstart_policy"], "homeostatic_forage")
        self.assertTrue(config["train"]["warmstart_balance_actions"])
        self.assertEqual(config["train"]["share_credit_aux_coef"], 2.5)
        self.assertEqual(config["train"]["total_updates"], 5)
        self.assertEqual(config["train"]["warmstart_epochs"], 10)
        self.assertEqual(config["evaluation"]["mode"], "stochastic_sample")

    def test_aggregate_metrics_means_numeric_fields(self):
        aggregate = _aggregate_metrics(
            [
                {"condition": "shared_regen", "C_policy_alive": 0.02, "lifetime_sampled": 90.0, "seed": 1},
                {"condition": "shared_regen", "C_policy_alive": 0.04, "lifetime_sampled": 110.0, "seed": 2},
            ]
        )
        self.assertEqual(aggregate["condition"], "shared_regen")
        self.assertAlmostEqual(aggregate["C_policy_alive"], 0.03)
        self.assertAlmostEqual(aggregate["lifetime_sampled"], 100.0)
        self.assertEqual(aggregate["seed_count"], 2)

    def test_score_candidate_metrics_uses_floor_gap(self):
        metrics = {
            "C_policy_alive": 0.03,
            "C_argmax_alive": 0.02,
            "lifetime_sampled": 120.0,
            "share_rate_sampled": 0.08,
            "death_rate_sampled": 0.85,
            "first_death_step_sampled": 18.0,
        }
        score = score_candidate_metrics(metrics=metrics, reference_floor=0.04, min_lifetime=100.0)
        self.assertLess(score.components["gap_over_floor"], 0.0)
        self.assertLess(score.fitness, 0.03)


if __name__ == "__main__":
    unittest.main()
