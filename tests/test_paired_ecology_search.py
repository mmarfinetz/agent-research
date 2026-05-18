import unittest

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.search_ecology_ga import EcologyGenome
from analysis.search_paired_ecology_ga import (
    apply_genome_to_condition_config,
    score_paired_candidate_metrics,
)


class TestPairedEcologySearch(unittest.TestCase):
    def test_apply_genome_preserves_requested_condition(self):
        base_config = {
            "env": {"condition": "shared_regen", "shared_regen_scope": "local"},
            "evaluation": {"mode": "deterministic_argmax"},
        }
        genome = EcologyGenome(
            grid_size=6,
            food_density=0.08,
            food_patch_count=2,
            food_patch_radius=2,
            food_patch_boost=10.0,
            food_patch_background_scale=0.05,
            regen_base=8,
            shared_regen_gamma=5.0,
            shared_regen_local_radius=1,
            shared_regen_spillover_count=0,
            shared_regen_spillover_radius=0,
            shared_regen_spillover_threshold=0.0,
            shared_regen_patch_debt_increment=0.5,
            shared_regen_patch_debt_decay=0.05,
            shared_regen_patch_debt_delay_scale=0.25,
            shared_regen_patch_capacity_scale=0.2,
            shared_regen_patch_min_capacity_fraction=0.5,
            consumption_window=25,
        )
        floor_config = apply_genome_to_condition_config(base_config=base_config, genome=genome, condition="independent")
        shared_config = apply_genome_to_condition_config(base_config=base_config, genome=genome, condition="shared_regen")
        self.assertEqual(floor_config["env"]["condition"], "independent")
        self.assertEqual(shared_config["env"]["condition"], "shared_regen")
        self.assertEqual(floor_config["env"]["shared_regen_scope"], "patch")
        self.assertEqual(floor_config["evaluation"]["mode"], "stochastic_sample")

    def test_score_paired_candidate_rewards_positive_gap(self):
        shared_rows = [
            {"seed": 0, "C_policy_alive": 0.06, "lifetime_sampled": 140.0, "share_rate_sampled": 0.08},
            {"seed": 1, "C_policy_alive": 0.07, "lifetime_sampled": 150.0, "share_rate_sampled": 0.09},
        ]
        floor_rows = [
            {"seed": 0, "C_policy_alive": 0.04, "lifetime_sampled": 110.0, "share_rate_sampled": 0.06},
            {"seed": 1, "C_policy_alive": 0.05, "lifetime_sampled": 120.0, "share_rate_sampled": 0.07},
        ]
        positive = score_paired_candidate_metrics(
            shared_rows=shared_rows,
            floor_rows=floor_rows,
            reference_ceiling_coupling=0.09,
            min_shared_lifetime=100.0,
        )
        negative = score_paired_candidate_metrics(
            shared_rows=floor_rows,
            floor_rows=shared_rows,
            reference_ceiling_coupling=0.09,
            min_shared_lifetime=100.0,
        )
        self.assertGreater(positive["gap_mean"], 0.0)
        self.assertGreater(positive["fitness"], negative["fitness"])
        self.assertEqual(positive["beats_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
