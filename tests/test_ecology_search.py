import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.search_ecology_ga import (
    SEARCH_SPACE,
    EcologyGenome,
    _load_reference_floor,
    apply_genome_to_config,
    mutate_genome,
    normalize_genome,
)


class TestEcologySearch(unittest.TestCase):
    def test_normalize_genome_clears_spillover_when_disabled(self):
        genome = EcologyGenome(
            grid_size=6,
            food_density=0.1,
            food_patch_count=2,
            food_patch_radius=2,
            food_patch_boost=10.0,
            food_patch_background_scale=0.0,
            regen_base=8,
            shared_regen_gamma=4.0,
            shared_regen_local_radius=1,
            shared_regen_spillover_count=0,
            shared_regen_spillover_radius=2,
            shared_regen_spillover_threshold=0.2,
            shared_regen_patch_debt_increment=0.35,
            shared_regen_patch_debt_decay=0.05,
            shared_regen_patch_debt_delay_scale=0.35,
            shared_regen_patch_capacity_scale=0.2,
            shared_regen_patch_min_capacity_fraction=0.4,
            consumption_window=25,
        )
        normalized = normalize_genome(genome)
        self.assertEqual(normalized.shared_regen_spillover_radius, 0)
        self.assertEqual(normalized.shared_regen_spillover_threshold, 0.0)
        self.assertEqual(normalized.food_density, 0.08)

    def test_mutate_genome_keeps_values_in_search_space(self):
        rng = np.random.RandomState(0)
        genome = EcologyGenome(
            grid_size=6,
            food_density=0.08,
            food_patch_count=2,
            food_patch_radius=1,
            food_patch_boost=10.0,
            food_patch_background_scale=0.0,
            regen_base=8,
            shared_regen_gamma=4.0,
            shared_regen_local_radius=1,
            shared_regen_spillover_count=0,
            shared_regen_spillover_radius=0,
            shared_regen_spillover_threshold=0.0,
            shared_regen_patch_debt_increment=0.35,
            shared_regen_patch_debt_decay=0.05,
            shared_regen_patch_debt_delay_scale=0.35,
            shared_regen_patch_capacity_scale=0.2,
            shared_regen_patch_min_capacity_fraction=0.4,
            consumption_window=25,
        )
        mutated = mutate_genome(genome=genome, rng=rng, mutation_rate=1.0)
        for key, options in SEARCH_SPACE.items():
            self.assertIn(getattr(mutated, key), options)

    def test_apply_genome_to_config_sets_patch_shared_regen(self):
        base_config = {
            "env": {"condition": "shared_regen", "shared_regen_scope": "local"},
            "train": {"actor_mode": "share_context_joint_trigger"},
            "evaluation": {"mode": "deterministic_argmax"},
        }
        genome = EcologyGenome(
            grid_size=8,
            food_density=0.06,
            food_patch_count=3,
            food_patch_radius=2,
            food_patch_boost=12.0,
            food_patch_background_scale=0.05,
            regen_base=10,
            shared_regen_gamma=5.0,
            shared_regen_local_radius=2,
            shared_regen_spillover_count=1,
            shared_regen_spillover_radius=2,
            shared_regen_spillover_threshold=0.1,
            shared_regen_patch_debt_increment=0.5,
            shared_regen_patch_debt_decay=0.03,
            shared_regen_patch_debt_delay_scale=0.5,
            shared_regen_patch_capacity_scale=0.3,
            shared_regen_patch_min_capacity_fraction=0.3,
            consumption_window=35,
        )
        config = apply_genome_to_config(base_config=base_config, genome=genome)
        self.assertEqual(config["env"]["condition"], "shared_regen")
        self.assertEqual(config["env"]["shared_regen_scope"], "patch")
        self.assertEqual(config["env"]["grid_size"], 8)
        self.assertEqual(config["evaluation"]["mode"], "stochastic_sample")

    def test_load_reference_floor_averages_multiple_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path_a = Path(tmpdir) / "a.csv"
            path_b = Path(tmpdir) / "b.csv"
            path_a.write_text("C_policy_alive\n0.02\n", encoding="utf-8")
            path_b.write_text("C_policy_alive\n0.04\n", encoding="utf-8")
            value = _load_reference_floor([path_a, path_b], fallback_value=None)
        self.assertAlmostEqual(value, 0.03)


if __name__ == "__main__":
    unittest.main()
