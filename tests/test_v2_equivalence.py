"""ViabilityWorldV2 with messages, births and kinship disabled must reproduce
ViabilityWorldMinimal step for step (same seed, same actions)."""

import unittest

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world import ViabilityWorldMinimal
from envs.viability_world_v2 import ViabilityWorldV2

BASE_CONFIGS = [
    {"condition": "independent", "grid_size": 6, "num_agents": 4, "max_steps": 60, "food_density": 0.2},
    {"condition": "shared_regen", "grid_size": 8, "num_agents": 3, "max_steps": 60, "food_density": 0.15,
     "metabolic_cost": 0.06},
    {"condition": "hardcoded", "grid_size": 5, "num_agents": 4, "max_steps": 60, "alpha": 2.0,
     "share_amount": 0.5, "metabolic_cost": 0.08},
    {"condition": "shared_regen", "grid_size": 10, "num_agents": 4, "max_steps": 60, "food_patch_count": 2,
     "food_patch_radius": 2, "food_patch_boost": 3.0, "shared_regen_scope": "patch",
     "shared_regen_spillover_count": 1, "shared_regen_patch_debt_increment": 0.2,
     "shared_regen_patch_debt_decay": 0.01, "shared_regen_patch_capacity_scale": 0.5},
]


def _compare_info(test, info_a, info_b):
    for key, value in info_a.items():
        test.assertIn(key, info_b)
        test.assertEqual(value, info_b[key], key)


class TestV2Equivalence(unittest.TestCase):
    def run_pair(self, config, seed, action_seed, explicit_off):
        extra = {}
        if explicit_off:
            extra = {"message_mode": "none", "births_enabled": False, "observe_kinship": False,
                     "max_population": 9}
        base = ViabilityWorldMinimal(seed=seed, **config)
        v2 = ViabilityWorldV2(seed=seed, **config, **extra)
        self.assertEqual(v2.action_space_n, base.action_space_n)
        self.assertEqual(v2.observation_dim, base.observation_dim)
        self.assertEqual(v2.num_agents, base.num_agents)
        rng = np.random.RandomState(action_seed)
        for episode in range(2):
            obs_a = base.reset(seed=seed + episode)
            obs_b = v2.reset(seed=seed + episode)
            np.testing.assert_array_equal(obs_a, obs_b)
            _compare_info(self, base.last_info, v2.last_info)
            np.testing.assert_array_equal(base.get_action_masks(), v2.get_action_masks())
            done = False
            while not done:
                actions = rng.randint(0, 7, size=base.num_agents)
                out_a = base.step(actions)
                out_b = v2.step(actions)
                np.testing.assert_array_equal(out_a[0], out_b[0])
                np.testing.assert_array_equal(out_a[1], out_b[1])
                self.assertEqual(out_a[2], out_b[2])
                _compare_info(self, out_a[3], out_b[3])
                np.testing.assert_array_equal(base.get_action_masks(), v2.get_action_masks())
                np.testing.assert_array_equal(base.food_active, v2.food_active)
                np.testing.assert_array_equal(base.food_timer, v2.food_timer)
                done = out_a[2]
            state_a, state_b = base.clone_state(), v2.clone_state()
            for key in state_a:
                if key == "rng_state":
                    self.assertEqual(state_a[key][0], state_b[key][0])
                    np.testing.assert_array_equal(state_a[key][1], state_b[key][1])
                    self.assertEqual(state_a[key][2:], state_b[key][2:])
                elif isinstance(state_a[key], np.ndarray):
                    np.testing.assert_array_equal(state_a[key], state_b[key])
                elif key == "last_info":
                    _compare_info(self, state_a[key], state_b[key])
                elif key == "history":
                    self.assertEqual(len(state_a[key]), len(state_b[key]))
                    for row_a, row_b in zip(state_a[key], state_b[key]):
                        _compare_info(self, row_a, row_b)
                elif key == "agents":
                    for row_a, row_b in zip(state_a[key], state_b[key]):
                        for field, value in row_a.items():
                            self.assertEqual(value, row_b[field])
                else:
                    self.assertEqual(state_a[key], state_b[key], key)

    def test_trajectories_match_on_several_seeds(self):
        for config_idx, config in enumerate(BASE_CONFIGS):
            for seed in (0, 7, 123):
                with self.subTest(config=config_idx, seed=seed):
                    self.run_pair(config, seed=seed, action_seed=1000 + seed, explicit_off=False)

    def test_explicitly_disabled_features_match(self):
        # max_population is ignored when births are disabled.
        for config_idx, config in enumerate(BASE_CONFIGS):
            with self.subTest(config=config_idx):
                self.run_pair(config, seed=5, action_seed=99, explicit_off=True)

    def test_default_env_matches(self):
        self.run_pair({"max_steps": 120}, seed=3, action_seed=4, explicit_off=False)


if __name__ == "__main__":
    unittest.main()
