import unittest
from collections import deque

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world import ViabilityWorldMinimal


class TestEnvDynamics(unittest.TestCase):
    def make_env(self, condition="independent", **overrides):
        config = {
            "condition": condition,
            "grid_size": 5,
            "num_agents": 2,
            "max_steps": 20,
            "obs_radius": 1,
            "food_density": 0.0,
            "initial_energy": 0.8,
            "max_energy": 1.5,
            "setpoint": 0.8,
            "death_threshold": 0.0,
            "metabolic_cost": 0.1,
            "food_gain": 0.4,
            "regen_base": 4,
            "shared_regen_gamma": 2.0,
            "consumption_window": 4,
            "share_amount": 0.2,
            "share_overhead": 0.05,
            "share_idle_cost": 0.01,
            "death_cost": 1.0,
            "alpha": 0.5,
        }
        config.update(overrides)
        return ViabilityWorldMinimal(seed=123, **config)

    def test_seeded_trajectory_is_identical(self):
        env_a = self.make_env()
        env_b = self.make_env()
        obs_a = env_a.reset(seed=77)
        obs_b = env_b.reset(seed=77)
        np.testing.assert_allclose(obs_a, obs_b)

        action_plan = [
            np.array([6, 6]),
            np.array([1, 3]),
            np.array([4, 6]),
            np.array([5, 0]),
        ]
        for actions in action_plan:
            next_obs_a, rewards_a, done_a, info_a = env_a.step(actions)
            next_obs_b, rewards_b, done_b, info_b = env_b.step(actions)
            np.testing.assert_allclose(next_obs_a, next_obs_b)
            np.testing.assert_allclose(rewards_a, rewards_b)
            self.assertEqual(done_a, done_b)
            self.assertEqual(info_a["positions"], info_b["positions"])
            self.assertEqual(info_a["energies"], info_b["energies"])
            self.assertEqual(info_a["actions"], info_b["actions"])

    def test_passive_decay_reduces_energy_and_clips(self):
        env = self.make_env()
        env.reset(seed=11)
        env.agents[0].energy = 0.7
        env.step([6, 6])
        self.assertAlmostEqual(env.agents[0].energy, 0.6, places=6)

        env.agents[0].energy = 10.0
        env.step([6, 6])
        self.assertLessEqual(env.agents[0].energy, env.max_energy)

    def test_forage_only_works_on_active_food(self):
        env = self.make_env(metabolic_cost=0.0)
        env.reset(seed=12)
        env.agents[0].position = (2, 2)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_active[2, 2] = True
        env.food_timer[2, 2] = 0
        before = env.agents[0].energy
        env.step([4, 6])
        self.assertAlmostEqual(env.agents[0].energy, before + env.food_gain, places=6)

        after_success = env.agents[0].energy
        env.step([4, 6])
        self.assertAlmostEqual(env.agents[0].energy, after_success, places=6)

    def test_clustered_food_layout_respects_patch_support(self):
        env = self.make_env(
            food_density=1.0,
            food_patch_count=1,
            food_patch_radius=0,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
        )
        env.reset(seed=12)
        self.assertEqual(int(np.sum(env.food_active)), 1)
        self.assertEqual(int(np.sum(env.food_patch_ids >= 0)), 1)

    def test_death_occurs_below_threshold_and_dead_agents_do_not_move(self):
        env = self.make_env()
        env.reset(seed=13)
        env.agents[0].position = (1, 1)
        env.agents[0].energy = 0.05
        _, _, _, info = env.step([6, 6])
        self.assertFalse(env.agents[0].alive)
        self.assertTrue(info["died_this_step"][0])
        dead_position = env.agents[0].position
        env.step([1, 6])
        self.assertEqual(env.agents[0].position, dead_position)

    def test_episode_runs_to_fixed_horizon_even_if_all_agents_die(self):
        env = self.make_env(max_steps=5)
        env.reset(seed=17)
        env.agents[0].energy = 0.01
        env.agents[1].energy = 0.01
        _, _, done, _ = env.step([6, 6])
        self.assertFalse(done)
        for _ in range(4):
            _, _, done, _ = env.step([6, 6])
        self.assertTrue(done)

    def test_share_transfers_only_to_adjacent_agents_and_conserves_minus_overhead(self):
        env = self.make_env(metabolic_cost=0.0, share_idle_cost=0.0)
        env.reset(seed=14)
        env.agents[0].position = (2, 2)
        env.agents[1].position = (2, 3)
        env.agents[0].energy = 1.0
        env.agents[1].energy = 0.2
        before_total = sum(agent.energy for agent in env.agents)
        env.step([5, 6])
        after_total = sum(agent.energy for agent in env.agents)
        self.assertAlmostEqual(env.agents[1].energy, 0.2 + env.share_amount, places=6)
        self.assertAlmostEqual(after_total, before_total - env.share_overhead, places=6)

        env = self.make_env(metabolic_cost=0.0, share_idle_cost=0.01)
        env.reset(seed=15)
        env.agents[0].position = (0, 0)
        env.agents[1].position = (4, 4)
        env.agents[0].energy = 1.0
        env.step([5, 6])
        self.assertAlmostEqual(env.agents[0].energy, 0.99, places=6)
        self.assertAlmostEqual(env.agents[1].energy, 0.8, places=6)

    def test_shared_regen_slows_with_consumption(self):
        independent = self.make_env(condition="independent", metabolic_cost=0.0)
        shared = self.make_env(condition="shared_regen", metabolic_cost=0.0)
        for env in (independent, shared):
            env.reset(seed=16)
            env.agents[0].position = (2, 2)
            env.food_active[:, :] = False
            env.food_timer[:, :] = -1
            env.food_active[2, 2] = True
            env.food_timer[2, 2] = 0
        shared._consumption_history = deque([1.0, 1.0, 1.0, 1.0], maxlen=shared.consumption_window)
        independent.step([4, 6])
        shared.step([4, 6])
        self.assertGreater(shared.food_timer[2, 2], independent.food_timer[2, 2])

    def test_local_shared_regen_uses_local_consumption_pressure(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            shared_regen_scope="local",
            shared_regen_local_radius=1,
        )
        env.reset(seed=21)
        env.local_consumption_pressure[:, :] = 0.0
        env.local_consumption_pressure[2, 2] = 1.0
        self.assertGreater(env._current_regen_delay(x=2, y=2), env._current_regen_delay(x=0, y=0))

        state = env.clone_state()
        env.local_consumption_pressure[2, 2] = 0.0
        env.restore_state(state)
        self.assertAlmostEqual(float(env.local_consumption_pressure[2, 2]), 1.0)

    def test_patch_shared_regen_uses_patch_consumption_pressure(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            food_density=1.0,
            food_patch_count=2,
            food_patch_radius=0,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
            shared_regen_scope="patch",
        )
        env.reset(seed=22)
        env.food_patch_ids[:, :] = -1
        env.food_patch_ids[1, 1] = 0
        env.food_patch_ids[3, 3] = 1
        env.patch_consumption_pressure = np.array([1.0, 0.0], dtype=float)
        self.assertGreater(env._current_regen_delay(x=1, y=1), env._current_regen_delay(x=3, y=3))

        state = env.clone_state()
        env.patch_consumption_pressure[:] = 0.0
        env.restore_state(state)
        self.assertAlmostEqual(float(env.patch_consumption_pressure[0]), 1.0)

    def test_patch_regen_debt_increases_delay_and_survives_restore(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            food_density=1.0,
            food_patch_count=1,
            food_patch_radius=0,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
            shared_regen_scope="patch",
            shared_regen_patch_debt_increment=0.5,
            shared_regen_patch_debt_delay_scale=1.0,
        )
        env.reset(seed=26)
        env.food_patch_ids[:, :] = -1
        env.food_patch_ids[2, 2] = 0
        baseline_delay = env._current_regen_delay(x=2, y=2)

        env.agents[0].position = (2, 2)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_active[2, 2] = True
        env.food_timer[2, 2] = 0
        env.step([4, 6])

        self.assertGreater(env.patch_regen_debt[0], 0.0)
        self.assertGreater(env.food_timer[2, 2], baseline_delay)

        state = env.clone_state()
        env.patch_regen_debt[:] = 0.0
        env.restore_state(state)
        self.assertGreater(env.patch_regen_debt[0], 0.0)

    def test_patch_regen_capacity_limits_recovery(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            food_density=1.0,
            food_patch_count=1,
            food_patch_radius=1,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
            shared_regen_patch_capacity_scale=1.0,
            shared_regen_patch_min_capacity_fraction=0.34,
        )
        env.reset(seed=27)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_patch_ids[:, :] = -1
        env.food_patch_ids[2, 2] = 0
        env.food_patch_ids[2, 3] = 0
        env.food_patch_ids[3, 2] = 0
        env.patch_regen_debt = np.array([1.0], dtype=float)
        env.food_timer[2, 2] = 1
        env.food_timer[2, 3] = 1
        env.food_timer[3, 2] = 1

        env.step([6, 6])

        active_patch_cells = [
            (x, y)
            for x, y in [(2, 2), (2, 3), (3, 2)]
            if env.food_active[x, y]
        ]
        self.assertEqual(active_patch_cells, [(2, 2), (2, 3)])

    def test_patch_regen_debt_decays(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            food_density=1.0,
            food_patch_count=1,
            food_patch_radius=0,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
            shared_regen_patch_debt_decay=0.1,
        )
        env.reset(seed=28)
        env.patch_regen_debt = np.array([0.3], dtype=float)

        env.step([6, 6])

        self.assertAlmostEqual(float(env.patch_regen_debt[0]), 0.2, places=6)

    def test_shared_regen_patch_spillover_depletes_same_patch_food(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            food_density=1.0,
            food_patch_count=1,
            food_patch_radius=1,
            food_patch_boost=1.0,
            food_patch_background_scale=0.0,
            shared_regen_spillover_count=1,
        )
        env.reset(seed=23)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_patch_ids[:, :] = -1
        env.food_active[2, 2] = True
        env.food_active[2, 3] = True
        env.food_active[3, 2] = True
        env.food_timer[2, 2] = 0
        env.food_timer[2, 3] = 0
        env.food_timer[3, 2] = 0
        env.food_patch_ids[2, 2] = 0
        env.food_patch_ids[2, 3] = 0
        env.food_patch_ids[3, 2] = 0
        env.agents[0].position = (2, 2)
        env.agents[1].position = (0, 0)

        _, _, _, info = env.step([4, 6])

        self.assertFalse(env.food_active[2, 3])
        self.assertTrue(env.food_active[3, 2])
        self.assertGreater(env.food_timer[2, 3], 0)
        self.assertEqual(info["spillover_depletions"], 1)
        self.assertEqual(info["spillover_cells"], [(2, 3)])

    def test_shared_regen_spillover_uses_radius_without_patch_ids(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            shared_regen_spillover_count=1,
            shared_regen_spillover_radius=1,
        )
        env.reset(seed=24)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_patch_ids[:, :] = -1
        env.food_active[2, 2] = True
        env.food_active[2, 3] = True
        env.food_timer[2, 2] = 0
        env.food_timer[2, 3] = 0
        env.agents[0].position = (2, 2)
        env.agents[1].position = (4, 4)

        env.step([4, 6])

        self.assertFalse(env.food_active[2, 3])
        self.assertGreater(env.food_timer[2, 3], 0)

    def test_shared_regen_spillover_threshold_prevents_single_forage_collapse(self):
        env = self.make_env(
            condition="shared_regen",
            metabolic_cost=0.0,
            shared_regen_spillover_count=1,
            shared_regen_spillover_radius=1,
            shared_regen_spillover_threshold=0.5,
        )
        env.reset(seed=25)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.food_patch_ids[:, :] = -1
        env.food_active[2, 2] = True
        env.food_active[2, 3] = True
        env.food_timer[2, 2] = 0
        env.food_timer[2, 3] = 0
        env.agents[0].position = (2, 2)
        env.agents[1].position = (4, 4)

        _, _, _, info = env.step([4, 6])

        self.assertTrue(env.food_active[2, 3])
        self.assertEqual(info["spillover_depletions"], 0)

    def test_action_masks_disable_share_when_no_adjacent_recipient(self):
        env = self.make_env(metabolic_cost=0.0, share_idle_cost=0.0)
        env.reset(seed=19)
        env.agents[0].position = (0, 0)
        env.agents[1].position = (4, 4)
        masks = env.get_action_masks()
        self.assertEqual(float(masks[0, 5]), 0.0)

        env.agents[1].position = (0, 1)
        masks = env.get_action_masks()
        self.assertEqual(float(masks[0, 5]), 1.0)

    def test_barren_cells_do_not_instantly_regenerate(self):
        env = self.make_env(metabolic_cost=0.0)
        env.reset(seed=18)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.step([6, 6])
        self.assertFalse(env.food_active.any())


if __name__ == "__main__":
    unittest.main()
