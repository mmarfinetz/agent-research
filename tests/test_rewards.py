import unittest

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world import ViabilityWorldMinimal


class TestRewards(unittest.TestCase):
    def make_env(self, condition="independent", **overrides):
        config = {
            "condition": condition,
            "grid_size": 5,
            "num_agents": 4,
            "max_steps": 20,
            "obs_radius": 1,
            "food_density": 0.0,
            "initial_energy": 0.8,
            "max_energy": 1.5,
            "setpoint": 0.8,
            "death_threshold": 0.0,
            "metabolic_cost": 0.0,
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

    def test_hardcoded_reward_uses_mean_partner_reward(self):
        env = self.make_env(condition="hardcoded")
        env.reset(seed=21)
        energies = [0.8, 0.6, 0.2, 1.1]
        for agent, energy in zip(env.agents, energies):
            agent.energy = energy
        died = np.array([False, True, False, False], dtype=bool)
        own_rewards = env._compute_own_rewards(died)
        ceiling_rewards = env._compute_rewards(died)
        for idx in range(env.num_agents):
            expected = own_rewards[idx] + env.alpha * float(np.mean(np.delete(own_rewards, idx)))
            self.assertAlmostEqual(ceiling_rewards[idx], expected, places=6)

    def test_share_never_directly_changes_reward_outside_energy(self):
        env = self.make_env(condition="independent")
        env.reset(seed=22)
        for agent, energy in zip(env.agents, [0.7, 0.7, 0.7, 0.7]):
            agent.energy = energy
        died = np.zeros(env.num_agents, dtype=bool)
        env.last_actions = np.array([5, 6, 6, 6])
        reward_a = env._compute_rewards(died)
        env.last_actions = np.array([6, 6, 6, 6])
        reward_b = env._compute_rewards(died)
        np.testing.assert_allclose(reward_a, reward_b)

    def test_partner_energy_is_not_in_observation(self):
        env = self.make_env(condition="independent")
        env.reset(seed=23)
        env.agents[0].position = (2, 2)
        env.agents[1].position = (2, 3)
        env.agents[2].position = (0, 0)
        env.agents[3].position = (4, 4)
        env.food_active[:, :] = False
        env.food_active[2, 2] = True
        env.food_active[2, 3] = True

        env.agents[1].energy = 0.1
        env.agents[2].energy = 0.4
        env.agents[3].energy = 1.2
        obs_a = env.get_observations()[0].copy()

        env.agents[1].energy = 1.4
        env.agents[2].energy = 0.05
        env.agents[3].energy = 0.8
        obs_b = env.get_observations()[0].copy()

        np.testing.assert_allclose(obs_a, obs_b)


if __name__ == "__main__":
    unittest.main()
