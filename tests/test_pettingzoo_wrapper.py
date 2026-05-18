import unittest

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.pettingzoo_viability import ParallelViabilityWorldEnv, parallel_env


class TestPettingZooWrapper(unittest.TestCase):
    def make_env(self, **overrides):
        config = {
            "condition": "independent",
            "grid_size": 5,
            "num_agents": 3,
            "max_steps": 4,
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
        return parallel_env(seed=123, **config)

    def test_parallel_reset_returns_agent_dicts(self):
        env = self.make_env()
        observations, infos = env.reset(seed=7)
        self.assertIsInstance(env, ParallelViabilityWorldEnv)
        self.assertEqual(env.possible_agents, ["agent_0", "agent_1", "agent_2"])
        self.assertEqual(set(observations), set(env.possible_agents))
        self.assertEqual(set(infos), set(env.possible_agents))
        self.assertEqual(observations["agent_0"].shape, env.observation_space("agent_0").shape)
        self.assertTrue(env.action_space("agent_0").contains(6))
        self.assertFalse(env.action_space("agent_0").contains(7))

    def test_parallel_step_fills_missing_actions_with_wait(self):
        env = self.make_env(metabolic_cost=0.0)
        env.reset(seed=8)
        before_positions = [agent.position for agent in env.unwrapped.agents]
        observations, rewards, terminations, truncations, infos = env.step({"agent_0": 1})
        self.assertEqual(set(observations), set(env.possible_agents))
        self.assertEqual(set(rewards), set(env.possible_agents))
        self.assertFalse(any(truncations.values()))
        self.assertFalse(any(terminations.values()))
        self.assertEqual(infos["agent_1"]["last_step"]["actions"][1], 6)
        self.assertEqual(infos["agent_2"]["last_step"]["actions"][2], 6)
        self.assertNotEqual(env.unwrapped.agents[0].position, before_positions[0])

    def test_state_and_observe_are_copies(self):
        env = self.make_env()
        observations, _ = env.reset(seed=9)
        observed = env.observe("agent_0")
        observed[:] = -1.0
        self.assertFalse(np.allclose(env.observe("agent_0"), observed))
        state = env.state()
        self.assertEqual(state.shape, (env.unwrapped.num_agents * env.unwrapped.observation_dim,))
        observations["agent_0"][:] = -1.0
        self.assertFalse(np.allclose(env.observe("agent_0"), observations["agent_0"]))

    def test_agents_clear_on_truncation(self):
        env = self.make_env(max_steps=1)
        env.reset(seed=10)
        _, _, _, truncations, _ = env.step({agent: 6 for agent in env.agents})
        self.assertTrue(all(truncations.values()))
        self.assertEqual(env.agents, [])


if __name__ == "__main__":
    unittest.main()
