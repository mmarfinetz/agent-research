import unittest

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world import ViabilityWorldMinimal
from metrics.interventions import compute_interventional_coupling
from train.policies import SimpleActorCriticPolicy


class TestInterventions(unittest.TestCase):
    def test_interventional_coupling_supports_stacked_observations(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="shared_regen",
            grid_size=2,
            num_agents=4,
            max_steps=6,
            obs_radius=10,
            food_density=0.25,
            initial_energy=0.8,
            max_energy=1.5,
            setpoint=0.8,
            death_threshold=0.0,
            metabolic_cost=0.01,
            food_gain=0.3,
            regen_base=4,
            shared_regen_gamma=1.0,
            consumption_window=4,
            share_amount=0.4,
            share_overhead=0.0,
            share_idle_cost=0.0,
            death_cost=1.0,
            alpha=4.0,
        )
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim * 2,
            base_observation_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=16,
            seed=0,
        )

        result = compute_interventional_coupling(
            env=env,
            policy=policy,
            seed=0,
            episodes=1,
            horizon=1,
            sample_limit=1,
            distressed_energy=0.05,
            setpoint_energy=env.setpoint,
        )

        self.assertEqual(result["summary"]["samples"], 1)
        self.assertTrue(np.isfinite(result["summary"]["C_intervention"]))


if __name__ == "__main__":
    unittest.main()
