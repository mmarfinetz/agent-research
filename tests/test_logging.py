import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world import ViabilityWorldMinimal
from train.evaluate import run_evaluation, write_csv
from train.policies import ScriptedPolicySet


class TestLogging(unittest.TestCase):
    def make_env(self, condition="independent", **overrides):
        config = {
            "condition": condition,
            "grid_size": 5,
            "num_agents": 4,
            "max_steps": 15,
            "obs_radius": 1,
            "food_density": 0.1,
            "initial_energy": 0.8,
            "max_energy": 1.5,
            "setpoint": 0.8,
            "death_threshold": 0.0,
            "metabolic_cost": 0.05,
            "food_gain": 0.3,
            "regen_base": 4,
            "shared_regen_gamma": 1.0,
            "consumption_window": 4,
            "share_amount": 0.2,
            "share_overhead": 0.05,
            "share_idle_cost": 0.01,
            "death_cost": 1.0,
            "alpha": 0.5,
        }
        config.update(overrides)
        return ViabilityWorldMinimal(seed=123, **config)

    def test_step_logging_has_required_fields(self):
        env = self.make_env()
        env.reset(seed=31)
        _, _, _, info = env.step([6, 6, 6, 6])
        required = {
            "episode_id",
            "timestep",
            "condition",
            "actions",
            "rewards",
            "energies",
            "positions",
            "alive",
            "died_this_step",
            "successful_forages",
            "share_events",
            "active_food_fraction",
            "consumption_rate_window",
            "energies_before",
        }
        self.assertTrue(required.issubset(set(info.keys())))

    def test_evaluation_writes_required_rollout_columns(self):
        env = self.make_env()
        rng = np.random.RandomState(32)
        episode_rows, pairwise_rows, summary = run_evaluation(
            env=env,
            seed=32,
            episodes=2,
            rng=rng,
            scripted_policy_name="random",
        )
        self.assertGreater(len(episode_rows), 0)
        self.assertGreater(len(pairwise_rows), 0)
        self.assertIn("mean_lifetime", episode_rows[0])
        self.assertIn("energy_j", pairwise_rows[0])
        self.assertIn("visible_ij", pairwise_rows[0])
        self.assertIn("action_i_argmax", pairwise_rows[0])
        self.assertIn("action_i_sampled", pairwise_rows[0])
        self.assertIn("pi_i_0", pairwise_rows[0])
        self.assertIn("share_rate", summary)

        with tempfile.TemporaryDirectory() as tmpdir:
            episode_path = Path(tmpdir) / "episode_metrics.csv"
            pairwise_path = Path(tmpdir) / "pairwise_rollouts.csv"
            write_csv(episode_path, episode_rows)
            write_csv(pairwise_path, pairwise_rows)
            episode_df = pd.read_csv(episode_path)
            pairwise_df = pd.read_csv(pairwise_path)
            self.assertTrue({"condition", "seed", "mean_lifetime"}.issubset(set(episode_df.columns)))
            self.assertTrue(
                {
                    "condition",
                    "seed",
                    "agent_i",
                    "agent_j",
                    "energy_i",
                    "energy_j",
                    "action_i",
                    "action_i_argmax",
                    "action_i_sampled",
                    "visible_ij",
                    "pi_i_0",
                }.issubset(set(pairwise_df.columns))
            )

    def test_scripted_policies_are_registered(self):
        for name in [
            "random",
            "greedy_forage",
            "share_if_adjacent_and_partner_low_proxy",
            "oracle_helper",
            "blind_neighbor_helper",
        ]:
            policy_fn = ScriptedPolicySet.by_name(name)
            self.assertTrue(callable(policy_fn))


if __name__ == "__main__":
    unittest.main()
