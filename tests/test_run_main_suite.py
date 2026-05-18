from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.run_main_suite import initialize_policy_from_checkpoint, resolve_init_checkpoint_path
from train.common import save_pickle
from train.policies import SimpleActorCriticPolicy


class RunMainSuiteInitCheckpointTests(unittest.TestCase):
    def test_resolve_init_checkpoint_path_formats_seed_template(self) -> None:
        train_cfg = {"init_checkpoint_template": "/tmp/seed_{seed}.pkl"}
        self.assertEqual(resolve_init_checkpoint_path(train_cfg, seed=3), Path("/tmp/seed_3.pkl"))

    def test_initialize_policy_from_checkpoint_loads_matching_state(self) -> None:
        source_policy = SimpleActorCriticPolicy(
            obs_dim=154,
            base_observation_dim=77,
            action_dim=7,
            hidden_size=16,
            seed=0,
            critic_obs_dim=154,
            use_centralized_critic=False,
            actor_mode="share_context_joint_trigger",
            share_trigger_threshold=0.05,
            share_gate_bias_init=-2.0,
        )
        for name, value in source_policy.params.items():
            source_policy.params[name] = np.full_like(value, 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "seed_0.pkl"
            save_pickle(
                checkpoint_path,
                {
                    "state_dict": source_policy.state_dict(),
                    "meta": {
                        "hidden_size": 16,
                        "actor_mode": "share_context_joint_trigger",
                        "use_centralized_critic": False,
                        "observation_stack": 2,
                    },
                },
            )

            target_policy = SimpleActorCriticPolicy(
                obs_dim=154,
                base_observation_dim=77,
                action_dim=7,
                hidden_size=16,
                seed=1,
                critic_obs_dim=154,
                use_centralized_critic=False,
                actor_mode="share_context_joint_trigger",
                share_trigger_threshold=0.05,
                share_gate_bias_init=-2.0,
            )
            train_cfg = {
                "hidden_size": 16,
                "actor_mode": "share_context_joint_trigger",
                "use_centralized_critic": False,
                "observation_stack": 2,
                "init_checkpoint_path": str(checkpoint_path),
            }
            resolved = initialize_policy_from_checkpoint(target_policy, train_cfg, seed=0)
            self.assertEqual(resolved["checkpoint_path"], str(checkpoint_path))
            self.assertEqual(resolved["copied_parameters"], [])
            for name, value in target_policy.params.items():
                self.assertTrue(np.allclose(value, 0.25), msg=name)

    def test_initialize_policy_from_checkpoint_can_copy_main_encoder_into_split_share_encoder(self) -> None:
        source_policy = SimpleActorCriticPolicy(
            obs_dim=154,
            base_observation_dim=77,
            action_dim=7,
            hidden_size=16,
            seed=0,
            critic_obs_dim=154,
            use_centralized_critic=False,
            actor_mode="share_context_joint_trigger",
            share_trigger_threshold=0.05,
            share_gate_bias_init=-2.0,
        )
        for name, value in source_policy.params.items():
            source_policy.params[name] = np.full_like(value, 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "seed_0.pkl"
            save_pickle(
                checkpoint_path,
                {
                    "state_dict": source_policy.state_dict(),
                    "meta": {
                        "hidden_size": 16,
                        "actor_mode": "share_context_joint_trigger",
                        "use_centralized_critic": False,
                        "observation_stack": 2,
                    },
                },
            )

            target_policy = SimpleActorCriticPolicy(
                obs_dim=154,
                base_observation_dim=77,
                action_dim=7,
                hidden_size=16,
                seed=1,
                critic_obs_dim=154,
                use_centralized_critic=False,
                actor_mode="share_context_split_trigger",
                share_trigger_threshold=0.05,
                share_gate_bias_init=-2.0,
            )
            train_cfg = {
                "hidden_size": 16,
                "actor_mode": "share_context_split_trigger",
                "use_centralized_critic": False,
                "observation_stack": 2,
                "init_checkpoint_path": str(checkpoint_path),
                "init_checkpoint_require_arch_match": False,
                "init_checkpoint_copy_main_to_share_encoder": True,
            }
            resolved = initialize_policy_from_checkpoint(target_policy, train_cfg, seed=0)
            self.assertEqual(resolved["checkpoint_path"], str(checkpoint_path))
            self.assertEqual(
                resolved["copied_parameters"],
                [
                    {"target": "W1_share", "source": "W1"},
                    {"target": "b1_share", "source": "b1"},
                ],
            )
            self.assertTrue(np.allclose(target_policy.params["W1"], 0.25))
            self.assertTrue(np.allclose(target_policy.params["b1"], 0.25))
            self.assertTrue(np.allclose(target_policy.params["W1_share"], 0.25))
            self.assertTrue(np.allclose(target_policy.params["b1_share"], 0.25))
            obs = np.linspace(-0.5, 0.5, target_policy.obs_dim, dtype=np.float64)[None, :]
            source_probs = source_policy.action_probabilities(obs)
            target_probs = target_policy.action_probabilities(obs)
            self.assertTrue(np.allclose(source_probs, target_probs))


if __name__ == "__main__":
    unittest.main()
