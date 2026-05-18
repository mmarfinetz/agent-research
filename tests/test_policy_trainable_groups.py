from __future__ import annotations

import unittest

import numpy as np

from train.policies import SimpleActorCriticPolicy


class PolicyTrainableGroupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = SimpleActorCriticPolicy(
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
        self.obs = np.random.RandomState(0).randn(8, 154)

    def test_share_credit_update_share_head_only_preserves_trunk(self) -> None:
        w1_before = self.policy.params["W1"].copy()
        w_other_before = self.policy.params["W_pi_other"].copy()
        w_share_before = self.policy.params["W_share"].copy()

        stats = self.policy.share_credit_update(
            obs=self.obs,
            targets=np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64),
            weights=np.ones(8, dtype=np.float64),
            learning_rate=0.05,
            epochs=2,
            minibatch_size=4,
            max_grad_norm=10.0,
            trainable_param_group="share_head_only",
        )

        self.assertGreater(stats["share_credit_direct_samples"], 0.0)
        self.assertFalse(np.allclose(self.policy.params["W_share"], w_share_before))
        self.assertTrue(np.allclose(self.policy.params["W1"], w1_before))
        self.assertTrue(np.allclose(self.policy.params["W_pi_other"], w_other_before))

    def test_ppo_update_share_head_only_preserves_trunk(self) -> None:
        forward = self.policy.forward(self.obs, critic_obs=self.obs)
        batch = {
            "obs": self.obs,
            "critic_obs": self.obs,
            "actions": np.array([5, 0, 5, 1, 5, 2, 5, 3], dtype=np.int64),
            "old_log_probs": np.log(np.clip(forward["probs"][np.arange(8), np.array([5, 0, 5, 1, 5, 2, 5, 3])], 1e-8, 1.0)),
            "advantages": np.zeros(8, dtype=np.float64),
            "returns": forward["values"] + 0.5,
            "share_credit_targets": np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int64),
            "share_credit_weights": np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64),
        }
        w1_before = self.policy.params["W1"].copy()
        w_other_before = self.policy.params["W_pi_other"].copy()
        w_share_before = self.policy.params["W_share"].copy()

        stats = self.policy.ppo_update(
            batch=batch,
            learning_rate=0.05,
            clip_ratio=0.2,
            value_coef=0.5,
            entropy_coef=0.0,
            ppo_epochs=1,
            minibatch_size=8,
            max_grad_norm=10.0,
            share_credit_aux_coef=1.0,
            trainable_param_group="share_head_only",
        )

        self.assertGreaterEqual(stats["share_credit_samples"], 4.0)
        self.assertFalse(np.allclose(self.policy.params["W_share"], w_share_before))
        self.assertTrue(np.allclose(self.policy.params["W1"], w1_before))
        self.assertTrue(np.allclose(self.policy.params["W_pi_other"], w_other_before))

    def test_ppo_update_share_branch_plus_trunk_freezes_nonshare_head(self) -> None:
        policy = SimpleActorCriticPolicy(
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
        forward = policy.forward(self.obs, critic_obs=self.obs)
        batch = {
            "obs": self.obs,
            "critic_obs": self.obs,
            "actions": np.array([5, 0, 5, 1, 5, 2, 5, 3], dtype=np.int64),
            "old_log_probs": np.log(np.clip(forward["probs"][np.arange(8), np.array([5, 0, 5, 1, 5, 2, 5, 3])], 1e-8, 1.0)),
            "advantages": np.zeros(8, dtype=np.float64),
            "returns": forward["values"] + 0.5,
            "share_credit_targets": np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int64),
            "share_credit_weights": np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64),
        }
        w1_before = policy.params["W1"].copy()
        w1_share_before = policy.params["W1_share"].copy()
        w_other_before = policy.params["W_pi_other"].copy()
        w_other_ctx_before = policy.params["W_pi_other_ctx"].copy()

        policy.ppo_update(
            batch=batch,
            learning_rate=0.05,
            clip_ratio=0.2,
            value_coef=0.5,
            entropy_coef=0.0,
            ppo_epochs=1,
            minibatch_size=8,
            max_grad_norm=10.0,
            share_credit_aux_coef=1.0,
            trainable_param_group="share_branch_plus_trunk",
        )

        self.assertFalse(np.allclose(policy.params["W1"], w1_before))
        self.assertFalse(np.allclose(policy.params["W1_share"], w1_share_before))
        self.assertTrue(np.allclose(policy.params["W_pi_other"], w_other_before))
        self.assertTrue(np.allclose(policy.params["W_pi_other_ctx"], w_other_ctx_before))


if __name__ == "__main__":
    unittest.main()
