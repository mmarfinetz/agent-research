import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.run_main_suite import train_one_run
from envs.viability_world import ViabilityWorldMinimal
from train.evaluate import build_policy_from_checkpoint
from train.policies import ScriptedPolicySet, SimpleActorCriticPolicy
from train.train_ippo import (
    build_policy,
    build_behavior_clone_sample_weights,
    collect_episode,
    estimate_share_credit_targets,
)


class TestTrainingHarness(unittest.TestCase):
    def test_train_one_run_tracks_warmstart_snapshot(self):
        config = {
            "seed": 0,
            "env": {
                "condition": "hardcoded",
                "grid_size": 5,
                "num_agents": 4,
                "max_steps": 12,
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
                "share_amount": 0.4,
                "share_overhead": 0.0,
                "share_idle_cost": 0.0,
                "death_cost": 1.0,
                "alpha": 4.0,
            },
            "train": {
                "total_updates": 0,
                "episodes_per_update": 1,
                "ppo_epochs": 1,
                "minibatch_size": 32,
                "learning_rate": 0.0003,
                "hidden_size": 16,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_ratio": 0.2,
                "value_coef": 0.5,
                "entropy_coef": 0.0,
                "max_grad_norm": 0.5,
                "eval_episodes": 2,
                "warmstart_policy": "greedy_forage",
                "warmstart_episodes": 1,
                "warmstart_seed_span": 1,
                "warmstart_epochs": 1,
                "warmstart_learning_rate": 0.001,
                "warmstart_minibatch_size": 32,
                "track_warmstart_eval": True,
            },
            "evaluation": {
                "episodes": 2,
                "mode": "stochastic_sample",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            result = train_one_run(config=config, seed=0, output_dir=output_dir)
            self.assertIsNotNone(result["warmstart_eval"])
            self.assertTrue((output_dir / "warmstart_checkpoint.pkl").exists())
            self.assertTrue((output_dir / "warmstart_eval_summary.json").exists())
            self.assertTrue((output_dir / "warmstart_eval_episode_metrics.csv").exists())
            self.assertTrue((output_dir / "latest_checkpoint.pkl").exists())

    def test_train_one_run_supports_centralized_critic_checkpoint_loading(self):
        config = {
            "seed": 0,
            "env": {
                "condition": "hardcoded",
                "grid_size": 5,
                "num_agents": 4,
                "max_steps": 10,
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
                "share_amount": 0.4,
                "share_overhead": 0.0,
                "share_idle_cost": 0.0,
                "death_cost": 1.0,
                "alpha": 4.0,
            },
            "train": {
                "total_updates": 1,
                "episodes_per_update": 1,
                "ppo_epochs": 1,
                "minibatch_size": 32,
                "learning_rate": 0.0003,
                "hidden_size": 16,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_ratio": 0.2,
                "value_coef": 0.5,
                "entropy_coef": 0.0,
                "max_grad_norm": 0.5,
                "eval_episodes": 2,
                "warmstart_policy": "blind_neighbor_helper",
                "warmstart_episodes": 1,
                "warmstart_seed_span": 1,
                "warmstart_epochs": 1,
                "warmstart_learning_rate": 0.001,
                "warmstart_minibatch_size": 32,
                "track_warmstart_eval": True,
                "use_centralized_critic": True,
            },
            "evaluation": {
                "episodes": 2,
                "mode": "stochastic_sample",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            result = train_one_run(config=config, seed=0, output_dir=output_dir)
            self.assertEqual(len(result["training_rows"]), 1)
            env = ViabilityWorldMinimal(seed=0, **config["env"])
            policy, meta = build_policy_from_checkpoint(
                output_dir / "latest_checkpoint.pkl",
                obs_dim=env.observation_dim,
                action_dim=env.action_space_n,
            )
            self.assertTrue(policy.use_centralized_critic)
            self.assertGreater(policy.critic_obs_dim, env.observation_dim)
            self.assertTrue(bool(meta["use_centralized_critic"]))
            self.assertEqual(int(meta["critic_observation_dim"]), policy.critic_obs_dim)

    def test_collect_episode_supports_observation_stack(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="hardcoded",
            grid_size=5,
            num_agents=4,
            max_steps=10,
            obs_radius=1,
            food_density=0.1,
            initial_energy=0.8,
            max_energy=1.5,
            setpoint=0.8,
            death_threshold=0.0,
            metabolic_cost=0.05,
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
        train_cfg = {
            "hidden_size": 16,
            "use_centralized_critic": True,
            "actor_mode": "share_trigger",
            "share_trigger_threshold": 0.08,
            "share_gate_bias_init": -3.0,
            "observation_stack": 3,
        }
        policy = build_policy(env=env, train_cfg=train_cfg, seed=0)
        result = collect_episode(
            env=env,
            policy=policy,
            rng=np.random.RandomState(0),
            gamma=0.99,
            gae_lambda=0.95,
            seed=0,
            share_credit_aux_coef=1.0,
            share_credit_stride=2,
            share_credit_margin=0.0,
            share_credit_mode="partner_reward_delta",
        )
        self.assertEqual(policy.obs_dim, env.observation_dim * 3)
        self.assertEqual(result["batch"]["obs"].shape[1], env.observation_dim * 3)
        self.assertEqual(result["batch"]["critic_obs"].shape[1], policy.critic_obs_dim)

    def test_train_one_run_logs_auxiliary_bc_anchor_stats(self):
        config = {
            "seed": 0,
            "env": {
                "condition": "hardcoded",
                "grid_size": 5,
                "num_agents": 4,
                "max_steps": 10,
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
                "share_amount": 0.4,
                "share_overhead": 0.0,
                "share_idle_cost": 0.0,
                "death_cost": 1.0,
                "alpha": 4.0,
            },
            "train": {
                "total_updates": 1,
                "episodes_per_update": 1,
                "ppo_epochs": 1,
                "minibatch_size": 32,
                "learning_rate": 0.0003,
                "hidden_size": 16,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_ratio": 0.2,
                "value_coef": 0.5,
                "entropy_coef": 0.0,
                "max_grad_norm": 0.5,
                "eval_episodes": 2,
                "warmstart_policy": "greedy_forage",
                "warmstart_episodes": 1,
                "warmstart_seed_span": 1,
                "warmstart_epochs": 1,
                "warmstart_learning_rate": 0.001,
                "warmstart_minibatch_size": 32,
                "track_warmstart_eval": True,
                "use_centralized_critic": True,
                "auxiliary_bc_policy": "greedy_forage",
                "auxiliary_bc_episodes": 1,
                "auxiliary_bc_seed_span": 1,
                "auxiliary_bc_epochs": 1,
                "auxiliary_bc_learning_rate": 0.001,
                "auxiliary_bc_minibatch_size": 32,
                "auxiliary_bc_every_updates": 1,
            },
            "evaluation": {
                "episodes": 2,
                "mode": "stochastic_sample",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            result = train_one_run(config=config, seed=0, output_dir=output_dir)
            row = result["training_rows"][0]
            self.assertIn("aux_bc_loss", row)
            self.assertIn("aux_bc_accuracy", row)
            self.assertIn("aux_bc_grad_norm", row)
            self.assertIn("aux_bc_samples", row)
            self.assertGreater(row["aux_bc_samples"], 0.0)

    def test_behavior_clone_sample_weights_upweight_rare_actions(self):
        actions = np.array([0, 0, 0, 4, 4, 5], dtype=np.int64)
        weights = build_behavior_clone_sample_weights(
            actions=actions,
            action_dim=7,
            balance_actions=True,
            max_weight=10.0,
        )
        self.assertIsNotNone(weights)
        self.assertGreater(weights[-1], weights[0])
        self.assertAlmostEqual(float(np.mean(weights)), 1.0, places=6)

    def test_share_gate_actor_outputs_valid_distribution(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=6,
            action_dim=7,
            hidden_size=8,
            seed=0,
            actor_mode="share_gate",
        )
        obs = np.ones((3, 6), dtype=np.float64)
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0))
        self.assertEqual(step.probs.shape, (3, 7))
        self.assertTrue(np.allclose(np.sum(step.probs, axis=1), 1.0))
        self.assertTrue(np.all(step.probs[:, 5] >= 0.0))

    def test_share_trigger_actor_uses_gate_for_deterministic_action(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=4,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.2,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = 0.0
        policy.params["b_pi_other"][2] = 2.0

        obs = np.ones((1, 4), dtype=np.float64)
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0))
        self.assertEqual(int(step.deterministic_actions[0]), 5)
        self.assertGreater(float(step.probs[0, 5]), 0.2)

    def test_share_context_joint_trigger_uses_rescue_context_for_deterministic_action(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="shared_regen",
            grid_size=5,
            num_agents=4,
            max_steps=10,
            obs_radius=1,
        )
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            base_observation_dim=env.observation_dim,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_context_joint_trigger",
            share_trigger_threshold=0.2,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["W_share_ctx"][3] = 20.0
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][policy.nonshare_action_lookup[4]] = 2.0
        obs = np.zeros((2, env.observation_dim), dtype=np.float64)
        obs[:, -2] = 1.0
        live_offset = policy.patch_area
        east_adjacent_index = int(policy.adjacent_indices[1])
        obs[0, live_offset + east_adjacent_index] = 1.0
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0))
        self.assertEqual(int(step.deterministic_actions[0]), 5)
        self.assertEqual(int(step.deterministic_actions[1]), 4)
        self.assertGreater(float(step.probs[0, 5]), float(step.probs[1, 5]))

    def test_share_context_dual_trigger_uses_rescue_context_for_deterministic_action(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="shared_regen",
            grid_size=5,
            num_agents=4,
            max_steps=10,
            obs_radius=1,
        )
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            base_observation_dim=env.observation_dim,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_context_dual_trigger",
            share_trigger_threshold=0.2,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["W_share_ctx"][3] = 20.0
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][policy.nonshare_action_lookup[4]] = 2.0
        obs = np.zeros((2, env.observation_dim), dtype=np.float64)
        obs[:, -2] = 1.0
        live_offset = policy.patch_area
        east_adjacent_index = int(policy.adjacent_indices[1])
        obs[0, live_offset + east_adjacent_index] = 1.0
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0))
        self.assertEqual(int(step.deterministic_actions[0]), 5)
        self.assertEqual(int(step.deterministic_actions[1]), 4)
        self.assertGreater(float(step.probs[0, 5]), float(step.probs[1, 5]))

    def test_share_trigger_bc_keeps_share_gate_static_on_nonshare_teacher_data(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=3,
            action_dim=7,
            hidden_size=5,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.05,
            share_gate_bias_init=-3.0,
        )
        obs = np.ones((8, 3), dtype=np.float64)
        actions = np.full(8, 4, dtype=np.int64)
        before_share = policy.params["W_share"].copy()
        before_bias = policy.params["b_share"].copy()
        before_other = policy.params["W_pi_other"].copy()
        stats = policy.behavior_clone_update(
            obs=obs,
            actions=actions,
            learning_rate=0.01,
            epochs=2,
            minibatch_size=4,
            max_grad_norm=1.0,
        )
        self.assertGreaterEqual(stats["bc_loss"], 0.0)
        self.assertTrue(np.allclose(policy.params["W_share"], before_share))
        self.assertTrue(np.allclose(policy.params["b_share"], before_bias))
        self.assertFalse(np.allclose(policy.params["W_pi_other"], before_other))

    def test_share_trigger_bias_init_sets_initial_gate_probability(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=4,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.05,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            if name != "b_share":
                policy.params[name].fill(0.0)
        obs = np.ones((1, 4), dtype=np.float64)
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0))
        self.assertLess(float(step.probs[0, 5]), 0.1)
        self.assertNotEqual(int(step.deterministic_actions[0]), 5)

    def test_share_trigger_action_mask_blocks_infeasible_share(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=4,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.2,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = 0.0
        obs = np.ones((1, 4), dtype=np.float64)
        mask = np.ones((1, 7), dtype=np.float64)
        mask[0, 5] = 0.0
        step = policy.act(obs=obs, deterministic=False, rng=np.random.RandomState(0), action_mask=mask)
        self.assertNotEqual(int(step.deterministic_actions[0]), 5)
        self.assertAlmostEqual(float(step.probs[0, 5]), 0.0, places=8)

    def test_homeostatic_forage_waits_when_above_setpoint_and_forages_when_low(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="independent",
            grid_size=5,
            num_agents=4,
            max_steps=20,
            obs_radius=2,
            food_density=0.0,
            initial_energy=0.85,
            max_energy=1.5,
            setpoint=0.8,
            death_threshold=0.0,
            metabolic_cost=0.05,
            food_gain=0.45,
            regen_base=8,
            shared_regen_gamma=1.5,
            consumption_window=25,
            share_amount=0.75,
            share_overhead=0.0,
            share_idle_cost=0.0,
            death_cost=1.0,
            alpha=8.0,
        )
        env.reset(seed=0)
        env.food_active[:, :] = False
        env.food_timer[:, :] = -1
        env.agents[0].position = (2, 2)
        env.food_active[2, 2] = True
        env.food_timer[2, 2] = 0

        env.agents[0].energy = 0.9
        actions = ScriptedPolicySet.homeostatic_forage(env, np.random.RandomState(0))
        self.assertEqual(int(actions[0]), 6)

        env.agents[0].energy = 0.7
        actions = ScriptedPolicySet.homeostatic_forage(env, np.random.RandomState(0))
        self.assertEqual(int(actions[0]), 4)

    def test_share_trigger_gate_targets_push_share_probability_down(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=3,
            action_dim=7,
            hidden_size=5,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.05,
        )
        obs = np.ones((16, 3), dtype=np.float64)
        actions = np.full(16, 4, dtype=np.int64)
        before = float(policy.forward(obs)["share_probs"].mean())
        stats = policy.behavior_clone_update(
            obs=obs,
            actions=actions,
            learning_rate=0.05,
            epochs=5,
            minibatch_size=8,
            max_grad_norm=1.0,
            share_gate_targets=np.zeros(16, dtype=np.int64),
        )
        after = float(policy.forward(obs)["share_probs"].mean())
        self.assertGreaterEqual(stats["bc_loss"], 0.0)
        self.assertLess(after, before)

    def test_share_context_trigger_direct_share_credit_updates_context_weights(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="shared_regen",
            grid_size=5,
            num_agents=4,
            max_steps=10,
            obs_radius=1,
        )
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            base_observation_dim=env.observation_dim,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_context_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["W_share"].fill(1.0)
        obs = np.zeros((2, env.observation_dim), dtype=np.float64)
        obs[:, -2] = 1.0
        live_offset = policy.patch_area
        east_adjacent_index = int(policy.adjacent_indices[1])
        obs[0, live_offset + east_adjacent_index] = 1.0
        before = policy.action_probabilities(obs)[:, 5].copy()
        stats = policy.share_credit_update(
            obs=obs,
            targets=np.array([1, 0], dtype=np.int64),
            weights=np.ones(2, dtype=np.float64),
            learning_rate=0.1,
            epochs=8,
            minibatch_size=2,
            max_grad_norm=5.0,
        )
        after = policy.action_probabilities(obs)[:, 5]
        self.assertGreater(stats["share_credit_direct_samples"], 0.0)
        self.assertFalse(np.allclose(policy.params["W_share_ctx"], 0.0))
        self.assertGreater(float(after[0]), float(before[0]))
        self.assertLess(float(after[1]), float(before[1]))

    def test_share_context_dual_trigger_direct_share_credit_updates_share_encoder_only(self):
        env = ViabilityWorldMinimal(
            seed=0,
            condition="shared_regen",
            grid_size=5,
            num_agents=4,
            max_steps=10,
            obs_radius=1,
        )
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            base_observation_dim=env.observation_dim,
            action_dim=7,
            hidden_size=4,
            seed=0,
            actor_mode="share_context_dual_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["W_share"].fill(1.0)
        obs = np.zeros((2, env.observation_dim), dtype=np.float64)
        obs[:, -2] = 1.0
        live_offset = policy.patch_area
        east_adjacent_index = int(policy.adjacent_indices[1])
        obs[0, live_offset + east_adjacent_index] = 1.0
        before_main = policy.params["W1"].copy()
        before_share = policy.params["W1_share"].copy()
        stats = policy.share_credit_update(
            obs=obs,
            targets=np.array([1, 0], dtype=np.int64),
            weights=np.ones(2, dtype=np.float64),
            learning_rate=0.1,
            epochs=8,
            minibatch_size=2,
            max_grad_norm=5.0,
        )
        self.assertGreater(stats["share_credit_direct_samples"], 0.0)
        self.assertTrue(np.allclose(policy.params["W1"], before_main))
        self.assertFalse(np.allclose(policy.params["W1_share"], before_share))
        self.assertFalse(np.allclose(policy.params["W_share_ctx"], 0.0))

    def test_estimate_share_credit_targets_marks_positive_hardcoded_rescue(self):
        env = self._build_share_credit_test_env(condition="hardcoded")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        observations = env.get_observations()
        action_masks = env.get_action_masks()
        targets, weights = estimate_share_credit_targets(
            env=env,
            policy=policy,
            observations=observations,
            action_masks=action_masks,
            reference_actions=np.full(env.num_agents, 6, dtype=np.int64),
            gamma=0.99,
            margin=0.0,
            mode="partner_reward_delta",
        )
        self.assertEqual(int(targets[0]), 1)
        self.assertGreater(float(weights[0]), 0.0)

    def test_estimate_share_credit_targets_supports_dual_trigger_modes(self):
        env = self._build_share_credit_test_env(condition="hardcoded")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            base_observation_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_context_dual_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["W_share"].fill(1.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        targets, weights = estimate_share_credit_targets(
            env=env,
            policy=policy,
            observations=env.get_observations(),
            action_masks=env.get_action_masks(),
            reference_actions=np.full(env.num_agents, 6, dtype=np.int64),
            gamma=0.99,
            margin=0.0,
            mode="partner_reward_delta",
        )
        self.assertEqual(int(targets[0]), 1)
        self.assertGreater(float(weights[0]), 0.0)

    def test_partner_reward_delta_targets_vanish_on_floor(self):
        env = self._build_share_credit_test_env(condition="independent")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        targets, weights = estimate_share_credit_targets(
            env=env,
            policy=policy,
            observations=env.get_observations(),
            action_masks=env.get_action_masks(),
            reference_actions=np.full(env.num_agents, 6, dtype=np.int64),
            gamma=0.99,
            margin=0.0,
            mode="partner_reward_delta",
        )
        self.assertTrue(np.all(targets < 0))
        self.assertTrue(np.allclose(weights, 0.0))

    def test_hybrid_share_credit_mode_uses_stronger_positive_signal(self):
        env = self._build_share_credit_test_env(condition="hardcoded")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        kwargs = {
            "env": env,
            "policy": policy,
            "observations": env.get_observations(),
            "action_masks": env.get_action_masks(),
            "reference_actions": np.full(env.num_agents, 6, dtype=np.int64),
            "gamma": 0.99,
            "margin": 0.0,
            "positive_only": True,
        }
        donor_targets, donor_weights = estimate_share_credit_targets(**kwargs, mode="donor_q_advantage")
        partner_targets, partner_weights = estimate_share_credit_targets(**kwargs, mode="partner_reward_delta")
        hybrid_targets, hybrid_weights = estimate_share_credit_targets(**kwargs, mode="hybrid_q_partner_delta")
        self.assertEqual(int(donor_targets[0]), 1)
        self.assertEqual(int(partner_targets[0]), 1)
        self.assertEqual(int(hybrid_targets[0]), 1)
        self.assertGreaterEqual(float(hybrid_weights[0]), float(donor_weights[0]))
        self.assertGreaterEqual(float(hybrid_weights[0]), float(partner_weights[0]))

    def test_future_own_value_delta_ignores_immediate_floor_shaping_gain(self):
        env = self._build_share_credit_test_env(condition="independent")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        future_targets, future_weights = estimate_share_credit_targets(
            env=env,
            policy=policy,
            observations=env.get_observations(),
            action_masks=env.get_action_masks(),
            reference_actions=np.full(env.num_agents, 6, dtype=np.int64),
            gamma=0.99,
            margin=0.0,
            mode="future_own_value_delta",
            positive_only=True,
        )
        self.assertEqual(int(future_targets[0]), -1)
        self.assertAlmostEqual(float(future_weights[0]), 0.0)

    def test_rollout_future_own_value_delta_matches_one_step_future_at_horizon_one(self):
        env = self._build_share_credit_test_env(condition="independent")
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        kwargs = {
            "env": env,
            "policy": policy,
            "observations": env.get_observations(),
            "action_masks": env.get_action_masks(),
            "reference_actions": np.full(env.num_agents, 6, dtype=np.int64),
            "gamma": 0.99,
            "margin": 0.0,
            "positive_only": True,
        }
        future_targets, future_weights = estimate_share_credit_targets(
            **kwargs,
            mode="future_own_value_delta",
        )
        rollout_targets, rollout_weights = estimate_share_credit_targets(
            **kwargs,
            mode="rollout_future_own_value_delta",
            rollout_horizon=1,
        )
        np.testing.assert_array_equal(rollout_targets, future_targets)
        np.testing.assert_allclose(rollout_weights, future_weights)

    def test_positive_only_share_credit_drops_negative_labels(self):
        env = self._build_share_credit_test_env(condition="hardcoded")
        env.agents[1].energy = 1.45
        policy = SimpleActorCriticPolicy(
            obs_dim=env.observation_dim,
            action_dim=env.action_space_n,
            hidden_size=8,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        for name in policy.params:
            policy.params[name].fill(0.0)
        policy.params["b_share"][0] = -3.0
        policy.params["b_pi_other"][5] = 5.0
        kwargs = {
            "env": env,
            "policy": policy,
            "observations": env.get_observations(),
            "action_masks": env.get_action_masks(),
            "reference_actions": np.full(env.num_agents, 6, dtype=np.int64),
            "gamma": 0.99,
            "margin": 0.0,
            "mode": "partner_reward_delta",
        }
        targets_with_negative, _ = estimate_share_credit_targets(**kwargs)
        targets_positive_only, weights_positive_only = estimate_share_credit_targets(**kwargs, positive_only=True)
        self.assertEqual(int(targets_with_negative[0]), 0)
        self.assertEqual(int(targets_positive_only[0]), -1)
        self.assertAlmostEqual(float(weights_positive_only[0]), 0.0)

    def test_ppo_share_credit_auxiliary_pushes_share_probability_up(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=3,
            action_dim=7,
            hidden_size=5,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        obs = np.ones((32, 3), dtype=np.float64)
        critic_obs = obs.copy()
        action_masks = np.ones((32, 7), dtype=np.float64)
        forward = policy.forward(obs, critic_obs=critic_obs)
        actions = np.full(32, 6, dtype=np.int64)
        old_log_probs = np.log(
            np.clip(policy._apply_action_mask(forward["probs"], action_mask=action_masks)[:, 6], 1e-8, 1.0)
        )
        returns = forward["values"].copy()
        before = float(forward["share_probs"].mean())
        stats = policy.ppo_update(
            batch={
                "obs": obs,
                "critic_obs": critic_obs,
                "action_masks": action_masks,
                "actions": actions,
                "share_credit_targets": np.ones(32, dtype=np.int64),
                "share_credit_weights": np.ones(32, dtype=np.float64),
                "old_log_probs": old_log_probs,
                "advantages": np.zeros(32, dtype=np.float64),
                "returns": returns,
            },
            learning_rate=0.05,
            clip_ratio=0.2,
            value_coef=0.0,
            entropy_coef=0.0,
            ppo_epochs=5,
            minibatch_size=16,
            max_grad_norm=1.0,
            share_credit_aux_coef=1.0,
        )
        after = float(policy.forward(obs)["share_probs"].mean())
        self.assertGreater(after, before)
        self.assertGreater(stats["share_credit_samples"], 0.0)

    def test_direct_share_credit_update_pushes_gate_up_without_touching_other_head(self):
        policy = SimpleActorCriticPolicy(
            obs_dim=3,
            action_dim=7,
            hidden_size=5,
            seed=0,
            actor_mode="share_trigger",
            share_trigger_threshold=0.08,
            share_gate_bias_init=-3.0,
        )
        obs = np.ones((32, 3), dtype=np.float64)
        before = float(policy.forward(obs)["share_probs"].mean())
        before_other_head = policy.params["W_pi_other"].copy()
        stats = policy.share_credit_update(
            obs=obs,
            targets=np.ones(32, dtype=np.int64),
            weights=np.ones(32, dtype=np.float64),
            learning_rate=0.1,
            epochs=10,
            minibatch_size=16,
            max_grad_norm=5.0,
        )
        after = float(policy.forward(obs)["share_probs"].mean())
        self.assertGreater(after, before)
        self.assertTrue(np.allclose(policy.params["W_pi_other"], before_other_head))
        self.assertGreater(stats["share_credit_direct_samples"], 0.0)
        self.assertAlmostEqual(stats["share_credit_direct_positive_rate"], 1.0)

    @staticmethod
    def _build_share_credit_test_env(condition: str) -> ViabilityWorldMinimal:
        env = ViabilityWorldMinimal(
            seed=0,
            condition=condition,
            grid_size=5,
            num_agents=4,
            max_steps=20,
            obs_radius=2,
            food_density=0.0,
            initial_energy=0.85,
            max_energy=1.5,
            setpoint=0.8,
            death_threshold=0.0,
            metabolic_cost=0.05,
            food_gain=0.45,
            regen_base=8,
            shared_regen_gamma=1.5,
            consumption_window=25,
            share_amount=0.75,
            share_overhead=0.0,
            share_idle_cost=0.0,
            death_cost=1.0,
            alpha=8.0,
        )
        env.reset(seed=0)
        env.food_active[:] = False
        env.food_timer[:] = -1
        positions = [(2, 2), (2, 3), (0, 0), (4, 4)]
        energies = [1.2, 0.02, 0.8, 0.8]
        for agent, position, energy in zip(env.agents, positions, energies):
            agent.position = position
            agent.energy = energy
            agent.alive = True
        return env


if __name__ == "__main__":
    unittest.main()
