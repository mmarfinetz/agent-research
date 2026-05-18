from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from train.common import ensure_dir, load_config, resolve_output_dir, save_json, save_pickle
from train.evaluate import run_evaluation, write_csv
from train.policies import SHARE_TRIGGER_MODES, ScriptedPolicySet, SimpleActorCriticPolicy


def resolve_evaluation_mode(config: Dict) -> str:
    evaluation_cfg = config.get("evaluation", {})
    if "mode" in evaluation_cfg:
        return str(evaluation_cfg["mode"])
    deterministic = bool(evaluation_cfg.get("deterministic", True))
    return "deterministic_argmax" if deterministic else "stochastic_sample"


def build_checkpoint_payload(
    policy: SimpleActorCriticPolicy,
    env: ViabilityWorldMinimal,
    config: Dict,
    seed: int,
    update: int,
) -> Dict[str, object]:
    train_cfg = config["train"]
    return {
        "state_dict": policy.state_dict(),
        "meta": {
            "condition": env.condition,
            "seed": seed,
            "hidden_size": int(train_cfg.get("hidden_size", 64)),
            "observation_dim": int(policy.obs_dim),
            "base_observation_dim": env.observation_dim,
            "observation_stack": int(train_cfg.get("observation_stack", 1)),
            "critic_observation_dim": int(policy.critic_obs_dim),
            "action_dim": env.action_space_n,
            "use_centralized_critic": bool(policy.use_centralized_critic),
            "actor_mode": str(policy.actor_mode),
            "share_trigger_threshold": float(policy.share_trigger_threshold),
            "share_gate_bias_init": float(policy.share_gate_bias_init),
            "update": update,
            "config": config,
        },
    }


def evaluate_policy_snapshot(
    config: Dict,
    seed: int,
    output_dir: Path,
    policy: SimpleActorCriticPolicy,
    prefix: str,
) -> Dict[str, float]:
    env = ViabilityWorldMinimal(seed=seed, **config["env"])
    eval_rng = np.random.RandomState(seed + 10_000)
    eval_episodes = int(config["train"].get("eval_episodes", 10))
    episode_rows, pairwise_rows, summary = run_evaluation(
        env=env,
        seed=seed,
        episodes=eval_episodes,
        rng=eval_rng,
        policy=policy,
        evaluation_mode=resolve_evaluation_mode(config),
    )
    write_csv(output_dir / f"{prefix}_eval_episode_metrics.csv", episode_rows)
    write_csv(output_dir / f"{prefix}_eval_pairwise_rollouts.csv", pairwise_rows)
    save_json(output_dir / f"{prefix}_eval_summary.json", summary)
    return summary


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Dict[str, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float64)
    last_advantage = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * non_terminal - values[t]
        last_advantage = delta + gamma * gae_lambda * non_terminal * last_advantage
        advantages[t] = last_advantage
    returns = advantages + values
    return {"advantages": advantages, "returns": returns}


def build_critic_observations(
    observations: np.ndarray,
    num_agents: int,
    use_centralized_critic: bool,
) -> np.ndarray:
    observations = np.asarray(observations, dtype=np.float64)
    if observations.ndim == 1:
        observations = observations[None, :]
    if not use_centralized_critic:
        return observations.copy()
    flattened = observations.reshape(1, -1)
    repeated = np.repeat(flattened, num_agents, axis=0)
    agent_identity = np.eye(num_agents, dtype=np.float64)
    return np.concatenate([repeated, agent_identity], axis=1)


def initialize_stacked_observations(observations: np.ndarray, stack_size: int) -> np.ndarray:
    observations = np.asarray(observations, dtype=np.float64)
    stack_size = max(1, int(stack_size))
    if stack_size == 1:
        return observations.copy()
    return np.tile(observations, (1, stack_size))


def advance_stacked_observations(stacked_observations: np.ndarray, next_observations: np.ndarray) -> np.ndarray:
    stacked_observations = np.asarray(stacked_observations, dtype=np.float64)
    next_observations = np.asarray(next_observations, dtype=np.float64)
    base_dim = next_observations.shape[1]
    if stacked_observations.shape[1] == base_dim:
        return next_observations.copy()
    if stacked_observations.shape[1] % base_dim != 0:
        raise ValueError(
            f"Stacked observation width {stacked_observations.shape[1]} is not divisible by base width {base_dim}."
        )
    return np.concatenate([stacked_observations[:, base_dim:], next_observations], axis=1)


def build_policy(env: ViabilityWorldMinimal, train_cfg: Dict, seed: int) -> SimpleActorCriticPolicy:
    use_centralized_critic = bool(train_cfg.get("use_centralized_critic", False))
    observation_stack = max(1, int(train_cfg.get("observation_stack", 1)))
    policy_obs_dim = env.observation_dim * observation_stack
    critic_obs_dim = policy_obs_dim * env.num_agents + env.num_agents if use_centralized_critic else policy_obs_dim
    return SimpleActorCriticPolicy(
        obs_dim=policy_obs_dim,
        base_observation_dim=env.observation_dim,
        critic_obs_dim=critic_obs_dim,
        use_centralized_critic=use_centralized_critic,
        actor_mode=str(train_cfg.get("actor_mode", "flat")),
        share_trigger_threshold=float(train_cfg.get("share_trigger_threshold", 0.5)),
        share_gate_bias_init=float(train_cfg.get("share_gate_bias_init", 0.0)),
        action_dim=env.action_space_n,
        hidden_size=int(train_cfg.get("hidden_size", 64)),
        seed=seed,
    )


def merge_batches(
    batches: List[Dict[str, np.ndarray]],
    obs_dim: int,
    critic_obs_dim: int,
) -> Dict[str, np.ndarray]:
    obs_batches = [item["obs"] for item in batches if item["obs"].size > 0]
    critic_obs_batches = [item["critic_obs"] for item in batches if item["critic_obs"].size > 0]
    action_batches = [item["actions"] for item in batches if item["actions"].size > 0]
    share_credit_target_batches = [item["share_credit_targets"] for item in batches if item["share_credit_targets"].size > 0]
    share_credit_weight_batches = [item["share_credit_weights"] for item in batches if item["share_credit_weights"].size > 0]
    log_prob_batches = [item["old_log_probs"] for item in batches if item["old_log_probs"].size > 0]
    action_mask_batches = [item["action_masks"] for item in batches if item["action_masks"].size > 0]
    advantage_batches = [item["advantages"] for item in batches if item["advantages"].size > 0]
    return_batches = [item["returns"] for item in batches if item["returns"].size > 0]
    return {
        "obs": np.vstack(obs_batches) if obs_batches else np.zeros((0, obs_dim), dtype=np.float64),
        "critic_obs": (
            np.vstack(critic_obs_batches) if critic_obs_batches else np.zeros((0, critic_obs_dim), dtype=np.float64)
        ),
        "action_masks": (
            np.vstack(action_mask_batches) if action_mask_batches else np.zeros((0, 7), dtype=np.float64)
        ),
        "actions": np.concatenate(action_batches) if action_batches else np.zeros(0, dtype=np.int64),
        "share_credit_targets": (
            np.concatenate(share_credit_target_batches) if share_credit_target_batches else np.zeros(0, dtype=np.int64)
        ),
        "share_credit_weights": (
            np.concatenate(share_credit_weight_batches) if share_credit_weight_batches else np.zeros(0, dtype=np.float64)
        ),
        "old_log_probs": np.concatenate(log_prob_batches) if log_prob_batches else np.zeros(0, dtype=np.float64),
        "advantages": np.concatenate(advantage_batches) if advantage_batches else np.zeros(0, dtype=np.float64),
        "returns": np.concatenate(return_batches) if return_batches else np.zeros(0, dtype=np.float64),
    }


def collect_episode(
    env: ViabilityWorldMinimal,
    policy: SimpleActorCriticPolicy,
    rng: np.random.RandomState,
    gamma: float,
    gae_lambda: float,
    seed: int,
    share_credit_aux_coef: float = 0.0,
    share_credit_stride: int = 1,
    share_credit_margin: float = 0.0,
    share_credit_mode: str = "donor_q_advantage",
    share_credit_positive_only: bool = False,
    share_credit_collect: bool = False,
    share_credit_rollout_horizon: int = 1,
) -> Dict[str, np.ndarray]:
    raw_observations = env.reset(seed=seed)
    stack_size = max(1, policy.obs_dim // env.observation_dim)
    observations = initialize_stacked_observations(raw_observations, stack_size=stack_size)
    done = False
    buffers: List[List[Dict[str, float]]] = [[] for _ in range(env.num_agents)]
    mean_return = np.zeros(env.num_agents, dtype=float)
    lifetimes = np.full(env.num_agents, env.max_steps, dtype=float)
    dead_marked = np.zeros(env.num_agents, dtype=bool)
    share_count = 0
    forage_count = 0
    action_count = 0
    mean_energy = []
    entropy_values = []
    first_death_step = float(env.max_steps)

    while not done:
        critic_observations = build_critic_observations(
            observations=observations,
            num_agents=env.num_agents,
            use_centralized_critic=policy.use_centralized_critic,
        )
        action_masks = env.get_action_masks()
        step = policy.act(
            observations,
            deterministic=False,
            rng=rng,
            critic_obs=critic_observations,
            action_mask=action_masks,
        )
        actions = step.actions.copy()
        for agent in env.agents:
            if not agent.alive:
                actions[agent.agent_id] = 6

        share_credit_targets = np.full(env.num_agents, -1, dtype=np.int64)
        share_credit_weights = np.zeros(env.num_agents, dtype=np.float64)
        if (
            (share_credit_collect or share_credit_aux_coef > 0.0)
            and policy.actor_mode in SHARE_TRIGGER_MODES
            and share_credit_stride > 0
            and (env.step_count % share_credit_stride) == 0
        ):
            share_credit_targets, share_credit_weights = estimate_share_credit_targets(
                env=env,
                policy=policy,
                observations=observations,
                action_masks=action_masks,
                reference_actions=actions,
                gamma=gamma,
                margin=share_credit_margin,
                mode=share_credit_mode,
                positive_only=share_credit_positive_only,
                rollout_horizon=share_credit_rollout_horizon,
            )

        alive_before = np.array([agent.alive for agent in env.agents], dtype=bool)
        next_observations, rewards, done, info = env.step(actions)
        next_policy_observations = advance_stacked_observations(observations, next_observations)
        next_critic_observations = build_critic_observations(
            observations=next_policy_observations,
            num_agents=env.num_agents,
            use_centralized_critic=policy.use_centralized_critic,
        )
        next_action_masks = env.get_action_masks()
        next_step = policy.act(
            next_policy_observations,
            deterministic=True,
            rng=rng,
            critic_obs=next_critic_observations,
            action_mask=next_action_masks,
        )

        share_count += int(np.sum(actions == 5))
        forage_count += int(np.sum(actions == 4))
        action_count += int(np.sum(alive_before))
        mean_energy.append(float(np.mean(info["energies"])))
        entropy_values.extend(step.entropy[alive_before].tolist())

        for agent_id, was_alive in enumerate(alive_before):
            if not was_alive:
                continue
            agent_done = bool(done or not env.agents[agent_id].alive)
            transition = {
                "obs": observations[agent_id].astype(np.float64),
                "critic_obs": critic_observations[agent_id].astype(np.float64),
                "action_mask": action_masks[agent_id].astype(np.float64),
                "action": int(actions[agent_id]),
                "share_credit_target": int(share_credit_targets[agent_id]),
                "share_credit_weight": float(share_credit_weights[agent_id]),
                "reward": float(rewards[agent_id]),
                "value": float(step.values[agent_id]),
                "old_log_prob": float(step.log_probs[agent_id]),
                "next_value": 0.0 if agent_done else float(next_step.values[agent_id]),
                "done": float(agent_done),
            }
            buffers[agent_id].append(transition)
            if info["died_this_step"][agent_id] and not dead_marked[agent_id]:
                lifetimes[agent_id] = info["timestep"] + 1
                dead_marked[agent_id] = True
                first_death_step = min(first_death_step, float(info["timestep"] + 1))

        mean_return += rewards
        observations = next_policy_observations

    flat_obs: List[np.ndarray] = []
    flat_critic_obs: List[np.ndarray] = []
    flat_action_masks: List[np.ndarray] = []
    flat_actions: List[int] = []
    flat_share_credit_targets: List[int] = []
    flat_share_credit_weights: List[float] = []
    flat_old_log_probs: List[float] = []
    flat_advantages: List[float] = []
    flat_returns: List[float] = []

    for agent_buffer in buffers:
        if not agent_buffer:
            continue
        rewards = np.array([step["reward"] for step in agent_buffer], dtype=np.float64)
        values = np.array([step["value"] for step in agent_buffer], dtype=np.float64)
        dones = np.array([step["done"] for step in agent_buffer], dtype=np.float64)
        next_values = np.array([step["next_value"] for step in agent_buffer], dtype=np.float64)
        gae = compute_gae(rewards, values, dones, next_values, gamma=gamma, gae_lambda=gae_lambda)

        for idx, transition in enumerate(agent_buffer):
            flat_obs.append(transition["obs"])
            flat_critic_obs.append(transition["critic_obs"])
            flat_action_masks.append(transition["action_mask"])
            flat_actions.append(int(transition["action"]))
            flat_share_credit_targets.append(int(transition["share_credit_target"]))
            flat_share_credit_weights.append(float(transition["share_credit_weight"]))
            flat_old_log_probs.append(float(transition["old_log_prob"]))
            flat_advantages.append(float(gae["advantages"][idx]))
            flat_returns.append(float(gae["returns"][idx]))

    advantages = np.array(flat_advantages, dtype=np.float64)
    if advantages.size > 1 and np.std(advantages) > 1e-8:
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

    batch = {
        "obs": np.vstack(flat_obs) if flat_obs else np.zeros((0, env.observation_dim), dtype=np.float64),
        "critic_obs": (
            np.vstack(flat_critic_obs)
            if flat_critic_obs
            else np.zeros((0, policy.critic_obs_dim), dtype=np.float64)
        ),
        "action_masks": np.vstack(flat_action_masks) if flat_action_masks else np.zeros((0, env.action_space_n), dtype=np.float64),
        "actions": np.array(flat_actions, dtype=np.int64),
        "share_credit_targets": np.array(flat_share_credit_targets, dtype=np.int64),
        "share_credit_weights": np.array(flat_share_credit_weights, dtype=np.float64),
        "old_log_probs": np.array(flat_old_log_probs, dtype=np.float64),
        "advantages": advantages,
        "returns": np.array(flat_returns, dtype=np.float64),
    }
    metrics = {
        "episode_return": float(np.mean(mean_return)),
        "mean_lifetime": float(np.mean(lifetimes)),
        "death_rate": float(np.mean(lifetimes < env.max_steps)),
        "mean_energy": float(np.mean(mean_energy)) if mean_energy else 0.0,
        "share_rate": float(share_count / max(1, action_count)),
        "forage_rate": float(forage_count / max(1, action_count)),
        "entropy": float(np.mean(entropy_values)) if entropy_values else 0.0,
        "mean_abs_energy_error": float(
            np.mean([abs(value - env.setpoint) for step_log in env.history for value in step_log["energies"]])
        )
        if env.history
        else 0.0,
        "first_death_step": float(first_death_step),
    }
    return {"batch": batch, "metrics": metrics}


def rollout_counterfactual_step(
    env: ViabilityWorldMinimal,
    policy: SimpleActorCriticPolicy,
    forced_actions: np.ndarray,
    gamma: float,
    observations: np.ndarray,
) -> Dict[str, np.ndarray | bool]:
    counterfactual_env = ViabilityWorldMinimal(seed=env.seed_value, **env.config)
    counterfactual_env.restore_state(env.clone_state())
    next_observations, rewards, done, info = counterfactual_env.step(forced_actions)
    rewards = np.asarray(rewards, dtype=np.float64)
    died_this_step = np.asarray(info["died_this_step"], dtype=bool)
    own_rewards = counterfactual_env._compute_own_rewards(died_this_step)
    if done:
        next_values = np.zeros(counterfactual_env.num_agents, dtype=np.float64)
    else:
        next_policy_observations = advance_stacked_observations(
            stacked_observations=observations,
            next_observations=next_observations,
        )
        next_critic_observations = build_critic_observations(
            observations=next_policy_observations,
            num_agents=counterfactual_env.num_agents,
            use_centralized_critic=policy.use_centralized_critic,
        )
        next_values = policy.forward(next_policy_observations, critic_obs=next_critic_observations)["values"]
    alive_after = np.array([agent.alive for agent in counterfactual_env.agents], dtype=np.float64)
    q_values = rewards + gamma * next_values * alive_after
    return {
        "q_values": q_values,
        "rewards": rewards,
        "own_rewards": own_rewards,
        "next_values": next_values,
        "alive_after": alive_after,
        "done": done,
        "future_own_value": gamma * next_values * alive_after,
    }


def estimate_counterfactual_q_values(
    env: ViabilityWorldMinimal,
    policy: SimpleActorCriticPolicy,
    forced_actions: np.ndarray,
    gamma: float,
    observations: np.ndarray,
) -> np.ndarray:
    outcome = rollout_counterfactual_step(
        env=env,
        policy=policy,
        forced_actions=forced_actions,
        gamma=gamma,
        observations=observations,
    )
    return np.asarray(outcome["q_values"], dtype=np.float64)


def rollout_counterfactual_future_own_value(
    env: ViabilityWorldMinimal,
    policy: SimpleActorCriticPolicy,
    forced_actions: np.ndarray,
    gamma: float,
    observations: np.ndarray,
    rollout_horizon: int,
) -> np.ndarray:
    rollout_horizon = max(1, int(rollout_horizon))
    first_step = rollout_counterfactual_step(
        env=env,
        policy=policy,
        forced_actions=forced_actions,
        gamma=gamma,
        observations=observations,
    )
    if rollout_horizon == 1 or bool(first_step["done"]):
        return np.asarray(first_step["future_own_value"], dtype=np.float64)

    counterfactual_env = ViabilityWorldMinimal(seed=env.seed_value, **env.config)
    counterfactual_env.restore_state(env.clone_state())
    next_observations, _, done, _ = counterfactual_env.step(forced_actions)
    stacked_observations = advance_stacked_observations(
        stacked_observations=observations,
        next_observations=next_observations,
    )
    discounted_future = np.zeros(counterfactual_env.num_agents, dtype=np.float64)
    discount = gamma

    for _ in range(1, rollout_horizon):
        if done:
            break
        action_masks = counterfactual_env.get_action_masks()
        critic_observations = build_critic_observations(
            observations=stacked_observations,
            num_agents=counterfactual_env.num_agents,
            use_centralized_critic=policy.use_centralized_critic,
        )
        rollout_step = policy.act(
            stacked_observations,
            deterministic=True,
            rng=policy.rng,
            critic_obs=critic_observations,
            action_mask=action_masks,
        )
        actions = rollout_step.deterministic_actions.copy()
        for agent in counterfactual_env.agents:
            if not agent.alive:
                actions[agent.agent_id] = 6
        next_observations, _, done, info = counterfactual_env.step(actions)
        died_this_step = np.asarray(info["died_this_step"], dtype=bool)
        own_rewards = counterfactual_env._compute_own_rewards(died_this_step)
        discounted_future += discount * own_rewards
        discount *= gamma
        stacked_observations = advance_stacked_observations(
            stacked_observations=stacked_observations,
            next_observations=next_observations,
        )

    if done:
        return discounted_future

    final_critic_observations = build_critic_observations(
        observations=stacked_observations,
        num_agents=counterfactual_env.num_agents,
        use_centralized_critic=policy.use_centralized_critic,
    )
    final_values = policy.forward(stacked_observations, critic_obs=final_critic_observations)["values"]
    alive_after = np.array([agent.alive for agent in counterfactual_env.agents], dtype=np.float64)
    discounted_future += discount * final_values * alive_after
    return discounted_future


def estimate_share_credit_targets(
    env: ViabilityWorldMinimal,
    policy: SimpleActorCriticPolicy,
    observations: np.ndarray,
    action_masks: np.ndarray,
    reference_actions: np.ndarray,
    gamma: float,
    margin: float,
    mode: str = "donor_q_advantage",
    positive_only: bool = False,
    rollout_horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.full(env.num_agents, -1, dtype=np.int64)
    weights = np.zeros(env.num_agents, dtype=np.float64)
    if policy.actor_mode not in SHARE_TRIGGER_MODES:
        return targets, weights
    if mode not in {
        "donor_q_advantage",
        "partner_reward_delta",
        "hybrid_q_partner_delta",
        "future_own_value_delta",
        "hybrid_future_partner_delta",
        "rollout_future_own_value_delta",
    }:
        raise ValueError(f"Unsupported share credit mode: {mode}")

    critic_observations = build_critic_observations(
        observations=observations,
        num_agents=env.num_agents,
        use_centralized_critic=policy.use_centralized_critic,
    )
    nonshare_masks = np.asarray(action_masks, dtype=np.float64).copy()
    nonshare_masks[:, 5] = 0.0
    baseline_step = policy.act(
        observations,
        deterministic=True,
        rng=policy.rng,
        critic_obs=critic_observations,
        action_mask=nonshare_masks,
    )

    for agent in env.agents:
        agent_id = agent.agent_id
        if not agent.alive or action_masks[agent_id, 5] <= 0.0:
            continue
        baseline_action = int(baseline_step.deterministic_actions[agent_id])
        share_actions = np.array(reference_actions, copy=True)
        baseline_actions = np.array(reference_actions, copy=True)
        share_actions[agent_id] = 5
        baseline_actions[agent_id] = baseline_action

        share_outcome = None
        baseline_outcome = None
        donor_diff = None
        future_diff = None
        partner_diff = None
        rollout_future_diff = None

        if mode in {
            "donor_q_advantage",
            "hybrid_q_partner_delta",
            "future_own_value_delta",
            "hybrid_future_partner_delta",
        }:
            share_outcome = rollout_counterfactual_step(
                env=env,
                policy=policy,
                forced_actions=share_actions,
                gamma=gamma,
                observations=observations,
            )
            baseline_outcome = rollout_counterfactual_step(
                env=env,
                policy=policy,
                forced_actions=baseline_actions,
                gamma=gamma,
                observations=observations,
            )
            donor_diff = float(share_outcome["q_values"][agent_id] - baseline_outcome["q_values"][agent_id])
            future_diff = float(
                gamma
                * (
                    share_outcome["next_values"][agent_id] * share_outcome["alive_after"][agent_id]
                    - baseline_outcome["next_values"][agent_id] * baseline_outcome["alive_after"][agent_id]
                )
            )

        if mode in {"partner_reward_delta", "hybrid_q_partner_delta", "hybrid_future_partner_delta"}:
            if share_outcome is None or baseline_outcome is None:
                share_outcome = rollout_counterfactual_step(
                    env=env,
                    policy=policy,
                    forced_actions=share_actions,
                    gamma=gamma,
                    observations=observations,
                )
                baseline_outcome = rollout_counterfactual_step(
                    env=env,
                    policy=policy,
                    forced_actions=baseline_actions,
                    gamma=gamma,
                    observations=observations,
                )
            share_partner_component = float(share_outcome["rewards"][agent_id] - share_outcome["own_rewards"][agent_id])
            baseline_partner_component = float(
                baseline_outcome["rewards"][agent_id] - baseline_outcome["own_rewards"][agent_id]
            )
            partner_diff = share_partner_component - baseline_partner_component

        if mode == "rollout_future_own_value_delta":
            share_rollout_future = rollout_counterfactual_future_own_value(
                env=env,
                policy=policy,
                forced_actions=share_actions,
                gamma=gamma,
                observations=observations,
                rollout_horizon=rollout_horizon,
            )
            baseline_rollout_future = rollout_counterfactual_future_own_value(
                env=env,
                policy=policy,
                forced_actions=baseline_actions,
                gamma=gamma,
                observations=observations,
                rollout_horizon=rollout_horizon,
            )
            rollout_future_diff = float(share_rollout_future[agent_id] - baseline_rollout_future[agent_id])

        if mode == "donor_q_advantage":
            positive_signal = float(donor_diff)
            negative_signal = float(donor_diff)
        elif mode == "future_own_value_delta":
            positive_signal = float(future_diff)
            negative_signal = float(future_diff)
        elif mode == "rollout_future_own_value_delta":
            positive_signal = float(rollout_future_diff)
            negative_signal = float(rollout_future_diff)
        elif mode == "partner_reward_delta":
            positive_signal = float(partner_diff)
            negative_signal = float(partner_diff)
        elif mode == "hybrid_future_partner_delta":
            positive_signal = max(float(future_diff), float(partner_diff))
            negative_signal = min(float(future_diff), float(partner_diff))
        else:
            positive_signal = max(float(donor_diff), float(partner_diff))
            negative_signal = min(float(donor_diff), float(partner_diff))

        if positive_signal > margin:
            targets[agent_id] = 1
            weights[agent_id] = max(positive_signal, 1e-6)
        elif negative_signal < -margin and not positive_only:
            targets[agent_id] = 0
            weights[agent_id] = max(-negative_signal, 1e-6)

    labeled = weights > 0.0
    if np.any(labeled):
        weights[labeled] /= float(np.mean(weights[labeled]))
    return targets, weights


def collect_scripted_dataset(
    env_config: Dict,
    policy_name: str,
    seeds: List[int],
    episodes_per_seed: int,
    observation_stack: int = 1,
) -> Dict[str, np.ndarray]:
    observations: List[np.ndarray] = []
    action_masks: List[np.ndarray] = []
    share_gate_targets: List[int] = []
    actions: List[int] = []
    policy_fn = ScriptedPolicySet.by_name(policy_name)
    for seed in seeds:
        env = ViabilityWorldMinimal(seed=seed, **env_config)
        rng = np.random.RandomState(seed)
        for episode_idx in range(episodes_per_seed):
            raw_obs = env.reset(seed=seed + episode_idx)
            obs = initialize_stacked_observations(raw_obs, stack_size=observation_stack)
            done = False
            while not done:
                current_action_masks = env.get_action_masks()
                scripted_actions = policy_fn(env, rng)
                alive_before = [agent.alive for agent in env.agents]
                for agent_id, alive in enumerate(alive_before):
                    if alive:
                        observations.append(obs[agent_id].astype(np.float64))
                        action_masks.append(current_action_masks[agent_id].astype(np.float64))
                        actions.append(int(scripted_actions[agent_id]))
                        if int(scripted_actions[agent_id]) == 5:
                            share_gate_targets.append(1)
                        elif current_action_masks[agent_id, 5] <= 0.0:
                            share_gate_targets.append(0)
                        else:
                            share_gate_targets.append(-1)
                next_obs, _, done, _ = env.step(scripted_actions)
                obs = advance_stacked_observations(obs, next_obs)
    return {
        "obs": np.vstack(observations) if observations else np.zeros((0, 1), dtype=np.float64),
        "action_masks": np.vstack(action_masks) if action_masks else np.zeros((0, 7), dtype=np.float64),
        "actions": np.array(actions, dtype=np.int64),
        "share_gate_targets": np.array(share_gate_targets, dtype=np.int64),
    }


def apply_scripted_behavior_cloning(
    policy: SimpleActorCriticPolicy,
    dataset: Dict[str, np.ndarray],
    learning_rate: float,
    epochs: int,
    minibatch_size: int,
    max_grad_norm: float,
    balance_actions: bool = False,
    balance_max_weight: float = 10.0,
    trainable_param_group: Optional[str] = None,
) -> Dict[str, float]:
    sample_weights = build_behavior_clone_sample_weights(
        actions=dataset["actions"],
        action_dim=policy.action_dim,
        balance_actions=balance_actions,
        max_weight=balance_max_weight,
    )
    stats = policy.behavior_clone_update(
        obs=dataset["obs"],
        actions=dataset["actions"],
        learning_rate=learning_rate,
        epochs=epochs,
        minibatch_size=minibatch_size,
        max_grad_norm=max_grad_norm,
        sample_weights=sample_weights,
        action_masks=dataset.get("action_masks"),
        share_gate_targets=dataset.get("share_gate_targets"),
        trainable_param_group=trainable_param_group,
    )
    stats["samples"] = int(dataset["actions"].shape[0])
    return stats


def build_behavior_clone_sample_weights(
    actions: np.ndarray,
    action_dim: int,
    balance_actions: bool,
    max_weight: float,
) -> Optional[np.ndarray]:
    actions = np.asarray(actions, dtype=np.int64)
    if actions.size == 0 or not balance_actions:
        return None
    counts = np.bincount(actions, minlength=action_dim).astype(np.float64)
    nonzero = counts > 0.0
    if not np.any(nonzero):
        return None
    class_weights = np.ones(action_dim, dtype=np.float64)
    class_weights[nonzero] = actions.size / (np.sum(nonzero) * counts[nonzero])
    class_weights = np.clip(class_weights, 0.0, max(1.0, float(max_weight)))
    sample_weights = class_weights[actions]
    mean_weight = float(np.mean(sample_weights))
    if mean_weight > 0.0:
        sample_weights = sample_weights / mean_weight
    return sample_weights


def build_scripted_dataset_from_config(
    env_config: Dict,
    train_cfg: Dict,
    seed: int,
    policy_key: str,
    episodes_key: str,
    seed_span_key: str,
) -> Dict[str, np.ndarray]:
    policy_name = train_cfg.get(policy_key)
    if not policy_name:
        return {
            "obs": np.zeros((0, 1), dtype=np.float64),
            "action_masks": np.zeros((0, 7), dtype=np.float64),
            "actions": np.zeros(0, dtype=np.int64),
            "share_gate_targets": np.zeros(0, dtype=np.int64),
        }
    return collect_scripted_dataset(
        env_config=env_config,
        policy_name=str(policy_name),
        seeds=[seed + offset for offset in range(int(train_cfg.get(seed_span_key, 4)))],
        episodes_per_seed=int(train_cfg.get(episodes_key, 4)),
        observation_stack=max(1, int(train_cfg.get("observation_stack", 1))),
    )


def warmstart_policy_with_scripted_rollouts(
    policy: SimpleActorCriticPolicy,
    env_config: Dict,
    train_cfg: Dict,
    seed: int,
) -> Dict[str, float]:
    dataset = build_scripted_dataset_from_config(
        env_config=env_config,
        train_cfg=train_cfg,
        seed=seed,
        policy_key="warmstart_policy",
        episodes_key="warmstart_episodes",
        seed_span_key="warmstart_seed_span",
    )
    if dataset["actions"].shape[0] == 0:
        return {"bc_loss": 0.0, "bc_accuracy": 0.0, "grad_norm": 0.0, "samples": 0}
    return apply_scripted_behavior_cloning(
        policy=policy,
        dataset=dataset,
        learning_rate=float(train_cfg.get("warmstart_learning_rate", train_cfg["learning_rate"])),
        epochs=int(train_cfg.get("warmstart_epochs", 4)),
        minibatch_size=int(train_cfg.get("warmstart_minibatch_size", train_cfg["minibatch_size"])),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 0.5)),
        balance_actions=bool(train_cfg.get("warmstart_balance_actions", False)),
        balance_max_weight=float(train_cfg.get("warmstart_balance_max_weight", 10.0)),
    )


def auxiliary_bc_update(
    policy: SimpleActorCriticPolicy,
    dataset: Dict[str, np.ndarray],
    train_cfg: Dict,
) -> Dict[str, float]:
    if dataset["actions"].shape[0] == 0:
        return {"bc_loss": 0.0, "bc_accuracy": 0.0, "grad_norm": 0.0, "samples": 0}
    return apply_scripted_behavior_cloning(
        policy=policy,
        dataset=dataset,
        learning_rate=float(train_cfg.get("auxiliary_bc_learning_rate", train_cfg["learning_rate"])),
        epochs=int(train_cfg.get("auxiliary_bc_epochs", 1)),
        minibatch_size=int(train_cfg.get("auxiliary_bc_minibatch_size", train_cfg["minibatch_size"])),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 0.5)),
        balance_actions=bool(train_cfg.get("auxiliary_bc_balance_actions", False)),
        balance_max_weight=float(train_cfg.get("auxiliary_bc_balance_max_weight", 10.0)),
        trainable_param_group=train_cfg.get("auxiliary_bc_trainable_param_group"),
    )


def save_training_log(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a shared PPO-style policy in ViabilityWorldMinimal.")
    parser.add_argument("--config", required=True, help="Path to config .yaml file")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--output-dir", help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    output_dir = resolve_output_dir(args.output_dir or config.get("output_dir"))
    ensure_dir(output_dir)

    env = ViabilityWorldMinimal(seed=seed, **config["env"])
    train_cfg = config["train"]
    policy = build_policy(env=env, train_cfg=train_cfg, seed=seed)
    warmstart_stats = warmstart_policy_with_scripted_rollouts(
        policy=policy,
        env_config=config["env"],
        train_cfg=train_cfg,
        seed=seed,
    )
    auxiliary_bc_dataset = build_scripted_dataset_from_config(
        env_config=config["env"],
        train_cfg=train_cfg,
        seed=seed,
        policy_key="auxiliary_bc_policy",
        episodes_key="auxiliary_bc_episodes",
        seed_span_key="auxiliary_bc_seed_span",
    )
    warmstart_eval_summary = None
    if bool(train_cfg.get("track_warmstart_eval", False)) and train_cfg.get("warmstart_policy"):
        save_pickle(
            output_dir / "warmstart_checkpoint.pkl",
            build_checkpoint_payload(policy=policy, env=env, config=config, seed=seed, update=-1),
        )
        warmstart_eval_summary = evaluate_policy_snapshot(
            config=config,
            seed=seed,
            output_dir=output_dir,
            policy=policy,
            prefix="warmstart",
        )

    total_updates = int(train_cfg["total_updates"])
    episodes_per_update = int(train_cfg["episodes_per_update"])
    rng = np.random.RandomState(seed)
    training_rows: List[Dict[str, float]] = []

    for update_idx in range(total_updates):
        batches = []
        episode_metrics = []
        for episode_offset in range(episodes_per_update):
            result = collect_episode(
                env=env,
                policy=policy,
                rng=rng,
                gamma=float(train_cfg["gamma"]),
                gae_lambda=float(train_cfg["gae_lambda"]),
                seed=seed + update_idx * episodes_per_update + episode_offset,
                share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
                share_credit_stride=int(train_cfg.get("share_credit_stride", 1)),
                share_credit_margin=float(train_cfg.get("share_credit_margin", 0.0)),
                share_credit_mode=str(train_cfg.get("share_credit_mode", "donor_q_advantage")),
                share_credit_positive_only=bool(train_cfg.get("share_credit_positive_only", False)),
                share_credit_collect=int(train_cfg.get("share_credit_update_epochs", 0)) > 0,
                share_credit_rollout_horizon=int(train_cfg.get("share_credit_rollout_horizon", 1)),
            )
            batches.append(result["batch"])
            episode_metrics.append(result["metrics"])

        batch = merge_batches(batches=batches, obs_dim=policy.obs_dim, critic_obs_dim=policy.critic_obs_dim)

        update_stats = policy.ppo_update(
            batch=batch,
            learning_rate=float(train_cfg["learning_rate"]),
            clip_ratio=float(train_cfg["clip_ratio"]),
            value_coef=float(train_cfg["value_coef"]),
            entropy_coef=float(train_cfg["entropy_coef"]),
            ppo_epochs=int(train_cfg["ppo_epochs"]),
            minibatch_size=int(train_cfg["minibatch_size"]),
            max_grad_norm=float(train_cfg["max_grad_norm"]),
            share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
            trainable_param_group=train_cfg.get("ppo_trainable_param_group"),
        )
        direct_share_credit_stats = {
            "share_credit_direct_loss": 0.0,
            "share_credit_direct_samples": 0.0,
            "share_credit_direct_positive_rate": 0.0,
            "share_credit_direct_grad_norm": 0.0,
        }
        share_credit_update_epochs = int(train_cfg.get("share_credit_update_epochs", 0))
        if share_credit_update_epochs > 0:
            direct_share_credit_stats = policy.share_credit_update(
                obs=batch["obs"],
                targets=batch["share_credit_targets"],
                weights=batch["share_credit_weights"],
                learning_rate=float(train_cfg.get("share_credit_update_learning_rate", train_cfg["learning_rate"])),
                epochs=share_credit_update_epochs,
                minibatch_size=int(train_cfg.get("share_credit_update_minibatch_size", train_cfg["minibatch_size"])),
                max_grad_norm=float(train_cfg.get("share_credit_update_max_grad_norm", train_cfg["max_grad_norm"])),
                trainable_param_group=train_cfg.get("share_credit_update_trainable_param_group"),
            )
        auxiliary_bc_stats = {"bc_loss": 0.0, "bc_accuracy": 0.0, "grad_norm": 0.0, "samples": 0}
        auxiliary_bc_every = int(train_cfg.get("auxiliary_bc_every_updates", 0))
        if auxiliary_bc_every > 0 and (update_idx + 1) % auxiliary_bc_every == 0:
            auxiliary_bc_stats = auxiliary_bc_update(
                policy=policy,
                dataset=auxiliary_bc_dataset,
                train_cfg=train_cfg,
            )

        row = {
            "update": update_idx,
            "condition": env.condition,
            "seed": seed,
            "episode_return": float(np.mean([item["episode_return"] for item in episode_metrics])),
            "mean_lifetime": float(np.mean([item["mean_lifetime"] for item in episode_metrics])),
            "death_rate": float(np.mean([item["death_rate"] for item in episode_metrics])),
            "mean_energy": float(np.mean([item["mean_energy"] for item in episode_metrics])),
            "share_rate": float(np.mean([item["share_rate"] for item in episode_metrics])),
            "forage_rate": float(np.mean([item["forage_rate"] for item in episode_metrics])),
            "entropy": float(np.mean([item["entropy"] for item in episode_metrics])),
            "mean_abs_energy_error": float(np.mean([item["mean_abs_energy_error"] for item in episode_metrics])),
            "first_death_step": float(np.mean([item["first_death_step"] for item in episode_metrics])),
            "policy_loss": update_stats["policy_loss"],
            "value_loss": update_stats["value_loss"],
            "grad_norm": update_stats["grad_norm"],
            "share_credit_loss": update_stats["share_credit_loss"],
            "share_credit_samples": update_stats["share_credit_samples"],
            "share_credit_positive_rate": update_stats["share_credit_positive_rate"],
            "share_credit_direct_loss": direct_share_credit_stats["share_credit_direct_loss"],
            "share_credit_direct_samples": direct_share_credit_stats["share_credit_direct_samples"],
            "share_credit_direct_positive_rate": direct_share_credit_stats["share_credit_direct_positive_rate"],
            "share_credit_direct_grad_norm": direct_share_credit_stats["share_credit_direct_grad_norm"],
            "aux_bc_loss": auxiliary_bc_stats["bc_loss"],
            "aux_bc_accuracy": auxiliary_bc_stats["bc_accuracy"],
            "aux_bc_grad_norm": auxiliary_bc_stats["grad_norm"],
            "aux_bc_samples": auxiliary_bc_stats["samples"],
        }
        training_rows.append(row)

        checkpoint_payload = build_checkpoint_payload(
            policy=policy,
            env=env,
            config=config,
            seed=seed,
            update=update_idx,
        )
        save_pickle(output_dir / "latest_checkpoint.pkl", checkpoint_payload)
        if update_idx == total_updates - 1 or (update_idx + 1) % 10 == 0:
            save_pickle(output_dir / f"checkpoint_update_{update_idx:03d}.pkl", checkpoint_payload)

        print(json.dumps(row, sort_keys=True))

    save_training_log(output_dir / "training_log.csv", training_rows)
    save_json(output_dir / "train_config_snapshot.json", config)
    save_json(output_dir / "warmstart_summary.json", warmstart_stats)

    summary = evaluate_policy_snapshot(
        config=config,
        seed=seed,
        output_dir=output_dir,
        policy=policy,
        prefix="final",
    )
    if total_updates == 0:
        save_pickle(
            output_dir / "latest_checkpoint.pkl",
            build_checkpoint_payload(policy=policy, env=env, config=config, seed=seed, update=-1),
        )
    if warmstart_eval_summary is not None:
        save_json(output_dir / "warmstart_eval_summary.json", warmstart_eval_summary)


if __name__ == "__main__":
    main()
