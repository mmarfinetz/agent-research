from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from train.common import ensure_dir, load_config, load_pickle, resolve_output_dir, save_json
from train.policies import ScriptedPolicySet, SimpleActorCriticPolicy

EVALUATION_MODES = {"deterministic_argmax", "stochastic_sample", "policy_distribution"}


@dataclass
class EvaluationActionBundle:
    executed_actions: np.ndarray
    argmax_actions: np.ndarray
    sampled_actions: np.ndarray
    probs: np.ndarray


def build_policy_from_checkpoint(
    checkpoint_path: Union[str, Path],
    obs_dim: int,
    action_dim: int,
) -> Tuple[SimpleActorCriticPolicy, Dict]:
    checkpoint = load_pickle(checkpoint_path)
    meta = checkpoint["meta"]
    policy_obs_dim = int(meta.get("observation_dim", obs_dim))
    policy = SimpleActorCriticPolicy(
        obs_dim=policy_obs_dim,
        base_observation_dim=int(meta.get("base_observation_dim", obs_dim)),
        action_dim=action_dim,
        hidden_size=int(meta["hidden_size"]),
        seed=int(meta["seed"]),
        critic_obs_dim=int(meta.get("critic_observation_dim", policy_obs_dim)),
        use_centralized_critic=bool(meta.get("use_centralized_critic", False)),
        actor_mode=str(meta.get("actor_mode", "flat")),
        share_trigger_threshold=float(meta.get("share_trigger_threshold", 0.5)),
        share_gate_bias_init=float(meta.get("share_gate_bias_init", 0.0)),
    )
    policy.load_state_dict(checkpoint["state_dict"])
    return policy, meta


def _one_hot_probabilities(actions: np.ndarray, action_dim: int) -> np.ndarray:
    probs = np.zeros((len(actions), action_dim), dtype=np.float64)
    probs[np.arange(len(actions)), actions.astype(int)] = 1.0
    return probs


def _initialize_stacked_observations(observations: np.ndarray, stack_size: int) -> np.ndarray:
    observations = np.asarray(observations, dtype=np.float64)
    stack_size = max(1, int(stack_size))
    if stack_size == 1:
        return observations.copy()
    return np.tile(observations, (1, stack_size))


def _advance_stacked_observations(stacked_observations: np.ndarray, next_observations: np.ndarray) -> np.ndarray:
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


def _apply_dead_agent_mask(
    env: ViabilityWorldMinimal,
    executed_actions: np.ndarray,
    argmax_actions: np.ndarray,
    sampled_actions: np.ndarray,
    probs: np.ndarray,
) -> EvaluationActionBundle:
    executed_actions = executed_actions.astype(int).copy()
    argmax_actions = argmax_actions.astype(int).copy()
    sampled_actions = sampled_actions.astype(int).copy()
    probs = np.asarray(probs, dtype=np.float64).copy()
    for agent in env.agents:
        if agent.alive:
            continue
        wait_action = 6
        executed_actions[agent.agent_id] = wait_action
        argmax_actions[agent.agent_id] = wait_action
        sampled_actions[agent.agent_id] = wait_action
        probs[agent.agent_id, :] = 0.0
        probs[agent.agent_id, wait_action] = 1.0
    return EvaluationActionBundle(
        executed_actions=executed_actions,
        argmax_actions=argmax_actions,
        sampled_actions=sampled_actions,
        probs=probs,
    )


def select_actions(
    env: ViabilityWorldMinimal,
    observations: np.ndarray,
    rng: np.random.RandomState,
    policy: Optional[SimpleActorCriticPolicy] = None,
    scripted_policy_name: Optional[str] = None,
    evaluation_mode: str = "deterministic_argmax",
) -> EvaluationActionBundle:
    if evaluation_mode not in EVALUATION_MODES:
        raise ValueError(f"Unsupported evaluation mode: {evaluation_mode}")

    if scripted_policy_name is not None:
        chosen_actions = ScriptedPolicySet.by_name(scripted_policy_name)(env, rng).astype(int)
        probs = _one_hot_probabilities(chosen_actions, env.action_space_n)
        return _apply_dead_agent_mask(
            env=env,
            executed_actions=chosen_actions,
            argmax_actions=chosen_actions,
            sampled_actions=chosen_actions,
            probs=probs,
        )

    if policy is None:
        raise ValueError("Either a learned policy or a scripted policy name is required.")

    step = policy.act(observations, deterministic=False, rng=rng, action_mask=env.get_action_masks())
    sampled_actions = step.actions.astype(int).copy()
    argmax_actions = step.deterministic_actions.astype(int).copy()
    executed_actions = argmax_actions.copy() if evaluation_mode == "deterministic_argmax" else sampled_actions.copy()
    return _apply_dead_agent_mask(
        env=env,
        executed_actions=executed_actions,
        argmax_actions=argmax_actions,
        sampled_actions=sampled_actions,
        probs=step.probs,
    )


def _local_food_count(
    food_grid: Optional[np.ndarray],
    position: Tuple[int, int],
    obs_radius: int,
    grid_size: int,
) -> float:
    """Active food in the actor's radius-`obs_radius` observation window.

    Mirrors the food channel window built in ViabilityWorldMinimal._build_observation,
    so this matches the local food the actor actually observed at its pre-step position.
    """
    if food_grid is None:
        return float("nan")
    ax, ay = int(position[0]), int(position[1])
    total = 0.0
    for dx in range(-obs_radius, obs_radius + 1):
        for dy in range(-obs_radius, obs_radius + 1):
            gx, gy = ax + dx, ay + dy
            if 0 <= gx < grid_size and 0 <= gy < grid_size:
                total += float(food_grid[gx, gy])
    return total


def _pairwise_rows(
    env: ViabilityWorldMinimal,
    info: Dict[str, object],
    seed: int,
    evaluation_mode: str,
    action_bundle: EvaluationActionBundle,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    positions_before = [tuple(position) for position in info["positions_before"]]
    energies_before = [float(value) for value in info["energies_before"]]
    alive_before = [bool(flag) for flag in info["alive_before"]]
    food_active_before = info.get("food_active_before")
    local_food = [
        _local_food_count(food_active_before, position, env.obs_radius, env.grid_size)
        for position in positions_before
    ]
    for agent_i in env.agents:
        for agent_j in env.agents:
            if agent_i.agent_id == agent_j.agent_id:
                continue
            position_i = positions_before[agent_i.agent_id]
            position_j = positions_before[agent_j.agent_id]
            distance = abs(position_i[0] - position_j[0]) + abs(position_i[1] - position_j[1])
            row = {
                "episode_id": int(info["episode_id"]),
                "timestep": int(info["timestep"]),
                "condition": env.condition,
                "seed": int(seed),
                "evaluation_mode": evaluation_mode,
                "agent_i": int(agent_i.agent_id),
                "agent_j": int(agent_j.agent_id),
                "energy_i": float(energies_before[agent_i.agent_id]),
                "energy_j": float(energies_before[agent_j.agent_id]),
                "local_food_i": float(local_food[agent_i.agent_id]),
                "action_i": int(action_bundle.executed_actions[agent_i.agent_id]),
                "action_i_executed": int(action_bundle.executed_actions[agent_i.agent_id]),
                "action_i_argmax": int(action_bundle.argmax_actions[agent_i.agent_id]),
                "action_i_sampled": int(action_bundle.sampled_actions[agent_i.agent_id]),
                "position_i": position_i,
                "position_j": position_j,
                "alive_i": int(alive_before[agent_i.agent_id]),
                "alive_j": int(alive_before[agent_j.agent_id]),
                "food_pressure": float(1.0 - info["active_food_fraction"]),
                "visible_ij": int(distance <= env.obs_radius),
                "distance_ij": int(distance),
            }
            for action_idx in range(env.action_space_n):
                row[f"pi_i_{action_idx}"] = float(action_bundle.probs[agent_i.agent_id, action_idx])
            rows.append(row)
    return rows


def run_evaluation(
    env: ViabilityWorldMinimal,
    seed: int,
    episodes: int,
    rng: np.random.RandomState,
    policy: Optional[SimpleActorCriticPolicy] = None,
    scripted_policy_name: Optional[str] = None,
    evaluation_mode: str = "deterministic_argmax",
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, float]]:
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    lifetime_values: List[float] = []
    all_returns: List[float] = []
    all_deviations: List[float] = []
    all_share_rates: List[float] = []
    all_forage_rates: List[float] = []
    all_argmax_share_rates: List[float] = []
    all_sampled_share_rates: List[float] = []
    all_first_death_steps: List[float] = []

    for episode_idx in range(episodes):
        raw_observations = env.reset(seed=seed + episode_idx)
        stack_size = 1
        if policy is not None:
            if policy.obs_dim % env.observation_dim != 0:
                raise ValueError(
                    f"Policy observation width {policy.obs_dim} is not divisible by env observation width {env.observation_dim}."
                )
            stack_size = max(1, policy.obs_dim // env.observation_dim)
        observations = _initialize_stacked_observations(raw_observations, stack_size=stack_size)
        done = False
        agent_returns = np.zeros(env.num_agents, dtype=float)
        lifetimes = np.full(env.num_agents, env.max_steps, dtype=float)
        dead_marked = np.zeros(env.num_agents, dtype=bool)
        action_counts = 0
        share_count = 0
        forage_count = 0
        argmax_share_count = 0
        sampled_share_count = 0
        deviations: List[float] = []
        first_death_step = float(env.max_steps)

        while not done:
            action_bundle = select_actions(
                env=env,
                observations=observations,
                rng=rng,
                policy=policy,
                scripted_policy_name=scripted_policy_name,
                evaluation_mode=evaluation_mode,
            )
            next_observations, rewards, done, info = env.step(action_bundle.executed_actions)
            agent_returns += rewards
            alive_before = np.array(info["alive_before"], dtype=bool)
            action_counts += int(np.sum(alive_before))
            share_count += int(np.sum(action_bundle.executed_actions[alive_before] == 5))
            forage_count += int(np.sum(action_bundle.executed_actions[alive_before] == 4))
            argmax_share_count += int(np.sum(action_bundle.argmax_actions[alive_before] == 5))
            sampled_share_count += int(np.sum(action_bundle.sampled_actions[alive_before] == 5))
            deviations.extend([abs(energy - env.setpoint) for energy in info["energies_before"]])
            pairwise_rows.extend(_pairwise_rows(env, info, seed, evaluation_mode, action_bundle))

            if np.any(info["died_this_step"]) and first_death_step >= env.max_steps:
                first_death_step = float(info["timestep"] + 1)
            for idx, died in enumerate(info["died_this_step"]):
                if died and not dead_marked[idx]:
                    lifetimes[idx] = info["timestep"] + 1
                    dead_marked[idx] = True
            observations = _advance_stacked_observations(observations, next_observations)

        episode_rows.append(
            {
                "condition": env.condition,
                "seed": int(seed),
                "evaluation_mode": evaluation_mode,
                "episode_id": int(env.history[-1]["episode_id"]),
                "episode_index": episode_idx,
                "mean_return": float(np.mean(agent_returns)),
                "mean_lifetime": float(np.mean(lifetimes)),
                "median_lifetime": float(np.median(lifetimes)),
                "death_rate": float(np.mean(lifetimes < env.max_steps)),
                "mean_abs_energy_error": float(np.mean(deviations)) if deviations else 0.0,
                "share_rate": float(share_count / max(1, action_counts)),
                "forage_rate": float(forage_count / max(1, action_counts)),
                "argmax_share_rate": float(argmax_share_count / max(1, action_counts)),
                "sampled_share_rate": float(sampled_share_count / max(1, action_counts)),
                "mean_food_pressure": float(np.mean([1.0 - step["active_food_fraction"] for step in env.history])),
                "first_death_step": float(first_death_step),
            }
        )

        lifetime_values.append(float(np.mean(lifetimes)))
        all_returns.append(float(np.mean(agent_returns)))
        all_deviations.append(float(np.mean(deviations)) if deviations else 0.0)
        all_share_rates.append(float(share_count / max(1, action_counts)))
        all_forage_rates.append(float(forage_count / max(1, action_counts)))
        all_argmax_share_rates.append(float(argmax_share_count / max(1, action_counts)))
        all_sampled_share_rates.append(float(sampled_share_count / max(1, action_counts)))
        all_first_death_steps.append(float(first_death_step))

    summary = {
        "condition": env.condition,
        "seed": int(seed),
        "evaluation_mode": evaluation_mode,
        "episodes": int(episodes),
        "mean_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "mean_lifetime": float(np.mean(lifetime_values)) if lifetime_values else 0.0,
        "mean_abs_energy_error": float(np.mean(all_deviations)) if all_deviations else 0.0,
        "share_rate": float(np.mean(all_share_rates)) if all_share_rates else 0.0,
        "forage_rate": float(np.mean(all_forage_rates)) if all_forage_rates else 0.0,
        "argmax_share_rate": float(np.mean(all_argmax_share_rates)) if all_argmax_share_rates else 0.0,
        "sampled_share_rate": float(np.mean(all_sampled_share_rates)) if all_sampled_share_rates else 0.0,
        "first_death_step": float(np.mean(all_first_death_steps)) if all_first_death_steps else 0.0,
    }
    return episode_rows, pairwise_rows, summary


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate learned or scripted policies in ViabilityWorldMinimal.")
    parser.add_argument("--config", required=True, help="Path to config .yaml file")
    parser.add_argument("--checkpoint", help="Optional checkpoint for a learned policy")
    parser.add_argument(
        "--scripted-policy",
        choices=[
            "random",
            "greedy_forage",
            "homeostatic_forage",
            "share_if_adjacent_and_partner_low_proxy",
            "oracle_helper",
            "blind_neighbor_helper",
        ],
        help="Use a scripted policy instead of a learned checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override evaluation episode count")
    parser.add_argument("--seed", type=int, default=None, help="Override evaluation seed")
    parser.add_argument(
        "--evaluation-mode",
        choices=sorted(EVALUATION_MODES),
        default=None,
        help="How to execute learned-policy rollouts during evaluation",
    )
    parser.add_argument("--stochastic", action="store_true", help="Backward-compatible alias for stochastic_sample")
    parser.add_argument("--output-dir", help="Output directory for CSV and JSON artifacts")
    args = parser.parse_args()

    config = load_config(args.config)
    eval_seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    output_dir = resolve_output_dir(args.output_dir or config.get("output_dir"))
    ensure_dir(output_dir)

    env = ViabilityWorldMinimal(seed=eval_seed, **config["env"])
    episodes = int(args.episodes or config.get("evaluation", {}).get("episodes", 20))
    rng = np.random.RandomState(eval_seed)

    policy = None
    if args.checkpoint:
        policy, _ = build_policy_from_checkpoint(args.checkpoint, env.observation_dim, env.action_space_n)

    if policy is None and args.scripted_policy is None:
        raise ValueError("Provide either --checkpoint or --scripted-policy.")

    if args.evaluation_mode is not None:
        evaluation_mode = args.evaluation_mode
    elif args.stochastic:
        evaluation_mode = "stochastic_sample"
    else:
        evaluation_mode = "deterministic_argmax"

    episode_rows, pairwise_rows, summary = run_evaluation(
        env=env,
        seed=eval_seed,
        episodes=episodes,
        rng=rng,
        policy=policy,
        scripted_policy_name=args.scripted_policy,
        evaluation_mode=evaluation_mode,
    )
    write_csv(output_dir / "episode_metrics.csv", episode_rows)
    write_csv(output_dir / "pairwise_rollouts.csv", pairwise_rows)
    save_json(output_dir / "evaluation_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
