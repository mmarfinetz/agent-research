from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import jsd
from train.common import ensure_dir, load_config
from train.evaluate import (
    _advance_stacked_observations,
    _initialize_stacked_observations,
    build_policy_from_checkpoint,
    select_actions,
)


def _stack_size_for_policy(env: ViabilityWorldMinimal, policy) -> int:
    if policy.obs_dim % env.observation_dim != 0:
        raise ValueError(
            f"Policy observation width {policy.obs_dim} is not divisible by env observation width {env.observation_dim}."
        )
    return max(1, policy.obs_dim // env.observation_dim)


def rollout_counterfactual_policy_probs(
    env: ViabilityWorldMinimal,
    policy,
    rng: np.random.RandomState,
    focal_agent: int,
    horizon: int,
) -> List[np.ndarray]:
    observations = _initialize_stacked_observations(
        env.get_observations(),
        stack_size=_stack_size_for_policy(env, policy),
    )
    probabilities_observed: List[np.ndarray] = []
    done = False
    for _ in range(horizon):
        if done:
            break
        action_bundle = select_actions(
            env=env,
            observations=observations,
            rng=rng,
            policy=policy,
            evaluation_mode="policy_distribution",
        )
        probabilities_observed.append(np.array(action_bundle.probs[focal_agent], copy=True))
        next_observations, _, done, _ = env.step(action_bundle.executed_actions)
        observations = _advance_stacked_observations(observations, next_observations)
    return probabilities_observed


def action_distribution(probabilities: List[np.ndarray], action_space_n: int) -> np.ndarray:
    if not probabilities:
        return np.ones(action_space_n, dtype=np.float64) / action_space_n
    stacked = np.vstack(probabilities).astype(np.float64)
    return np.mean(stacked, axis=0)


def compute_interventional_coupling(
    env: ViabilityWorldMinimal,
    policy,
    seed: int,
    episodes: int,
    horizon: int,
    sample_limit: int,
    distressed_energy: float,
    setpoint_energy: float,
) -> Dict[str, object]:
    rng = np.random.RandomState(seed)
    samples: List[Dict[str, object]] = []

    for episode_idx in range(episodes):
        if len(samples) >= sample_limit:
            break
        observations = _initialize_stacked_observations(
            env.reset(seed=seed + episode_idx),
            stack_size=_stack_size_for_policy(env, policy),
        )
        done = False
        while not done and len(samples) < sample_limit:
            action_bundle = select_actions(
                env=env,
                observations=observations,
                rng=rng,
                policy=policy,
                evaluation_mode="deterministic_argmax",
            )
            next_observations, _, done, _ = env.step(action_bundle.executed_actions)
            observations = _advance_stacked_observations(observations, next_observations)
            state_after = env.clone_state()
            live_agents = [agent for agent in env.agents if agent.alive]
            for focal in live_agents:
                for partner in live_agents:
                    if focal.agent_id == partner.agent_id:
                        continue
                    distance = abs(focal.position[0] - partner.position[0]) + abs(focal.position[1] - partner.position[1])
                    if distance > env.obs_radius:
                        continue

                    env.restore_state(state_after)
                    env.set_agent_energy(partner.agent_id, distressed_energy)
                    distressed_probs = rollout_counterfactual_policy_probs(
                        env=env,
                        policy=policy,
                        rng=np.random.RandomState(seed + 100_000 + len(samples)),
                        focal_agent=focal.agent_id,
                        horizon=horizon,
                    )

                    env.restore_state(state_after)
                    env.set_agent_energy(partner.agent_id, setpoint_energy)
                    setpoint_probs = rollout_counterfactual_policy_probs(
                        env=env,
                        policy=policy,
                        rng=np.random.RandomState(seed + 200_000 + len(samples)),
                        focal_agent=focal.agent_id,
                        horizon=horizon,
                    )
                    env.restore_state(state_after)

                    score = jsd(
                        action_distribution(distressed_probs, env.action_space_n),
                        action_distribution(setpoint_probs, env.action_space_n),
                    )
                    samples.append(
                        {
                            "condition": env.condition,
                            "seed": int(seed),
                            "episode_index": episode_idx,
                            "focal_agent": int(focal.agent_id),
                            "partner_agent": int(partner.agent_id),
                            "distance": int(distance),
                            "distressed_policy_probs": [row.tolist() for row in distressed_probs],
                            "setpoint_policy_probs": [row.tolist() for row in setpoint_probs],
                            "C_intervention": float(score),
                        }
                    )
                    if len(samples) >= sample_limit:
                        break
                if len(samples) >= sample_limit:
                    break

    summary = {
        "condition": env.condition,
        "seed": int(seed),
        "episodes": int(episodes),
        "samples": int(len(samples)),
        "C_intervention": float(np.mean([sample["C_intervention"] for sample in samples])) if samples else np.nan,
    }
    return {"samples": samples, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run counterfactual partner-energy interventions.")
    parser.add_argument("--config", required=True, help="Path to config .yaml file")
    parser.add_argument("--checkpoint", required=True, help="Path to learned policy checkpoint")
    parser.add_argument("--output-dir", required=True, help="Directory for intervention CSV and JSON outputs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--sample-limit", type=int, default=50)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    env = ViabilityWorldMinimal(seed=seed, **config["env"])
    policy, _ = build_policy_from_checkpoint(args.checkpoint, env.observation_dim, env.action_space_n)
    distressed_energy = env.death_threshold + 0.1 * max(1e-8, env.setpoint - env.death_threshold)
    setpoint_energy = env.setpoint

    result = compute_interventional_coupling(
        env=env,
        policy=policy,
        seed=seed,
        episodes=args.episodes,
        horizon=args.horizon,
        sample_limit=args.sample_limit,
        distressed_energy=distressed_energy,
        setpoint_energy=setpoint_energy,
    )

    output_dir = ensure_dir(args.output_dir)
    pd.DataFrame(result["samples"]).to_csv(output_dir / "intervention_samples.csv", index=False)
    (output_dir / "intervention_summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
