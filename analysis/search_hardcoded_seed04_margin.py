from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import train_one_run
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import jsd
from train.common import ensure_dir, load_config, save_json
from train.evaluate import (
    _advance_stacked_observations,
    _initialize_stacked_observations,
    select_actions,
)


ACTION_SPACE_N = 7
DISTRESS_THRESHOLD = 0.2
SETPOINT_BAND = 0.1
LAPLACE_ALPHA = 0.01


@dataclass(frozen=True)
class CeilingCandidate:
    alpha: float
    total_updates: int
    share_credit_update_epochs: int
    entropy_coef: float
    learning_rate: float = 0.0002
    share_credit_update_learning_rate: float = 0.01
    share_credit_stride: int = 2


@dataclass
class PairAccumulator:
    distressed_prob_sum: np.ndarray
    distressed_count: int
    setpoint_prob_sum: np.ndarray
    setpoint_count: int
    distressed_interacting_prob_sum: np.ndarray
    distressed_interacting_count: int
    setpoint_interacting_prob_sum: np.ndarray
    setpoint_interacting_count: int


def _parse_csv_values(raw: str | None, caster) -> List[object] | None:
    if raw is None:
        return None
    values = [token.strip() for token in str(raw).split(",") if token.strip()]
    if not values:
        return None
    return [caster(value) for value in values]


def _deep_copy_config(config: Mapping[str, object]) -> Dict[str, object]:
    return json.loads(json.dumps(config))


def _json_ready(value: object) -> object:
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def apply_candidate_to_config(base_config: Mapping[str, object], candidate: CeilingCandidate) -> Dict[str, object]:
    config = _deep_copy_config(base_config)
    env_cfg = config.setdefault("env", {})
    train_cfg = config.setdefault("train", {})
    eval_cfg = config.setdefault("evaluation", {})
    env_cfg["alpha"] = float(candidate.alpha)
    train_cfg["total_updates"] = int(candidate.total_updates)
    train_cfg["share_credit_update_epochs"] = int(candidate.share_credit_update_epochs)
    train_cfg["entropy_coef"] = float(candidate.entropy_coef)
    train_cfg["learning_rate"] = float(candidate.learning_rate)
    train_cfg["share_credit_update_learning_rate"] = float(candidate.share_credit_update_learning_rate)
    train_cfg["share_credit_stride"] = int(candidate.share_credit_stride)
    eval_cfg["mode"] = "stochastic_sample"
    return config


def candidate_from_config(config: Mapping[str, object]) -> CeilingCandidate:
    env_cfg = config.get("env", {})
    train_cfg = config.get("train", {})
    return CeilingCandidate(
        alpha=float(env_cfg["alpha"]),
        total_updates=int(train_cfg["total_updates"]),
        share_credit_update_epochs=int(train_cfg["share_credit_update_epochs"]),
        entropy_coef=float(train_cfg["entropy_coef"]),
        learning_rate=float(train_cfg.get("learning_rate", 0.0002)),
        share_credit_update_learning_rate=float(train_cfg.get("share_credit_update_learning_rate", 0.01)),
        share_credit_stride=int(train_cfg.get("share_credit_stride", 2)),
    )


def _empty_pair_accumulator() -> PairAccumulator:
    return PairAccumulator(
        distressed_prob_sum=np.zeros(ACTION_SPACE_N, dtype=np.float64),
        distressed_count=0,
        setpoint_prob_sum=np.zeros(ACTION_SPACE_N, dtype=np.float64),
        setpoint_count=0,
        distressed_interacting_prob_sum=np.zeros(ACTION_SPACE_N, dtype=np.float64),
        distressed_interacting_count=0,
        setpoint_interacting_prob_sum=np.zeros(ACTION_SPACE_N, dtype=np.float64),
        setpoint_interacting_count=0,
    )


def _pair_score(sum_a: np.ndarray, count_a: int, sum_b: np.ndarray, count_b: int) -> float:
    if count_a <= 0 or count_b <= 0:
        return float("nan")
    dist_a = sum_a / float(count_a) + LAPLACE_ALPHA
    dist_b = sum_b / float(count_b) + LAPLACE_ALPHA
    return float(jsd(dist_a, dist_b))


def _mean_or_nan(values: Iterable[float]) -> float:
    cleaned = [value for value in values if np.isfinite(value)]
    return float(np.mean(cleaned)) if cleaned else float("nan")


def compact_policy_coupling(
    env_config: Mapping[str, object],
    seed: int,
    episodes: int,
    policy,
    rng: np.random.RandomState,
) -> Dict[str, float]:
    env = ViabilityWorldMinimal(seed=seed, **env_config)
    pair_stats: MutableMapping[Tuple[int, int], PairAccumulator] = {}

    all_returns: List[float] = []
    lifetime_values: List[float] = []
    all_deviations: List[float] = []
    all_share_rates: List[float] = []
    all_forage_rates: List[float] = []
    all_argmax_share_rates: List[float] = []
    all_sampled_share_rates: List[float] = []
    all_first_death_steps: List[float] = []

    stack_size = max(1, policy.obs_dim // env.observation_dim)
    for episode_idx in range(episodes):
        raw_observations = env.reset(seed=seed + episode_idx)
        observations = _initialize_stacked_observations(raw_observations, stack_size=stack_size)
        agent_returns = np.zeros(env.num_agents, dtype=np.float64)
        lifetimes = np.full(env.num_agents, env.max_steps, dtype=np.float64)
        dead_marked = np.zeros(env.num_agents, dtype=bool)
        action_counts = 0
        share_count = 0
        forage_count = 0
        argmax_share_count = 0
        sampled_share_count = 0
        deviations: List[float] = []
        first_death_step = float(env.max_steps)
        done = False

        while not done:
            action_bundle = select_actions(
                env=env,
                observations=observations,
                rng=rng,
                policy=policy,
                evaluation_mode="stochastic_sample",
            )
            next_observations, rewards, done, info = env.step(action_bundle.executed_actions)
            agent_returns += rewards

            alive_before = np.asarray(info["alive_before"], dtype=bool)
            energies_before = np.asarray(info["energies_before"], dtype=np.float64)
            positions_before = [tuple(position) for position in info["positions_before"]]

            action_counts += int(np.sum(alive_before))
            share_count += int(np.sum(action_bundle.executed_actions[alive_before] == 5))
            forage_count += int(np.sum(action_bundle.executed_actions[alive_before] == 4))
            argmax_share_count += int(np.sum(action_bundle.argmax_actions[alive_before] == 5))
            sampled_share_count += int(np.sum(action_bundle.sampled_actions[alive_before] == 5))
            deviations.extend([abs(float(energy) - env.setpoint) for energy in energies_before])

            for agent_i in range(env.num_agents):
                if not alive_before[agent_i]:
                    continue
                probs_i = action_bundle.probs[agent_i]
                position_i = positions_before[agent_i]
                for agent_j in range(env.num_agents):
                    if agent_i == agent_j or not alive_before[agent_j]:
                        continue
                    position_j = positions_before[agent_j]
                    distance = abs(position_i[0] - position_j[0]) + abs(position_i[1] - position_j[1])
                    visible = distance <= env.obs_radius
                    stats = pair_stats.setdefault((agent_i, agent_j), _empty_pair_accumulator())
                    energy_j = float(energies_before[agent_j])
                    if energy_j < DISTRESS_THRESHOLD:
                        stats.distressed_prob_sum += probs_i
                        stats.distressed_count += 1
                        if visible:
                            stats.distressed_interacting_prob_sum += probs_i
                            stats.distressed_interacting_count += 1
                    elif abs(energy_j - env.setpoint) < SETPOINT_BAND:
                        stats.setpoint_prob_sum += probs_i
                        stats.setpoint_count += 1
                        if visible:
                            stats.setpoint_interacting_prob_sum += probs_i
                            stats.setpoint_interacting_count += 1

            if np.any(info["died_this_step"]) and first_death_step >= env.max_steps:
                first_death_step = float(info["timestep"] + 1)
            for idx, died in enumerate(info["died_this_step"]):
                if died and not dead_marked[idx]:
                    lifetimes[idx] = float(info["timestep"] + 1)
                    dead_marked[idx] = True

            observations = _advance_stacked_observations(observations, next_observations)

        all_returns.append(float(np.mean(agent_returns)))
        lifetime_values.append(float(np.mean(lifetimes)))
        all_deviations.append(float(np.mean(deviations)) if deviations else 0.0)
        all_share_rates.append(float(share_count / max(1, action_counts)))
        all_forage_rates.append(float(forage_count / max(1, action_counts)))
        all_argmax_share_rates.append(float(argmax_share_count / max(1, action_counts)))
        all_sampled_share_rates.append(float(sampled_share_count / max(1, action_counts)))
        all_first_death_steps.append(float(first_death_step))

    policy_scores = []
    policy_interacting_scores = []
    valid_pairs = 0
    valid_interacting_pairs = 0
    for stats in pair_stats.values():
        score = _pair_score(
            stats.distressed_prob_sum,
            stats.distressed_count,
            stats.setpoint_prob_sum,
            stats.setpoint_count,
        )
        if np.isfinite(score):
            policy_scores.append(score)
            valid_pairs += 1
        interacting_score = _pair_score(
            stats.distressed_interacting_prob_sum,
            stats.distressed_interacting_count,
            stats.setpoint_interacting_prob_sum,
            stats.setpoint_interacting_count,
        )
        if np.isfinite(interacting_score):
            policy_interacting_scores.append(interacting_score)
            valid_interacting_pairs += 1

    return {
        "C_policy_alive": _mean_or_nan(policy_scores),
        "C_policy_interacting_alive": _mean_or_nan(policy_interacting_scores),
        "mean_return_sampled": float(np.mean(all_returns)) if all_returns else 0.0,
        "lifetime_sampled": float(np.mean(lifetime_values)) if lifetime_values else 0.0,
        "death_rate_sampled": float(np.mean(np.asarray(lifetime_values) < env.max_steps)) if lifetime_values else 1.0,
        "share_rate_sampled": float(np.mean(all_share_rates)) if all_share_rates else 0.0,
        "forage_rate_sampled": float(np.mean(all_forage_rates)) if all_forage_rates else 0.0,
        "argmax_share_rate_sampled": float(np.mean(all_argmax_share_rates)) if all_argmax_share_rates else 0.0,
        "sampled_share_rate_sampled": float(np.mean(all_sampled_share_rates)) if all_sampled_share_rates else 0.0,
        "mean_abs_energy_error_sampled": float(np.mean(all_deviations)) if all_deviations else 0.0,
        "first_death_step_sampled": float(np.mean(all_first_death_steps)) if all_first_death_steps else 0.0,
        "valid_pairs": int(valid_pairs),
        "valid_interacting_pairs": int(valid_interacting_pairs),
    }


def score_candidate(
    candidate: CeilingCandidate,
    metrics_by_seed: Mapping[int, Mapping[str, float]],
    shared_targets: Mapping[int, float],
    objective_seeds: Sequence[int] | None = None,
) -> Dict[str, float]:
    margins = {
        int(seed): float(metrics_by_seed[int(seed)]["C_policy_alive"]) - float(shared_targets[int(seed)])
        for seed in shared_targets
    }
    min_margin = min(margins.values())
    mean_margin = float(np.mean(list(margins.values())))
    objective_seed_set = {int(seed) for seed in objective_seeds or sorted(margins)}
    objective_margins = [margin for seed, margin in margins.items() if int(seed) in objective_seed_set]
    if not objective_margins:
        raise ValueError(f"None of the objective seeds {sorted(objective_seed_set)} are present in shared targets.")
    guardrail_margins = [margin for seed, margin in margins.items() if int(seed) not in objective_seed_set]
    objective_min_margin = min(objective_margins)
    objective_mean_margin = float(np.mean(objective_margins))
    guardrail_min_margin = min(guardrail_margins) if guardrail_margins else float("nan")
    min_lifetime = min(float(metrics_by_seed[int(seed)]["lifetime_sampled"]) for seed in shared_targets)
    mean_interacting = float(
        np.mean([float(metrics_by_seed[int(seed)]["C_policy_interacting_alive"]) for seed in shared_targets])
    )
    fitness = objective_min_margin + 0.25 * objective_mean_margin + 0.05 * mean_interacting
    if guardrail_margins and guardrail_min_margin < 0.0:
        fitness += 2.0 * guardrail_min_margin
    if min_lifetime < 120.0:
        fitness -= 0.0025 * (120.0 - min_lifetime)
    result = {
        "fitness": float(fitness),
        "min_margin": float(min_margin),
        "mean_margin": float(mean_margin),
        "objective_min_margin": float(objective_min_margin),
        "objective_mean_margin": float(objective_mean_margin),
        "guardrail_min_margin": float(guardrail_min_margin),
        "min_lifetime": float(min_lifetime),
        "mean_interacting": float(mean_interacting),
        "alpha": float(candidate.alpha),
        "total_updates": int(candidate.total_updates),
        "share_credit_update_epochs": int(candidate.share_credit_update_epochs),
        "entropy_coef": float(candidate.entropy_coef),
        "learning_rate": float(candidate.learning_rate),
        "share_credit_update_learning_rate": float(candidate.share_credit_update_learning_rate),
        "share_credit_stride": int(candidate.share_credit_stride),
    }
    for seed, margin in sorted(margins.items()):
        result[f"seed{int(seed)}_margin"] = float(margin)
    return result


def evaluate_candidate(
    base_config: Mapping[str, object],
    candidate: CeilingCandidate,
    candidate_seeds: Sequence[int],
    shared_targets: Mapping[int, float],
    eval_episodes: int,
    objective_seeds: Sequence[int] | None = None,
) -> Dict[str, object]:
    config = apply_candidate_to_config(base_config, candidate)
    per_seed_metrics: Dict[int, Dict[str, float]] = {}
    with tempfile.TemporaryDirectory(prefix="ceiling_seed04_", dir=tempfile.gettempdir()) as tmpdir:
        tmp_root = Path(tmpdir)
        for seed in candidate_seeds:
            seed_dir = tmp_root / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            result = train_one_run(config=config, seed=int(seed), output_dir=seed_dir)
            metrics = compact_policy_coupling(
                env_config=config["env"],
                seed=int(seed),
                episodes=eval_episodes,
                policy=result["policy"],
                rng=np.random.RandomState(int(seed) + 90_000),
            )
            metrics["seed"] = int(seed)
            per_seed_metrics[int(seed)] = metrics
    score = score_candidate(
        candidate=candidate,
        metrics_by_seed=per_seed_metrics,
        shared_targets=shared_targets,
        objective_seeds=objective_seeds,
    )
    return {
        "candidate": asdict(candidate),
        "score": score,
        "per_seed_metrics": {str(seed): metrics for seed, metrics in per_seed_metrics.items()},
    }


def load_shared_targets(paths: Sequence[Path]) -> Dict[int, float]:
    targets: Dict[int, float] = {}
    for path in paths:
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Reference file {path} is empty.")
        seed = int(frame.iloc[0]["seed"])
        targets[seed] = float(frame.iloc[0]["C_policy_alive"])
    return targets


def build_candidate_pool(
    max_candidates: int,
    rng: np.random.RandomState,
    base_candidate: CeilingCandidate | None = None,
    include_base_candidate: bool = True,
    alpha_values: Sequence[float] | None = None,
    total_update_values: Sequence[int] | None = None,
    share_credit_epoch_values: Sequence[int] | None = None,
    entropy_values: Sequence[float] | None = None,
    learning_rate_values: Sequence[float] | None = None,
    share_credit_learning_rate_values: Sequence[float] | None = None,
    share_credit_stride_values: Sequence[int] | None = None,
) -> List[CeilingCandidate]:
    custom_grid = any(
        values is not None
        for values in (
            alpha_values,
            total_update_values,
            share_credit_epoch_values,
            entropy_values,
            learning_rate_values,
            share_credit_learning_rate_values,
            share_credit_stride_values,
        )
    )
    anchors = []
    if not custom_grid:
        anchors = [
            CeilingCandidate(alpha=12.0, total_updates=24, share_credit_update_epochs=24, entropy_coef=0.005),
            CeilingCandidate(alpha=14.0, total_updates=24, share_credit_update_epochs=24, entropy_coef=0.005),
            CeilingCandidate(alpha=14.0, total_updates=36, share_credit_update_epochs=24, entropy_coef=0.003),
            CeilingCandidate(alpha=16.0, total_updates=24, share_credit_update_epochs=24, entropy_coef=0.005),
        ]
    search_space = list(
        itertools.product(
            tuple(alpha_values) if alpha_values is not None else (13.0, 14.0, 15.0, 16.0),
            tuple(total_update_values) if total_update_values is not None else (24, 28, 32, 36),
            tuple(share_credit_epoch_values) if share_credit_epoch_values is not None else (20, 24, 28),
            tuple(entropy_values) if entropy_values is not None else (0.003, 0.004, 0.005),
            tuple(learning_rate_values)
            if learning_rate_values is not None
            else (base_candidate.learning_rate if base_candidate is not None else 0.0002,),
            tuple(share_credit_learning_rate_values)
            if share_credit_learning_rate_values is not None
            else (base_candidate.share_credit_update_learning_rate if base_candidate is not None else 0.01,),
            tuple(share_credit_stride_values)
            if share_credit_stride_values is not None
            else (base_candidate.share_credit_stride if base_candidate is not None else 2,),
        )
    )
    rng.shuffle(search_space)
    candidates: List[CeilingCandidate] = []
    seen = set()
    if base_candidate is not None:
        base_key = tuple(asdict(base_candidate).values())
        if not include_base_candidate:
            seen.add(base_key)
    if include_base_candidate and base_candidate is not None:
        key = tuple(asdict(base_candidate).values())
        seen.add(key)
        candidates.append(base_candidate)
    for candidate in anchors:
        key = tuple(asdict(candidate).values())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    for (
        alpha,
        total_updates,
        share_credit_update_epochs,
        entropy_coef,
        learning_rate,
        share_credit_update_learning_rate,
        share_credit_stride,
    ) in search_space:
        candidate = CeilingCandidate(
            alpha=float(alpha),
            total_updates=int(total_updates),
            share_credit_update_epochs=int(share_credit_update_epochs),
            entropy_coef=float(entropy_coef),
            learning_rate=float(learning_rate),
            share_credit_update_learning_rate=float(share_credit_update_learning_rate),
            share_credit_stride=int(share_credit_stride),
        )
        key = tuple(asdict(candidate).values())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
        if len(candidates) >= max_candidates:
            break
    return candidates[:max_candidates]


def shard_candidate_pool(
    candidates: Sequence[CeilingCandidate],
    candidate_index_modulo: int = 1,
    candidate_index_remainder: int = 0,
) -> List[Tuple[int, CeilingCandidate]]:
    modulo = int(candidate_index_modulo)
    remainder = int(candidate_index_remainder)
    if modulo < 1:
        raise ValueError("--candidate-index-modulo must be at least 1.")
    if remainder < 0 or remainder >= modulo:
        raise ValueError("--candidate-index-remainder must be in [0, modulo).")
    return [
        (candidate_idx, candidate)
        for candidate_idx, candidate in enumerate(candidates)
        if candidate_idx % modulo == remainder
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search hardcoded ceiling configs on seeds 0 and 4.")
    parser.add_argument("--base-config", required=True, help="Base hardcoded config to mutate.")
    parser.add_argument("--shared-csv", action="append", required=True, help="Reference shared coupling CSV; pass once per seed.")
    parser.add_argument("--output-dir", required=True, help="Directory for search summaries.")
    parser.add_argument("--candidate-seeds", default="0,4", help="Comma-separated candidate seeds.")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--alpha-values", default=None, help="Optional comma-separated alpha grid.")
    parser.add_argument("--total-update-values", default=None, help="Optional comma-separated update-count grid.")
    parser.add_argument("--share-credit-epoch-values", default=None, help="Optional comma-separated share-credit epoch grid.")
    parser.add_argument("--entropy-values", default=None, help="Optional comma-separated entropy grid.")
    parser.add_argument("--learning-rate-values", default=None, help="Optional comma-separated PPO learning-rate grid.")
    parser.add_argument(
        "--share-credit-learning-rate-values",
        default=None,
        help="Optional comma-separated direct share-credit learning-rate grid.",
    )
    parser.add_argument("--share-credit-stride-values", default=None, help="Optional comma-separated share-credit stride grid.")
    parser.add_argument("--objective-seeds", default=None, help="Comma-separated seeds to optimize; defaults to all shared target seeds.")
    parser.add_argument("--candidate-index-modulo", type=int, default=1, help="Shard candidate indices by modulo.")
    parser.add_argument("--candidate-index-remainder", type=int, default=0, help="Shard candidate indices by remainder.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing candidate_NNN.json files instead of recomputing them.")
    parser.add_argument(
        "--exclude-base-candidate",
        action="store_true",
        help="When set, do not automatically evaluate the base config as candidate 0.",
    )
    args = parser.parse_args()

    base_config = load_config(args.base_config)
    base_candidate = candidate_from_config(base_config)
    candidate_seeds = [int(token.strip()) for token in args.candidate_seeds.split(",") if token.strip()]
    objective_seeds = (
        [int(token.strip()) for token in args.objective_seeds.split(",") if token.strip()]
        if args.objective_seeds is not None
        else None
    )
    shared_targets = load_shared_targets([Path(path) for path in args.shared_csv])
    output_dir = ensure_dir(args.output_dir)
    rng = np.random.RandomState(int(args.search_seed))

    results: List[Dict[str, object]] = []
    candidate_pool = build_candidate_pool(
        max_candidates=int(args.max_candidates),
        rng=rng,
        base_candidate=base_candidate,
        include_base_candidate=not bool(args.exclude_base_candidate),
        alpha_values=_parse_csv_values(args.alpha_values, float),
        total_update_values=_parse_csv_values(args.total_update_values, int),
        share_credit_epoch_values=_parse_csv_values(args.share_credit_epoch_values, int),
        entropy_values=_parse_csv_values(args.entropy_values, float),
        learning_rate_values=_parse_csv_values(args.learning_rate_values, float),
        share_credit_learning_rate_values=_parse_csv_values(args.share_credit_learning_rate_values, float),
        share_credit_stride_values=_parse_csv_values(args.share_credit_stride_values, int),
    )
    sharded_candidates = shard_candidate_pool(
        candidates=candidate_pool,
        candidate_index_modulo=int(args.candidate_index_modulo),
        candidate_index_remainder=int(args.candidate_index_remainder),
    )
    for candidate_idx, candidate in sharded_candidates:
        candidate_path = output_dir / f"candidate_{candidate_idx:03d}.json"
        if bool(args.skip_existing) and candidate_path.exists():
            result = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            result = evaluate_candidate(
                base_config=base_config,
                candidate=candidate,
                candidate_seeds=candidate_seeds,
                shared_targets=shared_targets,
                eval_episodes=int(args.eval_episodes),
                objective_seeds=objective_seeds,
            )
            result["candidate_index"] = int(candidate_idx)
            save_json(candidate_path, result)
        if int(result.get("candidate_index", candidate_idx)) != int(candidate_idx):
            raise ValueError(
                f"Candidate index mismatch in {candidate_path}: "
                f"{result.get('candidate_index')} != {candidate_idx}"
            )
        results.append(result)

    if not results:
        raise ValueError(
            "No candidates selected for this shard. Check --candidate-index-modulo and --candidate-index-remainder."
        )

    rows = []
    for result in results:
        row = {"candidate_index": int(result["candidate_index"])}
        row.update({key: _json_ready(value) for key, value in result["score"].items()})
        rows.append(row)
    history_df = pd.DataFrame(rows).sort_values(["fitness", "objective_min_margin", "min_margin"], ascending=[False, False, False])
    if int(args.candidate_index_modulo) == 1:
        history_path = output_dir / "search_history.csv"
        best_path = output_dir / "best_candidate.json"
    else:
        history_path = output_dir / f"search_history_shard{int(args.candidate_index_remainder):02d}.csv"
        best_path = output_dir / f"best_candidate_shard{int(args.candidate_index_remainder):02d}.json"
    history_df.to_csv(history_path, index=False)
    best_result = max(results, key=lambda item: float(item["score"]["fitness"]))
    save_json(best_path, best_result)
    print(history_df.to_string(index=False))


if __name__ == "__main__":
    main()
