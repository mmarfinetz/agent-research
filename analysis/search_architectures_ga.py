from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import train_one_run
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config, save_json
from train.evaluate import run_evaluation, write_csv


def _deep_copy_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(config))


def _resolve_evaluation_mode(config: Dict[str, Any]) -> str:
    evaluation_cfg = config.get("evaluation", {})
    if "mode" in evaluation_cfg:
        return str(evaluation_cfg["mode"])
    deterministic = bool(evaluation_cfg.get("deterministic", True))
    return "deterministic_argmax" if deterministic else "stochastic_sample"


def _load_reference_floor(path: Optional[Path], fallback_value: Optional[float]) -> Optional[float]:
    if path is None:
        return fallback_value
    frame = pd.read_csv(path)
    if frame.empty or "C_policy_alive" not in frame.columns:
        raise ValueError(f"Reference floor file {path} is missing `C_policy_alive`.")
    return float(frame.iloc[0]["C_policy_alive"])


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


@dataclass(frozen=True)
class CandidateGenome:
    actor_mode: str
    hidden_size: int
    observation_stack: int
    use_centralized_critic: bool
    learning_rate: float
    entropy_coef: float
    ppo_epochs: int
    warmstart_policy: str
    warmstart_balance_actions: bool
    warmstart_learning_rate: float
    share_trigger_threshold: float
    share_gate_bias_init: float
    share_credit_mode: str
    share_credit_aux_coef: float
    share_credit_rollout_horizon: int
    share_credit_positive_only: bool
    share_credit_margin: float
    share_credit_update_epochs: int
    share_credit_update_learning_rate: float


@dataclass
class CandidateScore:
    fitness: float
    components: Dict[str, float]
    metrics: Dict[str, float]


SEARCH_SPACE: Dict[str, Tuple[Any, ...]] = {
    "actor_mode": (
        "share_trigger",
        "share_dual_trigger",
        "share_context_trigger",
        "share_context_dual_trigger",
        "share_context_joint_trigger",
    ),
    "hidden_size": (32, 64, 96, 128),
    "observation_stack": (1, 2, 3),
    "use_centralized_critic": (False, True),
    "learning_rate": (0.0001, 0.0003, 0.0007),
    "entropy_coef": (0.001, 0.003, 0.005, 0.01),
    "ppo_epochs": (4, 6, 8),
    "warmstart_policy": ("greedy_forage", "homeostatic_forage", "blind_neighbor_helper"),
    "warmstart_balance_actions": (False, True),
    "warmstart_learning_rate": (0.001, 0.003),
    "share_trigger_threshold": (0.02, 0.05, 0.08, 0.12, 0.2),
    "share_gate_bias_init": (-4.0, -3.0, -2.5, -2.0, -1.0),
    "share_credit_mode": (
        "future_own_value_delta",
        "rollout_future_own_value_delta",
    ),
    "share_credit_aux_coef": (0.0, 1.0, 2.5, 5.0),
    "share_credit_rollout_horizon": (1, 2, 4, 6),
    "share_credit_positive_only": (False, True),
    "share_credit_margin": (0.0, 0.02),
    "share_credit_update_epochs": (4, 8, 12),
    "share_credit_update_learning_rate": (0.003, 0.01, 0.02),
}


def normalize_genome(genome: CandidateGenome) -> CandidateGenome:
    values = asdict(genome)
    if values["share_credit_mode"] != "rollout_future_own_value_delta":
        values["share_credit_rollout_horizon"] = 1
    if values["actor_mode"] == "share_trigger" and values["observation_stack"] > 2:
        values["observation_stack"] = 2
    return CandidateGenome(**values)


def genome_from_config(config: Dict[str, Any]) -> CandidateGenome:
    train_cfg = config["train"]
    return normalize_genome(
        CandidateGenome(
            actor_mode=str(train_cfg.get("actor_mode", "share_trigger")),
            hidden_size=int(train_cfg.get("hidden_size", 64)),
            observation_stack=int(train_cfg.get("observation_stack", 1)),
            use_centralized_critic=bool(train_cfg.get("use_centralized_critic", False)),
            learning_rate=float(train_cfg.get("learning_rate", 0.0003)),
            entropy_coef=float(train_cfg.get("entropy_coef", 0.005)),
            ppo_epochs=int(train_cfg.get("ppo_epochs", 6)),
            warmstart_policy=str(train_cfg.get("warmstart_policy", "greedy_forage")),
            warmstart_balance_actions=bool(train_cfg.get("warmstart_balance_actions", False)),
            warmstart_learning_rate=float(train_cfg.get("warmstart_learning_rate", train_cfg.get("learning_rate", 0.0003))),
            share_trigger_threshold=float(train_cfg.get("share_trigger_threshold", 0.08)),
            share_gate_bias_init=float(train_cfg.get("share_gate_bias_init", -3.0)),
            share_credit_mode=str(train_cfg.get("share_credit_mode", "future_own_value_delta")),
            share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
            share_credit_rollout_horizon=int(train_cfg.get("share_credit_rollout_horizon", 1)),
            share_credit_positive_only=bool(train_cfg.get("share_credit_positive_only", False)),
            share_credit_margin=float(train_cfg.get("share_credit_margin", 0.0)),
            share_credit_update_epochs=int(train_cfg.get("share_credit_update_epochs", 8)),
            share_credit_update_learning_rate=float(
                train_cfg.get("share_credit_update_learning_rate", train_cfg.get("learning_rate", 0.0003))
            ),
        )
    )


def random_genome(rng: np.random.RandomState) -> CandidateGenome:
    values = {key: SEARCH_SPACE[key][int(rng.randint(len(SEARCH_SPACE[key])))] for key in SEARCH_SPACE}
    return normalize_genome(CandidateGenome(**values))


def genome_key(genome: CandidateGenome) -> str:
    return json.dumps(asdict(normalize_genome(genome)), sort_keys=True)


def crossover_genomes(
    parent_a: CandidateGenome,
    parent_b: CandidateGenome,
    rng: np.random.RandomState,
) -> CandidateGenome:
    values: Dict[str, Any] = {}
    for key in asdict(parent_a):
        values[key] = getattr(parent_a, key) if rng.rand() < 0.5 else getattr(parent_b, key)
    return normalize_genome(CandidateGenome(**values))


def mutate_genome(
    genome: CandidateGenome,
    rng: np.random.RandomState,
    mutation_rate: float,
) -> CandidateGenome:
    values = asdict(genome)
    for key, options in SEARCH_SPACE.items():
        if rng.rand() < mutation_rate:
            current = values[key]
            candidates = [option for option in options if option != current]
            if candidates:
                values[key] = candidates[int(rng.randint(len(candidates)))]
    return normalize_genome(CandidateGenome(**values))


def apply_genome_to_config(
    base_config: Dict[str, Any],
    genome: CandidateGenome,
    train_total_updates: Optional[int] = None,
    train_episodes_per_update: Optional[int] = None,
    warmstart_epochs: Optional[int] = None,
    warmstart_episodes: Optional[int] = None,
) -> Dict[str, Any]:
    config = _deep_copy_config(base_config)
    train_cfg = config.setdefault("train", {})
    evaluation_cfg = config.setdefault("evaluation", {})
    normalized = normalize_genome(genome)
    for key, value in asdict(normalized).items():
        train_cfg[key] = value
    if train_total_updates is not None:
        train_cfg["total_updates"] = int(train_total_updates)
    if train_episodes_per_update is not None:
        train_cfg["episodes_per_update"] = int(train_episodes_per_update)
    if warmstart_epochs is not None:
        train_cfg["warmstart_epochs"] = int(warmstart_epochs)
    if warmstart_episodes is not None:
        train_cfg["warmstart_episodes"] = int(warmstart_episodes)
    train_cfg["track_warmstart_eval"] = False
    evaluation_cfg["mode"] = "stochastic_sample"
    return config


def _aggregate_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not metrics_list:
        return {}
    aggregate: Dict[str, Any] = {}
    keys = sorted({key for metrics in metrics_list for key in metrics})
    numeric_types = (np.integer, np.floating, int, float, bool, np.bool_)
    for key in keys:
        values = [metrics[key] for metrics in metrics_list if key in metrics]
        numeric_values = [float(value) for value in values if isinstance(value, numeric_types)]
        if len(numeric_values) == len(values) and numeric_values:
            aggregate[key] = float(np.mean(numeric_values))
        else:
            aggregate[key] = values[0]
    aggregate["seed_count"] = int(len(metrics_list))
    return aggregate


def score_candidate_metrics(
    metrics: Dict[str, float],
    reference_floor: Optional[float],
    min_lifetime: float,
) -> CandidateScore:
    c_policy = float(metrics.get("C_policy_alive", np.nan))
    c_argmax = float(metrics.get("C_argmax_alive", np.nan))
    lifetime = float(metrics.get("lifetime_sampled", 0.0))
    share_rate = float(metrics.get("share_rate_sampled", 0.0))
    death_rate = float(metrics.get("death_rate_sampled", 1.0))
    first_death_step = float(metrics.get("first_death_step_sampled", 0.0))
    gap_over_floor = c_policy - reference_floor if reference_floor is not None and np.isfinite(c_policy) else np.nan

    primary = gap_over_floor if np.isfinite(gap_over_floor) else c_policy
    fitness = float(primary)
    fitness += 0.25 * float(c_argmax if np.isfinite(c_argmax) else 0.0)
    fitness += 0.00025 * min(max(lifetime, 0.0), 160.0)
    if lifetime < min_lifetime:
        fitness -= 0.003 * (min_lifetime - lifetime)
    if share_rate > 0.2:
        fitness -= 0.75 * (share_rate - 0.2)
    if death_rate > 0.9:
        fitness -= 0.15 * (death_rate - 0.9) / 0.1
    if first_death_step < 15.0:
        fitness -= 0.005 * (15.0 - first_death_step)
    components = {
        "primary": float(primary),
        "gap_over_floor": float(gap_over_floor) if np.isfinite(gap_over_floor) else np.nan,
        "c_policy_alive": c_policy,
        "c_argmax_alive": c_argmax,
        "lifetime_sampled": lifetime,
        "share_rate_sampled": share_rate,
        "death_rate_sampled": death_rate,
        "first_death_step_sampled": first_death_step,
    }
    return CandidateScore(fitness=float(fitness), components=components, metrics=metrics)


def evaluate_candidate(
    base_config: Dict[str, Any],
    genome: CandidateGenome,
    candidate_seeds: Sequence[int],
    eval_episodes: int,
    candidate_dir: Path,
    reference_floor: Optional[float],
    min_lifetime: float,
    train_total_updates: Optional[int],
    train_episodes_per_update: Optional[int],
    warmstart_epochs: Optional[int],
    warmstart_episodes: Optional[int],
) -> CandidateScore:
    config = apply_genome_to_config(
        base_config=base_config,
        genome=genome,
        train_total_updates=train_total_updates,
        train_episodes_per_update=train_episodes_per_update,
        warmstart_epochs=warmstart_epochs,
        warmstart_episodes=warmstart_episodes,
    )
    ensure_dir(candidate_dir)
    save_json(candidate_dir / "candidate_config.json", config)
    per_seed_metrics: List[Dict[str, Any]] = []
    for candidate_seed in candidate_seeds:
        seed_config = _deep_copy_config(config)
        seed_config["seed"] = int(candidate_seed)
        seed_dir = ensure_dir(candidate_dir / f"seed_{int(candidate_seed)}")
        result = train_one_run(config=seed_config, seed=int(candidate_seed), output_dir=seed_dir)
        policy = result["policy"]
        env = ViabilityWorldMinimal(seed=int(candidate_seed), **seed_config["env"])
        episode_rows, pairwise_rows, summary = run_evaluation(
            env=env,
            seed=int(candidate_seed),
            episodes=eval_episodes,
            rng=np.random.RandomState(int(candidate_seed) + 90_000),
            policy=policy,
            evaluation_mode="stochastic_sample",
        )
        write_csv(seed_dir / "episode_metrics.csv", episode_rows)
        write_csv(seed_dir / "pairwise_rollouts.csv", pairwise_rows)
        save_json(seed_dir / "evaluation_summary.json", summary)

        coupling_df = compute_coupling_table(
            pairwise_df=pd.DataFrame(pairwise_rows),
            episode_df=pd.DataFrame(episode_rows),
        )
        coupling_df.to_csv(seed_dir / "coupling_summary.csv", index=False)
        seed_metrics = coupling_df.iloc[0].to_dict() if not coupling_df.empty else {}
        seed_metrics["seed"] = int(candidate_seed)
        per_seed_metrics.append(seed_metrics)
    metrics = _aggregate_metrics(per_seed_metrics)
    score = score_candidate_metrics(metrics=metrics, reference_floor=reference_floor, min_lifetime=min_lifetime)
    save_json(
        candidate_dir / "candidate_summary.json",
        {
            "candidate_seeds": [int(seed) for seed in candidate_seeds],
            "genome": asdict(normalize_genome(genome)),
            "fitness": score.fitness,
            "fitness_components": score.components,
            "metrics": {key: _json_ready(value) for key, value in score.metrics.items()},
            "per_seed_metrics": [{key: _json_ready(value) for key, value in seed_metrics.items()} for seed_metrics in per_seed_metrics],
        },
    )
    return score


def _select_parents(
    ranked_population: Sequence[Tuple[CandidateGenome, CandidateScore]],
    rng: np.random.RandomState,
) -> Tuple[CandidateGenome, CandidateGenome]:
    pool_size = max(2, min(len(ranked_population), 4))
    indices = rng.choice(len(ranked_population), size=pool_size, replace=False)
    pool = sorted((ranked_population[int(idx)] for idx in indices), key=lambda item: item[1].fitness, reverse=True)
    return pool[0][0], pool[1][0]


def run_ga_search(
    base_config: Dict[str, Any],
    output_dir: Path,
    population_size: int,
    generations: int,
    elite_count: int,
    mutation_rate: float,
    search_seed: int,
    candidate_seeds: Sequence[int],
    eval_episodes: int,
    reference_floor: Optional[float],
    min_lifetime: float,
    train_total_updates: Optional[int],
    train_episodes_per_update: Optional[int],
    warmstart_epochs: Optional[int],
    warmstart_episodes: Optional[int],
) -> pd.DataFrame:
    if population_size < 2:
        raise ValueError("population_size must be at least 2.")
    if elite_count < 1 or elite_count >= population_size:
        raise ValueError("elite_count must be in [1, population_size - 1].")

    rng = np.random.RandomState(search_seed)
    base_genome = genome_from_config(base_config)
    population: List[CandidateGenome] = [base_genome]
    while len(population) < population_size:
        population.append(random_genome(rng))

    cache: Dict[str, CandidateScore] = {}
    history_rows: List[Dict[str, Any]] = []
    best_payload: Optional[Dict[str, Any]] = None

    for generation_idx in range(generations):
        generation_dir = ensure_dir(output_dir / f"generation_{generation_idx:03d}")
        ranked_population: List[Tuple[CandidateGenome, CandidateScore]] = []
        for candidate_idx, genome in enumerate(population):
            key = genome_key(genome)
            candidate_name = f"candidate_{candidate_idx:03d}"
            candidate_dir = generation_dir / candidate_name
            if key not in cache:
                cache[key] = evaluate_candidate(
                    base_config=base_config,
                    genome=genome,
                    candidate_seeds=candidate_seeds,
                    eval_episodes=eval_episodes,
                    candidate_dir=candidate_dir,
                    reference_floor=reference_floor,
                    min_lifetime=min_lifetime,
                    train_total_updates=train_total_updates,
                    train_episodes_per_update=train_episodes_per_update,
                    warmstart_epochs=warmstart_epochs,
                    warmstart_episodes=warmstart_episodes,
                )
            score = cache[key]
            row = {
                "generation": generation_idx,
                "candidate_index": candidate_idx,
                "candidate_name": candidate_name,
                "candidate_seeds": ",".join(str(seed) for seed in candidate_seeds),
                "fitness": score.fitness,
                **score.components,
                **{f"gene_{gene}": value for gene, value in asdict(normalize_genome(genome)).items()},
            }
            history_rows.append(row)
            ranked_population.append((genome, score))

            if best_payload is None or score.fitness > float(best_payload["fitness"]):
                best_payload = {
                    "generation": generation_idx,
                    "candidate_index": candidate_idx,
                    "candidate_seeds": [int(seed) for seed in candidate_seeds],
                    "fitness": score.fitness,
                    "genome": asdict(normalize_genome(genome)),
                    "fitness_components": score.components,
                    "metrics": score.metrics,
                }

        ranked_population.sort(key=lambda item: item[1].fitness, reverse=True)
        elites = [item[0] for item in ranked_population[:elite_count]]
        next_population = list(elites)
        while len(next_population) < population_size:
            parent_a, parent_b = _select_parents(ranked_population, rng=rng)
            child = crossover_genomes(parent_a=parent_a, parent_b=parent_b, rng=rng)
            child = mutate_genome(genome=child, rng=rng, mutation_rate=mutation_rate)
            next_population.append(child)
        population = next_population

    history_df = pd.DataFrame(history_rows).sort_values(["fitness", "generation"], ascending=[False, True])
    history_df.to_csv(output_dir / "ga_history.csv", index=False)
    if best_payload is not None:
        save_json(output_dir / "best_candidate.json", best_payload)
    return history_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a bounded genetic search over architecture candidates.")
    parser.add_argument("--base-config", required=True, help="Path to the shared_regen base config to mutate.")
    parser.add_argument("--output-dir", required=True, help="Directory to write GA artifacts.")
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.35)
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--candidate-seed", type=int, default=2)
    parser.add_argument(
        "--candidate-seeds",
        help="Optional comma-separated training/eval seeds. Overrides --candidate-seed.",
    )
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--reference-floor-coupling", type=float, default=None)
    parser.add_argument("--reference-floor-csv", help="Optional path to a coupling_summary.csv row for the floor.")
    parser.add_argument("--min-lifetime", type=float, default=100.0)
    parser.add_argument("--train-total-updates", type=int, default=None)
    parser.add_argument("--train-episodes-per-update", type=int, default=None)
    parser.add_argument("--warmstart-epochs", type=int, default=None)
    parser.add_argument("--warmstart-episodes", type=int, default=None)
    args = parser.parse_args()

    base_config = load_config(args.base_config)
    output_dir = ensure_dir(args.output_dir)
    reference_floor = _load_reference_floor(
        path=Path(args.reference_floor_csv) if args.reference_floor_csv else None,
        fallback_value=args.reference_floor_coupling,
    )
    if args.candidate_seeds:
        candidate_seeds = [int(token.strip()) for token in args.candidate_seeds.split(",") if token.strip()]
    else:
        candidate_seeds = [int(args.candidate_seed)]

    history_df = run_ga_search(
        base_config=base_config,
        output_dir=output_dir,
        population_size=int(args.population_size),
        generations=int(args.generations),
        elite_count=int(args.elite_count),
        mutation_rate=float(args.mutation_rate),
        search_seed=int(args.search_seed),
        candidate_seeds=candidate_seeds,
        eval_episodes=int(args.eval_episodes),
        reference_floor=reference_floor,
        min_lifetime=float(args.min_lifetime),
        train_total_updates=args.train_total_updates,
        train_episodes_per_update=args.train_episodes_per_update,
        warmstart_epochs=args.warmstart_epochs,
        warmstart_episodes=args.warmstart_episodes,
    )
    print(history_df.head(min(10, len(history_df))).to_string(index=False))


if __name__ == "__main__":
    main()
