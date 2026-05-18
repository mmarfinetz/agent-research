from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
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
from analysis.search_architectures_ga import _deep_copy_config, _json_ready
from analysis.search_ecology_ga import (
    EcologyGenome,
    crossover_genomes,
    genome_from_config,
    genome_key,
    mutate_genome,
    normalize_genome,
    random_genome,
)
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config, save_json
from train.evaluate import run_evaluation, write_csv


def _load_reference_metric(paths: Sequence[Path], metric_key: str) -> Optional[float]:
    if not paths:
        return None
    values: List[float] = []
    for path in paths:
        frame = pd.read_csv(path)
        if frame.empty or metric_key not in frame.columns:
            raise ValueError(f"Reference file {path} is missing `{metric_key}`.")
        values.append(float(frame.iloc[0][metric_key]))
    return float(np.mean(values))


def apply_genome_to_condition_config(base_config: Dict[str, Any], genome: EcologyGenome, condition: str) -> Dict[str, Any]:
    config = _deep_copy_config(base_config)
    env_cfg = config.setdefault("env", {})
    evaluation_cfg = config.setdefault("evaluation", {})
    normalized = normalize_genome(genome)
    for key, value in asdict(normalized).items():
        env_cfg[key] = value
    env_cfg["condition"] = str(condition)
    env_cfg["shared_regen_scope"] = "patch"
    evaluation_cfg["mode"] = "stochastic_sample"
    return config


def _run_condition(
    *,
    base_config: Dict[str, Any],
    genome: EcologyGenome,
    condition: str,
    seed: int,
    eval_episodes: int,
    output_dir: Path,
    train_total_updates: Optional[int],
    train_episodes_per_update: Optional[int],
    warmstart_epochs: Optional[int],
    warmstart_episodes: Optional[int],
) -> Dict[str, Any]:
    config = apply_genome_to_condition_config(base_config=base_config, genome=genome, condition=condition)
    if train_total_updates is not None:
        config["train"]["total_updates"] = int(train_total_updates)
    if train_episodes_per_update is not None:
        config["train"]["episodes_per_update"] = int(train_episodes_per_update)
    if warmstart_epochs is not None:
        config["train"]["warmstart_epochs"] = int(warmstart_epochs)
    if warmstart_episodes is not None:
        config["train"]["warmstart_episodes"] = int(warmstart_episodes)
    config["seed"] = int(seed)

    result = train_one_run(config=config, seed=int(seed), output_dir=output_dir)
    policy = result["policy"]
    env = ViabilityWorldMinimal(seed=int(seed), **config["env"])
    episode_rows, pairwise_rows, summary = run_evaluation(
        env=env,
        seed=int(seed),
        episodes=int(eval_episodes),
        rng=np.random.RandomState(int(seed) + 92_000),
        policy=policy,
        evaluation_mode="stochastic_sample",
    )
    write_csv(output_dir / "episode_metrics.csv", episode_rows)
    write_csv(output_dir / "pairwise_rollouts.csv", pairwise_rows)
    save_json(output_dir / "evaluation_summary.json", summary)

    coupling_df = compute_coupling_table(
        pairwise_df=pd.DataFrame(pairwise_rows),
        episode_df=pd.DataFrame(episode_rows),
    )
    coupling_df.to_csv(output_dir / "coupling_summary.csv", index=False)
    metrics = coupling_df.iloc[0].to_dict() if not coupling_df.empty else {}
    metrics["seed"] = int(seed)
    return metrics


def _aggregate_seed_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    aggregate: Dict[str, Any] = {}
    keys = sorted({key for row in rows for key in row})
    numeric_types = (np.integer, np.floating, int, float, bool, np.bool_)
    for key in keys:
        values = [row[key] for row in rows if key in row]
        numeric_values = [float(value) for value in values if isinstance(value, numeric_types)]
        if len(numeric_values) == len(values) and numeric_values:
            aggregate[key] = float(np.mean(numeric_values))
        else:
            aggregate[key] = values[0]
    aggregate["seed_count"] = int(len(rows))
    return aggregate


def score_paired_candidate_metrics(
    *,
    shared_rows: Sequence[Dict[str, Any]],
    floor_rows: Sequence[Dict[str, Any]],
    reference_ceiling_coupling: Optional[float],
    min_shared_lifetime: float,
) -> Dict[str, Any]:
    shared_by_seed = {int(row["seed"]): row for row in shared_rows}
    floor_by_seed = {int(row["seed"]): row for row in floor_rows}
    shared_mean = _aggregate_seed_rows(shared_rows)
    floor_mean = _aggregate_seed_rows(floor_rows)

    paired_rows: List[Dict[str, Any]] = []
    for seed in sorted(set(shared_by_seed) & set(floor_by_seed)):
        shared = shared_by_seed[seed]
        floor = floor_by_seed[seed]
        gap = float(shared.get("C_policy_alive", np.nan)) - float(floor.get("C_policy_alive", np.nan))
        paired_rows.append(
            {
                "seed": int(seed),
                "shared_C_policy_alive": float(shared.get("C_policy_alive", np.nan)),
                "floor_C_policy_alive": float(floor.get("C_policy_alive", np.nan)),
                "gap_C_policy_alive": gap,
                "shared_lifetime_sampled": float(shared.get("lifetime_sampled", 0.0)),
                "floor_lifetime_sampled": float(floor.get("lifetime_sampled", 0.0)),
                "shared_share_rate_sampled": float(shared.get("share_rate_sampled", 0.0)),
                "floor_share_rate_sampled": float(floor.get("share_rate_sampled", 0.0)),
            }
        )

    gap_values = [row["gap_C_policy_alive"] for row in paired_rows]
    gap_mean = float(np.mean(gap_values)) if gap_values else float("nan")
    gap_min = float(np.min(gap_values)) if gap_values else float("nan")
    beats_fraction = float(np.mean([gap > 0.0 for gap in gap_values])) if gap_values else 0.0
    negative_gap_mass = float(sum(max(0.0, -gap) for gap in gap_values))

    shared_c_policy = float(shared_mean.get("C_policy_alive", np.nan))
    floor_c_policy = float(floor_mean.get("C_policy_alive", np.nan))
    shared_lifetime = float(shared_mean.get("lifetime_sampled", 0.0))
    shared_share_rate = float(shared_mean.get("share_rate_sampled", 0.0))
    denominator = (
        float(reference_ceiling_coupling) - floor_c_policy
        if reference_ceiling_coupling is not None and np.isfinite(floor_c_policy)
        else np.nan
    )
    gap_closed_proxy = gap_mean / denominator if np.isfinite(denominator) and denominator > 1e-6 else np.nan

    fitness = float(gap_mean if np.isfinite(gap_mean) else -1.0)
    fitness += 0.35 * float(gap_min if np.isfinite(gap_min) else -1.0)
    fitness += 0.05 * beats_fraction
    fitness += 0.15 * float(shared_c_policy if np.isfinite(shared_c_policy) else 0.0)
    if np.isfinite(gap_closed_proxy):
        fitness += 0.05 * max(0.0, min(1.0, gap_closed_proxy))
    fitness += 0.0002 * min(max(shared_lifetime, 0.0), 180.0)
    if shared_lifetime < min_shared_lifetime:
        fitness -= 0.003 * (min_shared_lifetime - shared_lifetime)
    if shared_share_rate > 0.2:
        fitness -= 0.75 * (shared_share_rate - 0.2)
    fitness -= 0.3 * negative_gap_mass

    return {
        "fitness": float(fitness),
        "gap_mean": gap_mean,
        "gap_min": gap_min,
        "beats_fraction": beats_fraction,
        "negative_gap_mass": negative_gap_mass,
        "shared_C_policy_alive": shared_c_policy,
        "floor_C_policy_alive": floor_c_policy,
        "shared_lifetime_sampled": shared_lifetime,
        "floor_lifetime_sampled": float(floor_mean.get("lifetime_sampled", 0.0)),
        "shared_share_rate_sampled": shared_share_rate,
        "floor_share_rate_sampled": float(floor_mean.get("share_rate_sampled", 0.0)),
        "reference_ceiling_C_policy_alive": float(reference_ceiling_coupling)
        if reference_ceiling_coupling is not None
        else np.nan,
        "gap_closed_proxy": float(gap_closed_proxy) if np.isfinite(gap_closed_proxy) else np.nan,
        "paired_rows": paired_rows,
        "shared_mean_metrics": shared_mean,
        "floor_mean_metrics": floor_mean,
    }


def evaluate_candidate(
    *,
    shared_base_config: Dict[str, Any],
    floor_base_config: Dict[str, Any],
    genome: EcologyGenome,
    candidate_seeds: Sequence[int],
    eval_episodes: int,
    candidate_dir: Path,
    reference_ceiling_coupling: Optional[float],
    min_shared_lifetime: float,
    train_total_updates: Optional[int],
    train_episodes_per_update: Optional[int],
    warmstart_epochs: Optional[int],
    warmstart_episodes: Optional[int],
) -> Dict[str, Any]:
    ensure_dir(candidate_dir)
    save_json(
        candidate_dir / "candidate_config.json",
        {
            "genome": asdict(normalize_genome(genome)),
            "candidate_seeds": [int(seed) for seed in candidate_seeds],
        },
    )

    shared_rows: List[Dict[str, Any]] = []
    floor_rows: List[Dict[str, Any]] = []
    for candidate_seed in candidate_seeds:
        seed_dir = ensure_dir(candidate_dir / f"seed_{int(candidate_seed)}")
        shared_rows.append(
            _run_condition(
                base_config=shared_base_config,
                genome=genome,
                condition="shared_regen",
                seed=int(candidate_seed),
                eval_episodes=eval_episodes,
                output_dir=ensure_dir(seed_dir / "shared_regen"),
                train_total_updates=train_total_updates,
                train_episodes_per_update=train_episodes_per_update,
                warmstart_epochs=warmstart_epochs,
                warmstart_episodes=warmstart_episodes,
            )
        )
        floor_rows.append(
            _run_condition(
                base_config=floor_base_config,
                genome=genome,
                condition="independent",
                seed=int(candidate_seed),
                eval_episodes=eval_episodes,
                output_dir=ensure_dir(seed_dir / "independent"),
                train_total_updates=train_total_updates,
                train_episodes_per_update=train_episodes_per_update,
                warmstart_epochs=warmstart_epochs,
                warmstart_episodes=warmstart_episodes,
            )
        )

    score = score_paired_candidate_metrics(
        shared_rows=shared_rows,
        floor_rows=floor_rows,
        reference_ceiling_coupling=reference_ceiling_coupling,
        min_shared_lifetime=min_shared_lifetime,
    )
    save_json(
        candidate_dir / "candidate_summary.json",
        {
            "candidate_seeds": [int(seed) for seed in candidate_seeds],
            "genome": asdict(normalize_genome(genome)),
            "fitness": score["fitness"],
            "metrics": {key: _json_ready(value) for key, value in score.items() if key not in {"paired_rows", "shared_mean_metrics", "floor_mean_metrics"}},
            "paired_rows": [{key: _json_ready(value) for key, value in row.items()} for row in score["paired_rows"]],
            "shared_mean_metrics": {key: _json_ready(value) for key, value in score["shared_mean_metrics"].items()},
            "floor_mean_metrics": {key: _json_ready(value) for key, value in score["floor_mean_metrics"].items()},
        },
    )
    return score


def _select_parents(
    ranked_population: Sequence[Tuple[EcologyGenome, Dict[str, Any]]],
    rng: np.random.RandomState,
) -> Tuple[EcologyGenome, EcologyGenome]:
    pool_size = max(2, min(len(ranked_population), 4))
    indices = rng.choice(len(ranked_population), size=pool_size, replace=False)
    pool = sorted((ranked_population[int(idx)] for idx in indices), key=lambda item: item[1]["fitness"], reverse=True)
    return pool[0][0], pool[1][0]


def run_ga_search(
    *,
    shared_base_config: Dict[str, Any],
    floor_base_config: Dict[str, Any],
    output_dir: Path,
    population_size: int,
    generations: int,
    elite_count: int,
    mutation_rate: float,
    search_seed: int,
    candidate_seeds: Sequence[int],
    eval_episodes: int,
    reference_ceiling_coupling: Optional[float],
    min_shared_lifetime: float,
    train_total_updates: Optional[int],
    train_episodes_per_update: Optional[int],
    warmstart_epochs: Optional[int],
    warmstart_episodes: Optional[int],
    initialize_local: bool,
) -> pd.DataFrame:
    if population_size < 2:
        raise ValueError("population_size must be at least 2.")
    if elite_count < 1 or elite_count >= population_size:
        raise ValueError("elite_count must be in [1, population_size - 1].")

    rng = np.random.RandomState(search_seed)
    base_genome = genome_from_config(shared_base_config)
    population: List[EcologyGenome] = [base_genome]
    while len(population) < population_size:
        if initialize_local:
            candidate = mutate_genome(base_genome, rng=rng, mutation_rate=mutation_rate)
        else:
            candidate = random_genome(rng)
        population.append(candidate)

    cache: Dict[str, Dict[str, Any]] = {}
    history_rows: List[Dict[str, Any]] = []
    best_payload: Optional[Dict[str, Any]] = None

    for generation_idx in range(generations):
        generation_dir = ensure_dir(output_dir / f"generation_{generation_idx:03d}")
        ranked_population: List[Tuple[EcologyGenome, Dict[str, Any]]] = []
        for candidate_idx, genome in enumerate(population):
            key = genome_key(genome)
            candidate_name = f"candidate_{candidate_idx:03d}"
            candidate_dir = generation_dir / candidate_name
            if key not in cache:
                cache[key] = evaluate_candidate(
                    shared_base_config=shared_base_config,
                    floor_base_config=floor_base_config,
                    genome=genome,
                    candidate_seeds=candidate_seeds,
                    eval_episodes=eval_episodes,
                    candidate_dir=candidate_dir,
                    reference_ceiling_coupling=reference_ceiling_coupling,
                    min_shared_lifetime=min_shared_lifetime,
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
                "fitness": score["fitness"],
                "gap_mean": score["gap_mean"],
                "gap_min": score["gap_min"],
                "beats_fraction": score["beats_fraction"],
                "negative_gap_mass": score["negative_gap_mass"],
                "shared_C_policy_alive": score["shared_C_policy_alive"],
                "floor_C_policy_alive": score["floor_C_policy_alive"],
                "shared_lifetime_sampled": score["shared_lifetime_sampled"],
                "floor_lifetime_sampled": score["floor_lifetime_sampled"],
                "shared_share_rate_sampled": score["shared_share_rate_sampled"],
                "floor_share_rate_sampled": score["floor_share_rate_sampled"],
                "gap_closed_proxy": score["gap_closed_proxy"],
                **{f"gene_{gene}": value for gene, value in asdict(normalize_genome(genome)).items()},
            }
            history_rows.append(row)
            ranked_population.append((genome, score))

            if best_payload is None or score["fitness"] > float(best_payload["fitness"]):
                best_payload = {
                    "generation": generation_idx,
                    "candidate_index": candidate_idx,
                    "candidate_seeds": [int(seed) for seed in candidate_seeds],
                    "fitness": score["fitness"],
                    "genome": asdict(normalize_genome(genome)),
                    "metrics": {key: _json_ready(value) for key, value in score.items() if key not in {"paired_rows", "shared_mean_metrics", "floor_mean_metrics"}},
                    "paired_rows": [{key: _json_ready(value) for key, value in row.items()} for row in score["paired_rows"]],
                }

        ranked_population.sort(key=lambda item: item[1]["fitness"], reverse=True)
        elites = [item[0] for item in ranked_population[:elite_count]]
        next_population = list(elites)
        while len(next_population) < population_size:
            parent_a, parent_b = _select_parents(ranked_population=ranked_population, rng=rng)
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
    parser = argparse.ArgumentParser(description="Run a paired ecology GA over matched shared/floor configs.")
    parser.add_argument("--shared-config", required=True, help="Path to the shared_regen base config to mutate.")
    parser.add_argument("--floor-config", required=True, help="Path to the independent base config to mutate.")
    parser.add_argument("--output-dir", required=True, help="Directory to write GA artifacts.")
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--candidate-seed", type=int, default=0)
    parser.add_argument("--candidate-seeds", help="Optional comma-separated training/eval seeds.")
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument(
        "--reference-ceiling-csvs",
        help="Optional comma-separated coupling_summary.csv paths for the fixed ceiling control.",
    )
    parser.add_argument("--min-shared-lifetime", type=float, default=110.0)
    parser.add_argument("--train-total-updates", type=int, default=None)
    parser.add_argument("--train-episodes-per-update", type=int, default=None)
    parser.add_argument("--warmstart-epochs", type=int, default=None)
    parser.add_argument("--warmstart-episodes", type=int, default=None)
    parser.add_argument(
        "--initialize-random",
        action="store_true",
        help="Initialize non-elite population members from the full search space instead of local mutations.",
    )
    args = parser.parse_args()

    shared_base_config = load_config(args.shared_config)
    floor_base_config = load_config(args.floor_config)
    output_dir = ensure_dir(args.output_dir)
    if args.candidate_seeds:
        candidate_seeds = [int(token.strip()) for token in args.candidate_seeds.split(",") if token.strip()]
    else:
        candidate_seeds = [int(args.candidate_seed)]

    reference_ceiling_coupling = _load_reference_metric(
        paths=[Path(token.strip()) for token in args.reference_ceiling_csvs.split(",") if token.strip()]
        if args.reference_ceiling_csvs
        else [],
        metric_key="C_policy_alive",
    )

    history_df = run_ga_search(
        shared_base_config=shared_base_config,
        floor_base_config=floor_base_config,
        output_dir=output_dir,
        population_size=int(args.population_size),
        generations=int(args.generations),
        elite_count=int(args.elite_count),
        mutation_rate=float(args.mutation_rate),
        search_seed=int(args.search_seed),
        candidate_seeds=candidate_seeds,
        eval_episodes=int(args.eval_episodes),
        reference_ceiling_coupling=reference_ceiling_coupling,
        min_shared_lifetime=float(args.min_shared_lifetime),
        train_total_updates=args.train_total_updates,
        train_episodes_per_update=args.train_episodes_per_update,
        warmstart_epochs=args.warmstart_epochs,
        warmstart_episodes=args.warmstart_episodes,
        initialize_local=not args.initialize_random,
    )
    print(history_df.head(min(10, len(history_df))).to_string(index=False))


if __name__ == "__main__":
    main()
