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
from analysis.search_architectures_ga import (
    CandidateScore,
    _aggregate_metrics,
    _deep_copy_config,
    _json_ready,
    score_candidate_metrics,
)
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config, save_json
from train.evaluate import run_evaluation, write_csv


@dataclass(frozen=True)
class EcologyGenome:
    grid_size: int
    food_density: float
    food_patch_count: int
    food_patch_radius: int
    food_patch_boost: float
    food_patch_background_scale: float
    regen_base: int
    shared_regen_gamma: float
    shared_regen_local_radius: int
    shared_regen_spillover_count: int
    shared_regen_spillover_radius: int
    shared_regen_spillover_threshold: float
    shared_regen_patch_debt_increment: float
    shared_regen_patch_debt_decay: float
    shared_regen_patch_debt_delay_scale: float
    shared_regen_patch_capacity_scale: float
    shared_regen_patch_min_capacity_fraction: float
    consumption_window: int


SEARCH_SPACE: Dict[str, Tuple[Any, ...]] = {
    "grid_size": (6, 8),
    "food_density": (0.06, 0.08, 0.1),
    "food_patch_count": (1, 2, 3),
    "food_patch_radius": (1, 2),
    "food_patch_boost": (8.0, 10.0, 12.0),
    "food_patch_background_scale": (0.0, 0.05, 0.1),
    "regen_base": (6, 8, 10),
    "shared_regen_gamma": (3.0, 4.0, 5.0, 6.0),
    "shared_regen_local_radius": (1, 2),
    "shared_regen_spillover_count": (0, 1, 2),
    "shared_regen_spillover_radius": (0, 1, 2),
    "shared_regen_spillover_threshold": (0.0, 0.1, 0.2),
    "shared_regen_patch_debt_increment": (0.2, 0.35, 0.5),
    "shared_regen_patch_debt_decay": (0.03, 0.05, 0.08),
    "shared_regen_patch_debt_delay_scale": (0.25, 0.35, 0.5),
    "shared_regen_patch_capacity_scale": (0.1, 0.2, 0.3),
    "shared_regen_patch_min_capacity_fraction": (0.3, 0.4, 0.5),
    "consumption_window": (15, 25, 35),
}


def _load_reference_floor(paths: Sequence[Path], fallback_value: Optional[float]) -> Optional[float]:
    if not paths:
        return fallback_value
    values: List[float] = []
    for path in paths:
        frame = pd.read_csv(path)
        if frame.empty or "C_policy_alive" not in frame.columns:
            raise ValueError(f"Reference floor file {path} is missing `C_policy_alive`.")
        values.append(float(frame.iloc[0]["C_policy_alive"]))
    return float(np.mean(values))


def normalize_genome(genome: EcologyGenome) -> EcologyGenome:
    values = asdict(genome)
    if values["shared_regen_spillover_count"] <= 0:
        values["shared_regen_spillover_radius"] = 0
        values["shared_regen_spillover_threshold"] = 0.0
    elif values["shared_regen_spillover_radius"] <= 0:
        values["shared_regen_spillover_radius"] = 1
    if values["food_patch_count"] <= 1 and values["food_patch_radius"] > 1:
        values["food_patch_radius"] = 1
    if values["food_patch_background_scale"] == 0.0 and values["food_density"] > 0.08:
        values["food_density"] = 0.08
    if values["shared_regen_patch_capacity_scale"] <= 0.0:
        values["shared_regen_patch_min_capacity_fraction"] = 0.5
    return EcologyGenome(**values)


def genome_from_config(config: Dict[str, Any]) -> EcologyGenome:
    env_cfg = config["env"]
    return normalize_genome(
        EcologyGenome(
            grid_size=int(env_cfg.get("grid_size", 6)),
            food_density=float(env_cfg.get("food_density", 0.08)),
            food_patch_count=int(env_cfg.get("food_patch_count", 2)),
            food_patch_radius=int(env_cfg.get("food_patch_radius", 1)),
            food_patch_boost=float(env_cfg.get("food_patch_boost", 10.0)),
            food_patch_background_scale=float(env_cfg.get("food_patch_background_scale", 0.0)),
            regen_base=int(env_cfg.get("regen_base", 8)),
            shared_regen_gamma=float(env_cfg.get("shared_regen_gamma", 4.0)),
            shared_regen_local_radius=int(env_cfg.get("shared_regen_local_radius", 1)),
            shared_regen_spillover_count=int(env_cfg.get("shared_regen_spillover_count", 0)),
            shared_regen_spillover_radius=int(env_cfg.get("shared_regen_spillover_radius", 0)),
            shared_regen_spillover_threshold=float(env_cfg.get("shared_regen_spillover_threshold", 0.0)),
            shared_regen_patch_debt_increment=float(env_cfg.get("shared_regen_patch_debt_increment", 0.35)),
            shared_regen_patch_debt_decay=float(env_cfg.get("shared_regen_patch_debt_decay", 0.05)),
            shared_regen_patch_debt_delay_scale=float(env_cfg.get("shared_regen_patch_debt_delay_scale", 0.35)),
            shared_regen_patch_capacity_scale=float(env_cfg.get("shared_regen_patch_capacity_scale", 0.2)),
            shared_regen_patch_min_capacity_fraction=float(
                env_cfg.get("shared_regen_patch_min_capacity_fraction", 0.4)
            ),
            consumption_window=int(env_cfg.get("consumption_window", 25)),
        )
    )


def random_genome(rng: np.random.RandomState) -> EcologyGenome:
    values = {key: SEARCH_SPACE[key][int(rng.randint(len(SEARCH_SPACE[key])))] for key in SEARCH_SPACE}
    return normalize_genome(EcologyGenome(**values))


def genome_key(genome: EcologyGenome) -> str:
    return json.dumps(asdict(normalize_genome(genome)), sort_keys=True)


def crossover_genomes(parent_a: EcologyGenome, parent_b: EcologyGenome, rng: np.random.RandomState) -> EcologyGenome:
    values: Dict[str, Any] = {}
    for key in asdict(parent_a):
        values[key] = getattr(parent_a, key) if rng.rand() < 0.5 else getattr(parent_b, key)
    return normalize_genome(EcologyGenome(**values))


def mutate_genome(genome: EcologyGenome, rng: np.random.RandomState, mutation_rate: float) -> EcologyGenome:
    values = asdict(genome)
    for key, options in SEARCH_SPACE.items():
        if rng.rand() < mutation_rate:
            current = values[key]
            candidates = [option for option in options if option != current]
            if candidates:
                values[key] = candidates[int(rng.randint(len(candidates)))]
    return normalize_genome(EcologyGenome(**values))


def apply_genome_to_config(base_config: Dict[str, Any], genome: EcologyGenome) -> Dict[str, Any]:
    config = _deep_copy_config(base_config)
    env_cfg = config.setdefault("env", {})
    evaluation_cfg = config.setdefault("evaluation", {})
    normalized = normalize_genome(genome)
    for key, value in asdict(normalized).items():
        env_cfg[key] = value
    env_cfg["condition"] = "shared_regen"
    env_cfg["shared_regen_scope"] = "patch"
    evaluation_cfg["mode"] = "stochastic_sample"
    return config


def evaluate_candidate(
    base_config: Dict[str, Any],
    genome: EcologyGenome,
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
    config = apply_genome_to_config(base_config=base_config, genome=genome)
    if train_total_updates is not None:
        config["train"]["total_updates"] = int(train_total_updates)
    if train_episodes_per_update is not None:
        config["train"]["episodes_per_update"] = int(train_episodes_per_update)
    if warmstart_epochs is not None:
        config["train"]["warmstart_epochs"] = int(warmstart_epochs)
    if warmstart_episodes is not None:
        config["train"]["warmstart_episodes"] = int(warmstart_episodes)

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
            rng=np.random.RandomState(int(candidate_seed) + 91_000),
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
    ranked_population: Sequence[Tuple[EcologyGenome, CandidateScore]],
    rng: np.random.RandomState,
) -> Tuple[EcologyGenome, EcologyGenome]:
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
    population: List[EcologyGenome] = [base_genome]
    while len(population) < population_size:
        population.append(random_genome(rng))

    cache: Dict[str, CandidateScore] = {}
    history_rows: List[Dict[str, Any]] = []
    best_payload: Optional[Dict[str, Any]] = None

    for generation_idx in range(generations):
        generation_dir = ensure_dir(output_dir / f"generation_{generation_idx:03d}")
        ranked_population: List[Tuple[EcologyGenome, CandidateScore]] = []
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
    parser = argparse.ArgumentParser(description="Run a bounded genetic search over ecology candidates.")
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
    parser.add_argument(
        "--reference-floor-csvs",
        help="Optional comma-separated paths to floor coupling_summary.csv rows. Mean C_policy_alive is used.",
    )
    parser.add_argument("--min-lifetime", type=float, default=100.0)
    parser.add_argument("--train-total-updates", type=int, default=None)
    parser.add_argument("--train-episodes-per-update", type=int, default=None)
    parser.add_argument("--warmstart-epochs", type=int, default=None)
    parser.add_argument("--warmstart-episodes", type=int, default=None)
    args = parser.parse_args()

    base_config = load_config(args.base_config)
    output_dir = ensure_dir(args.output_dir)
    reference_paths = []
    if args.reference_floor_csvs:
        reference_paths = [Path(token.strip()) for token in args.reference_floor_csvs.split(",") if token.strip()]
    reference_floor = _load_reference_floor(reference_paths, fallback_value=args.reference_floor_coupling)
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
