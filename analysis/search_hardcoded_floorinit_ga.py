from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import train_one_run
from analysis.search_hardcoded_seed04_margin import compact_policy_coupling
from train.common import ensure_dir, load_config, save_json


@dataclass(frozen=True)
class FloorInitGenome:
    alpha: float
    total_updates: int
    learning_rate: float
    entropy_coef: float
    share_credit_aux_coef: float
    share_credit_stride: int
    share_credit_margin: float
    share_credit_mode: str
    share_credit_positive_only: bool
    share_credit_update_epochs: int
    share_credit_update_learning_rate: float


SEARCH_SPACE: Dict[str, Sequence[object]] = {
    "alpha": (12.0, 13.0, 14.0, 16.0),
    "total_updates": (8, 12, 16, 24),
    "learning_rate": (0.0001, 0.0002, 0.0003),
    "entropy_coef": (0.002, 0.003, 0.004),
    "share_credit_aux_coef": (0.0, 0.5, 1.0, 2.5),
    "share_credit_stride": (1, 2),
    "share_credit_margin": (0.0, 0.02),
    "share_credit_mode": ("rollout_future_own_value_delta", "hybrid_future_partner_delta"),
    "share_credit_positive_only": (False, True),
    "share_credit_update_epochs": (0, 2, 4, 8),
    "share_credit_update_learning_rate": (0.005, 0.01, 0.02),
}


def _deep_copy_config(config: Mapping[str, object]) -> Dict[str, object]:
    return json.loads(json.dumps(config))


def normalize_genome(genome: FloorInitGenome) -> FloorInitGenome:
    values = asdict(genome)
    if values["share_credit_update_epochs"] == 0:
        values["share_credit_aux_coef"] = 0.0
        values["share_credit_stride"] = 0
        values["share_credit_margin"] = 0.0
    if values["share_credit_mode"] == "rollout_future_own_value_delta":
        values["share_credit_positive_only"] = True
    return FloorInitGenome(**values)


def genome_key(genome: FloorInitGenome) -> str:
    return json.dumps(asdict(normalize_genome(genome)), sort_keys=True)


def genome_from_config(config: Mapping[str, object]) -> FloorInitGenome:
    train_cfg = config["train"]
    env_cfg = config["env"]
    return normalize_genome(
        FloorInitGenome(
            alpha=float(env_cfg["alpha"]),
            total_updates=int(train_cfg["total_updates"]),
            learning_rate=float(train_cfg["learning_rate"]),
            entropy_coef=float(train_cfg["entropy_coef"]),
            share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
            share_credit_stride=int(train_cfg.get("share_credit_stride", 0)),
            share_credit_margin=float(train_cfg.get("share_credit_margin", 0.0)),
            share_credit_mode=str(train_cfg.get("share_credit_mode", "rollout_future_own_value_delta")),
            share_credit_positive_only=bool(train_cfg.get("share_credit_positive_only", True)),
            share_credit_update_epochs=int(train_cfg.get("share_credit_update_epochs", 0)),
            share_credit_update_learning_rate=float(train_cfg.get("share_credit_update_learning_rate", train_cfg["learning_rate"])),
        )
    )


def random_genome(rng: np.random.RandomState) -> FloorInitGenome:
    values = {key: SEARCH_SPACE[key][int(rng.randint(len(SEARCH_SPACE[key])))] for key in SEARCH_SPACE}
    return normalize_genome(FloorInitGenome(**values))


def mutate_genome(genome: FloorInitGenome, rng: np.random.RandomState, mutation_rate: float) -> FloorInitGenome:
    values = asdict(genome)
    for key, options in SEARCH_SPACE.items():
        if rng.rand() < mutation_rate:
            current = values[key]
            candidates = [option for option in options if option != current]
            if candidates:
                values[key] = candidates[int(rng.randint(len(candidates)))]
    return normalize_genome(FloorInitGenome(**values))


def crossover_genomes(parent_a: FloorInitGenome, parent_b: FloorInitGenome, rng: np.random.RandomState) -> FloorInitGenome:
    values = {}
    for key in asdict(parent_a):
        values[key] = getattr(parent_a, key) if rng.rand() < 0.5 else getattr(parent_b, key)
    return normalize_genome(FloorInitGenome(**values))


def apply_genome_to_config(base_config: Mapping[str, object], genome: FloorInitGenome) -> Dict[str, object]:
    config = _deep_copy_config(base_config)
    env_cfg = config.setdefault("env", {})
    train_cfg = config.setdefault("train", {})
    eval_cfg = config.setdefault("evaluation", {})
    normalized = normalize_genome(genome)
    env_cfg["alpha"] = float(normalized.alpha)
    train_cfg["total_updates"] = int(normalized.total_updates)
    train_cfg["learning_rate"] = float(normalized.learning_rate)
    train_cfg["entropy_coef"] = float(normalized.entropy_coef)
    train_cfg["share_credit_aux_coef"] = float(normalized.share_credit_aux_coef)
    train_cfg["share_credit_stride"] = int(normalized.share_credit_stride)
    train_cfg["share_credit_margin"] = float(normalized.share_credit_margin)
    train_cfg["share_credit_mode"] = str(normalized.share_credit_mode)
    train_cfg["share_credit_positive_only"] = bool(normalized.share_credit_positive_only)
    train_cfg["share_credit_update_epochs"] = int(normalized.share_credit_update_epochs)
    train_cfg["share_credit_update_learning_rate"] = float(normalized.share_credit_update_learning_rate)
    eval_cfg["mode"] = "stochastic_sample"
    return config


def score_metrics(metrics_by_seed: Mapping[int, Mapping[str, float]], shared_targets: Mapping[int, float]) -> Dict[str, float]:
    margins = {int(seed): float(metrics_by_seed[int(seed)]["C_policy_alive"]) - float(shared_targets[int(seed)]) for seed in shared_targets}
    min_margin = min(margins.values())
    mean_margin = float(np.mean(list(margins.values())))
    min_lifetime = min(float(metrics_by_seed[int(seed)]["lifetime_sampled"]) for seed in shared_targets)
    mean_interacting = float(np.mean([float(metrics_by_seed[int(seed)]["C_policy_interacting_alive"]) for seed in shared_targets]))
    fitness = min_margin + 0.25 * mean_margin + 0.05 * mean_interacting
    if min_lifetime < 120.0:
        fitness -= 0.0025 * (120.0 - min_lifetime)
    result = {
        "fitness": float(fitness),
        "min_margin": float(min_margin),
        "mean_margin": float(mean_margin),
        "min_lifetime": float(min_lifetime),
        "mean_interacting": float(mean_interacting),
    }
    for seed, margin in sorted(margins.items()):
        result[f"seed{int(seed)}_margin"] = float(margin)
    return result


def evaluate_genome(
    base_config: Mapping[str, object],
    genome: FloorInitGenome,
    candidate_seeds: Sequence[int],
    shared_targets: Mapping[int, float],
    eval_episodes: int,
) -> Dict[str, object]:
    config = apply_genome_to_config(base_config, genome)
    per_seed_metrics: Dict[int, Dict[str, float]] = {}
    with tempfile.TemporaryDirectory(prefix="floorinit_ga_", dir=tempfile.gettempdir()) as tmpdir:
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
                rng=np.random.RandomState(int(seed) + 98_000),
            )
            metrics["seed"] = int(seed)
            per_seed_metrics[int(seed)] = metrics
    score = score_metrics(metrics_by_seed=per_seed_metrics, shared_targets=shared_targets)
    return {
        "genome": asdict(normalize_genome(genome)),
        "score": score,
        "per_seed_metrics": {str(seed): metrics for seed, metrics in per_seed_metrics.items()},
    }


def load_shared_targets(paths: Sequence[str]) -> Dict[int, float]:
    targets: Dict[int, float] = {}
    for path in paths:
        frame = pd.read_csv(path)
        seed = int(frame.iloc[0]["seed"])
        targets[seed] = float(frame.iloc[0]["C_policy_alive"])
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="GA search over floor-initialized hardcoded ceiling fine-tunes.")
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--shared-csv", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate-seeds", default="0,3,4")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.35)
    parser.add_argument("--search-seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.RandomState(int(args.search_seed))
    base_config = load_config(args.base_config)
    base_genome = genome_from_config(base_config)
    shared_targets = load_shared_targets(args.shared_csv)
    candidate_seeds = [int(token.strip()) for token in args.candidate_seeds.split(",") if token.strip()]
    output_dir = ensure_dir(args.output_dir)

    population: List[FloorInitGenome] = [base_genome]
    seen = {genome_key(base_genome)}
    while len(population) < int(args.population_size):
        candidate = random_genome(rng)
        key = genome_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        population.append(candidate)

    history_rows: List[Dict[str, object]] = []
    best_result: Dict[str, object] | None = None

    for generation in range(int(args.generations)):
        generation_results = []
        for index, genome in enumerate(population):
            result = evaluate_genome(
                base_config=base_config,
                genome=genome,
                candidate_seeds=candidate_seeds,
                shared_targets=shared_targets,
                eval_episodes=int(args.eval_episodes),
            )
            result["generation"] = generation
            result["candidate_index"] = index
            generation_results.append(result)
            save_json(output_dir / f"generation_{generation:03d}_candidate_{index:03d}.json", result)
            row = {"generation": generation, "candidate_index": index}
            row.update({**result["genome"], **result["score"]})
            history_rows.append(row)
            if best_result is None or float(result["score"]["fitness"]) > float(best_result["score"]["fitness"]):
                best_result = result

        generation_results.sort(key=lambda item: float(item["score"]["fitness"]), reverse=True)
        elites = [normalize_genome(FloorInitGenome(**item["genome"])) for item in generation_results[: int(args.elite_count)]]
        next_population = elites.copy()
        while len(next_population) < int(args.population_size):
            if len(elites) == 1:
                child = mutate_genome(elites[0], rng, mutation_rate=float(args.mutation_rate))
            else:
                parents = rng.choice(elites, size=2, replace=True)
                child = mutate_genome(crossover_genomes(parents[0], parents[1], rng), rng, mutation_rate=float(args.mutation_rate))
            next_population.append(child)
        population = next_population[: int(args.population_size)]

    history_df = pd.DataFrame(history_rows).sort_values(["fitness", "min_margin"], ascending=[False, False])
    history_df.to_csv(output_dir / "ga_history.csv", index=False)
    if best_result is not None:
        save_json(output_dir / "best_candidate.json", best_result)
    print(history_df.to_string(index=False))


if __name__ == "__main__":
    main()
