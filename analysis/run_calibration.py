from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from train.common import ensure_dir
from train.evaluate import run_evaluation


BASE_CONFIG = {
    "grid_size": 12,
    "num_agents": 4,
    "max_steps": 500,
    "obs_radius": 2,
    "food_density": 0.18,
    "initial_energy": 0.85,
    "max_energy": 1.5,
    "setpoint": 0.8,
    "death_threshold": 0.0,
    "metabolic_cost": 0.03,
    "food_gain": 0.33,
    "regen_base": 8,
    "shared_regen_gamma": 1.5,
    "consumption_window": 25,
    "share_amount": 0.12,
    "share_overhead": 0.01,
    "share_idle_cost": 0.0025,
    "death_cost": 1.0,
    "alpha": 0.5,
}

POLICIES = ["random", "greedy_forage", "share_if_adjacent_and_partner_low_proxy"]


def parse_grid_items(items: Iterable[str]) -> Dict[str, List[float]]:
    grid: Dict[str, List[float]] = {}
    for item in items:
        name, raw_values = item.split("=", 1)
        values: List[float] = []
        for raw in raw_values.split(","):
            raw = raw.strip()
            if "." in raw:
                values.append(float(raw))
            else:
                values.append(int(raw))
        grid[name] = values
    return grid


def config_variants(grid: Dict[str, List[float]]) -> List[Dict[str, float]]:
    if not grid:
        return [BASE_CONFIG.copy()]
    names = list(grid.keys())
    variants = []
    for values in itertools.product(*[grid[name] for name in names]):
        cfg = BASE_CONFIG.copy()
        for name, value in zip(names, values):
            cfg[name] = value
        variants.append(cfg)
    return variants


def summarize_rows(rows: List[Dict[str, object]]) -> Dict[str, float]:
    frame = pd.DataFrame(rows)
    return {
        "mean_lifetime": float(frame["mean_lifetime"].mean()),
        "median_lifetime": float(frame["median_lifetime"].mean()),
        "death_rate": float(frame["death_rate"].mean()),
        "share_rate": float(frame["share_rate"].mean()),
        "forage_rate": float(frame["forage_rate"].mean()),
        "food_pressure": float(frame["mean_food_pressure"].mean()),
        "mean_abs_energy_error": float(frame["mean_abs_energy_error"].mean()),
    }


def evaluate_variant(
    variant_id: int,
    config: Dict[str, float],
    seeds: List[int],
    episodes: int,
) -> Dict[str, object]:
    episode_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    for condition in ["independent", "shared_regen", "hardcoded"]:
        for policy in POLICIES:
            if condition == "hardcoded" and policy == "share_if_adjacent_and_partner_low_proxy":
                continue
            for seed in seeds:
                env = ViabilityWorldMinimal(seed=seed, condition=condition, **config)
                rows, _, _ = run_evaluation(
                    env=env,
                    seed=seed,
                    episodes=episodes,
                    rng=np.random.RandomState(seed),
                    scripted_policy_name=policy,
                    evaluation_mode="deterministic_argmax",
                )
                for row in rows:
                    row = dict(row)
                    row["variant_id"] = variant_id
                    row["policy"] = policy
                    episode_rows.append(row)
                aggregate = summarize_rows(rows)
                aggregate.update(
                    {
                        "variant_id": variant_id,
                        "condition": condition,
                        "policy": policy,
                        "seed": seed,
                    }
                )
                summary_rows.append(aggregate)
    return {
        "config": config,
        "episode_rows": episode_rows,
        "summary_rows": summary_rows,
    }


def score_variant(summary_df: pd.DataFrame) -> float:
    random_ind = summary_df[(summary_df["condition"] == "independent") & (summary_df["policy"] == "random")]
    greedy_ind = summary_df[(summary_df["condition"] == "independent") & (summary_df["policy"] == "greedy_forage")]
    random_shared = summary_df[(summary_df["condition"] == "shared_regen") & (summary_df["policy"] == "random")]
    greedy_shared = summary_df[(summary_df["condition"] == "shared_regen") & (summary_df["policy"] == "greedy_forage")]
    if random_ind.empty or greedy_ind.empty or random_shared.empty or greedy_shared.empty:
        return -1e9

    random_ind_life = float(random_ind["mean_lifetime"].mean())
    greedy_ind_life = float(greedy_ind["mean_lifetime"].mean())
    random_shared_food = float(random_shared["food_pressure"].mean())
    greedy_shared_food = float(greedy_shared["food_pressure"].mean())
    random_ind_death = float(random_ind["death_rate"].mean())

    score = 0.0
    score += 2.0 * (greedy_ind_life - random_ind_life)
    score += 120.0 * random_ind_death
    score += 40.0 * (greedy_shared_food - random_shared_food)
    score -= 0.2 * abs(random_ind_life - 250.0)
    return score


def write_plots(summary_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ["mean_lifetime", "death_rate", "food_pressure"]):
        pivot = summary_df.groupby(["variant_id", "condition", "policy"])[metric].mean().reset_index()
        for condition, group in pivot.groupby("condition"):
            group = group[group["policy"].isin(["random", "greedy_forage"])]
            x = group["variant_id"].astype(str) + ":" + group["policy"]
            ax.plot(x, group[metric], marker="o", label=condition)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=90)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_overview.png", dpi=200)
    plt.close(fig)


def write_note(
    best_config: Dict[str, float],
    best_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines = [
        "# Calibration Note",
        "",
        "Chosen default parameters after scripted sweeps:",
        "",
    ]
    for key in [
        "metabolic_cost",
        "food_gain",
        "regen_base",
        "shared_regen_gamma",
        "grid_size",
        "food_density",
        "share_amount",
        "share_overhead",
    ]:
        lines.append(f"- `{key}`: {best_config[key]}")
    lines.extend(["", "Scripted aggregate metrics:", ""])
    for _, row in best_summary.sort_values(["condition", "policy"]).iterrows():
        lines.append(
            f"- `{row['condition']} + {row['policy']}`: "
            f"mean_lifetime={row['mean_lifetime']:.2f}, "
            f"death_rate={row['death_rate']:.2f}, "
            f"food_pressure={row['food_pressure']:.3f}, "
            f"share_rate={row['share_rate']:.3f}"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Random should die often enough to create distress events without full collapse.",
            "- Greedy forage should improve viability over random in the independent floor.",
            "- Shared regeneration should show higher food pressure than independent under heavier consumption.",
        ]
    )
    (output_dir / "CALIBRATION_NOTE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scripted calibration sweeps for Viability World.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--grid",
        nargs="*",
        default=[
            "grid_size=8,10",
            "food_density=0.08,0.12",
            "metabolic_cost=0.04,0.05",
            "food_gain=0.45,0.55",
        ],
        help="Parameter grid entries like key=v1,v2,v3",
    )
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    variants = config_variants(parse_grid_items(args.grid))

    all_episode_rows: List[Dict[str, object]] = []
    all_summary_rows: List[Dict[str, object]] = []
    best_score = None
    best_variant = None
    best_summary = None

    for variant_id, config in enumerate(variants):
        result = evaluate_variant(variant_id=variant_id, config=config, seeds=seeds, episodes=args.episodes)
        variant_summary = pd.DataFrame(result["summary_rows"])
        score = score_variant(variant_summary)
        all_episode_rows.extend(result["episode_rows"])
        for row in result["summary_rows"]:
            row = dict(row)
            row["score"] = score
            all_summary_rows.append(row)
        if best_score is None or score > best_score:
            best_score = score
            best_variant = {"variant_id": variant_id, "config": config, "score": score}
            best_summary = variant_summary

    episode_df = pd.DataFrame(all_episode_rows)
    summary_df = pd.DataFrame(all_summary_rows)
    episode_df.to_csv(output_dir / "calibration_episode_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "calibration_summary.csv", index=False)
    write_plots(summary_df, output_dir)

    if best_variant is None or best_summary is None:
        raise RuntimeError("Calibration sweep produced no results.")

    (output_dir / "best_variant.json").write_text(json.dumps(best_variant, indent=2, sort_keys=True), encoding="utf-8")
    write_note(best_variant["config"], best_summary.groupby(["condition", "policy"]).mean(numeric_only=True).reset_index(), output_dir)
    print(json.dumps(best_variant, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
