from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.coupling import jsd


ACTION_NAMES = ["move_N", "move_E", "move_S", "move_W", "forage", "share", "wait"]
ACTION_GROUPS = {
    "move": ["move_N", "move_E", "move_S", "move_W"],
    "forage": ["forage"],
    "share": ["share"],
    "wait": ["wait"],
}
CONDITIONS = ("independent", "shared_regen", "hardcoded")


def _prob_sum_cols(action_space_n: int = 7) -> List[str]:
    return [f"pi_i_{idx}_sum" for idx in range(action_space_n)]


def _coupling_from_bins(
    bins: pd.DataFrame,
    action_space_n: int = 7,
    laplace_alpha: float = 0.01,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    prob_cols = _prob_sum_cols(action_space_n)
    for (condition, seed), condition_df in bins.groupby(["condition", "seed"], sort=False):
        pair_scores: List[float] = []
        for _, pair_df in condition_df.groupby(["agent_i", "agent_j"], sort=False):
            distressed = pair_df[pair_df["category"] == "distressed"]
            setpoint = pair_df[pair_df["category"] == "setpoint"]
            if distressed.empty or setpoint.empty:
                continue
            distressed_count = float(distressed["row_count"].sum())
            setpoint_count = float(setpoint["row_count"].sum())
            if distressed_count <= 0.0 or setpoint_count <= 0.0:
                continue
            distressed_probs = distressed[prob_cols].sum(axis=0).to_numpy(dtype=float) / distressed_count
            setpoint_probs = setpoint[prob_cols].sum(axis=0).to_numpy(dtype=float) / setpoint_count
            pair_scores.append(jsd(distressed_probs + laplace_alpha, setpoint_probs + laplace_alpha))
        rows.append(
            {
                "condition": str(condition),
                "seed": int(seed),
                "C_policy_alive": float(np.mean(pair_scores)) if pair_scores else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["condition", "seed"]).reset_index(drop=True)


def _action_summary(bins: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float | str]] = []
    prob_cols = _prob_sum_cols(len(ACTION_NAMES))
    for condition, condition_df in bins.groupby("condition", sort=False):
        row: Dict[str, float | str] = {"condition": str(condition)}
        for category in ("distressed", "setpoint"):
            subset = condition_df[condition_df["category"] == category]
            count = float(subset["row_count"].sum())
            if count <= 0.0:
                probs = np.full(len(ACTION_NAMES), np.nan, dtype=float)
            else:
                probs = subset[prob_cols].sum(axis=0).to_numpy(dtype=float) / count
            for action_name, probability in zip(ACTION_NAMES, probs):
                row[f"{category}_{action_name}"] = float(probability)
        for action_name in ACTION_NAMES:
            row[f"delta_{action_name}"] = float(row[f"distressed_{action_name}"] - row[f"setpoint_{action_name}"])
        for group_name, action_names in ACTION_GROUPS.items():
            row[f"distressed_{group_name}"] = float(sum(float(row[f"distressed_{name}"]) for name in action_names))
            row[f"setpoint_{group_name}"] = float(sum(float(row[f"setpoint_{name}"]) for name in action_names))
            row[f"delta_{group_name}"] = float(row[f"distressed_{group_name}"] - row[f"setpoint_{group_name}"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("condition").reset_index(drop=True)


def _shuffle_within_ordered_pairs(
    bins: pd.DataFrame,
    rng: np.random.RandomState,
) -> pd.DataFrame:
    shuffled_pieces: List[pd.DataFrame] = []
    for _, pair_df in bins.groupby(["condition", "seed", "agent_i", "agent_j"], sort=False):
        piece = pair_df.copy()
        labels = piece["category"].to_numpy().copy()
        rng.shuffle(labels)
        piece["category"] = labels
        shuffled_pieces.append(piece)
    return pd.concat(shuffled_pieces, ignore_index=True)


def _label_shuffle_null(
    bins: pd.DataFrame,
    samples: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    condition_rows: List[Dict[str, float | int | str]] = []
    margin_rows: List[Dict[str, float | int]] = []
    for sample_idx in range(samples):
        shuffled = _shuffle_within_ordered_pairs(bins, rng)
        coupling = _coupling_from_bins(shuffled)
        for _, row in coupling.iterrows():
            condition_rows.append(
                {
                    "sample": int(sample_idx),
                    "condition": str(row["condition"]),
                    "seed": int(row["seed"]),
                    "C_policy_alive": float(row["C_policy_alive"]),
                }
            )
        pivot = coupling.pivot(index="seed", columns="condition", values="C_policy_alive")
        if {"independent", "shared_regen"}.issubset(pivot.columns):
            margin_rows.append(
                {
                    "sample": int(sample_idx),
                    "mean_shared_minus_independent": float((pivot["shared_regen"] - pivot["independent"]).mean()),
                }
            )
    return pd.DataFrame(condition_rows), pd.DataFrame(margin_rows)


def _summary_interval(values: pd.Series) -> Dict[str, float]:
    array = values.to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0}
    return {
        "mean": float(np.mean(array)),
        "ci_low": float(np.percentile(array, 2.5)),
        "ci_high": float(np.percentile(array, 97.5)),
        "n": int(array.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-level and label-shuffle diagnostics for policy coupling.")
    parser.add_argument(
        "--episode-pair-bins",
        default="runs/v0_87_train_seed01234_perseed_ceiling_bootstrap/bootstrap/episode_pair_bins.csv",
    )
    parser.add_argument("--output-dir", default="runs/v0_90_action_level_null_diagnostics")
    parser.add_argument("--shuffle-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    bins_path = Path(args.episode_pair_bins)
    if not bins_path.is_absolute():
        bins_path = PROJECT_ROOT / bins_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    bins = pd.read_csv(bins_path)
    action_summary = _action_summary(bins)
    real_coupling = _coupling_from_bins(bins)
    null_condition, null_margins = _label_shuffle_null(
        bins=bins,
        samples=int(args.shuffle_samples),
        seed=int(args.seed),
    )

    real_pivot = real_coupling.pivot(index="seed", columns="condition", values="C_policy_alive")
    real_margin = float((real_pivot["shared_regen"] - real_pivot["independent"]).mean())
    null_condition_summary = pd.DataFrame(
        [
            {"condition": str(condition), **_summary_interval(group["C_policy_alive"])}
            for condition, group in null_condition.groupby("condition", sort=True)
        ]
    )
    null_margin_summary = _summary_interval(null_margins["mean_shared_minus_independent"])

    action_summary.to_csv(output_dir / "action_level_summary.csv", index=False)
    real_coupling.to_csv(output_dir / "real_coupling_from_bins.csv", index=False)
    null_condition_summary.to_csv(output_dir / "label_shuffle_condition_summary.csv", index=False)
    null_margins.to_csv(output_dir / "label_shuffle_margin_samples.csv", index=False)
    summary = {
        "episode_pair_bins": str(bins_path),
        "shuffle_samples": int(args.shuffle_samples),
        "seed": int(args.seed),
        "real_mean_shared_minus_independent": real_margin,
        "null_mean_shared_minus_independent": null_margin_summary,
        "action_level_summary": action_summary.to_dict(orient="records"),
        "null_condition_summary": null_condition_summary.to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
