from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.clip(np.sum(p), 1e-8, None)
    q = q / np.clip(np.sum(q), 1e-8, None)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.clip(b[mask], 1e-8, None))))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _policy_prob_columns(df: pd.DataFrame, action_space_n: int) -> List[str]:
    columns = [f"pi_i_{idx}" for idx in range(action_space_n) if f"pi_i_{idx}" in df.columns]
    if len(columns) != action_space_n:
        raise ValueError(f"Expected {action_space_n} policy-probability columns, found {len(columns)}.")
    return columns


def _filtered_subset(
    df: pd.DataFrame,
    filter_alive_i: bool,
    filter_alive_j: bool,
    interacting_only: bool,
) -> pd.DataFrame:
    subset = df
    if filter_alive_i:
        subset = subset[subset["alive_i"] == 1]
    if filter_alive_j:
        subset = subset[subset["alive_j"] == 1]
    if interacting_only:
        subset = subset[subset["visible_ij"] == 1]
    return subset


def _distribution_from_actions(
    series: pd.Series,
    action_space_n: int,
    laplace_alpha: float,
) -> np.ndarray:
    counts = np.full(action_space_n, laplace_alpha, dtype=np.float64)
    for action, count in series.value_counts().to_dict().items():
        counts[int(action)] += float(count)
    return counts


def _distribution_from_policy_probs(
    frame: pd.DataFrame,
    action_space_n: int,
    laplace_alpha: float,
) -> np.ndarray:
    columns = _policy_prob_columns(frame, action_space_n=action_space_n)
    mean_probs = frame[columns].to_numpy(dtype=np.float64).mean(axis=0)
    return mean_probs + laplace_alpha


def _conditioned_distribution(
    df: pd.DataFrame,
    action_source: str,
    action_space_n: int,
    laplace_alpha: float,
) -> np.ndarray:
    if action_source == "policy_probs":
        return _distribution_from_policy_probs(df, action_space_n=action_space_n, laplace_alpha=laplace_alpha)
    if action_source not in df.columns:
        raise KeyError(f"Missing action source column: {action_source}")
    return _distribution_from_actions(df[action_source], action_space_n=action_space_n, laplace_alpha=laplace_alpha)


def compute_pairwise_coupling(
    df: pd.DataFrame,
    distress_threshold: float,
    setpoint: float,
    setpoint_band: float,
    action_source: str = "policy_probs",
    action_space_n: int = 7,
    laplace_alpha: float = 0.01,
    filter_alive_i: bool = False,
    filter_alive_j: bool = False,
    interacting_only: bool = False,
) -> Optional[float]:
    subset = _filtered_subset(
        df=df,
        filter_alive_i=filter_alive_i,
        filter_alive_j=filter_alive_j,
        interacting_only=interacting_only,
    )
    distressed = subset[subset["energy_j"] < distress_threshold]
    setpoint_rows = subset[np.abs(subset["energy_j"] - setpoint) < setpoint_band]
    if distressed.empty or setpoint_rows.empty:
        return None
    return jsd(
        _conditioned_distribution(
            distressed,
            action_source=action_source,
            action_space_n=action_space_n,
            laplace_alpha=laplace_alpha,
        ),
        _conditioned_distribution(
            setpoint_rows,
            action_source=action_source,
            action_space_n=action_space_n,
            laplace_alpha=laplace_alpha,
        ),
    )


def compute_coupling(
    df: pd.DataFrame,
    action_source: str = "policy_probs",
    distress_threshold: float = 0.2,
    setpoint: float = 0.8,
    setpoint_band: float = 0.1,
    action_space_n: int = 7,
    laplace_alpha: float = 0.01,
    filter_alive_i: bool = False,
    filter_alive_j: bool = False,
    interacting_only: bool = False,
) -> float:
    pair_scores: List[float] = []
    for _, pair_df in df.groupby(["agent_i", "agent_j"]):
        score = compute_pairwise_coupling(
            pair_df,
            distress_threshold=distress_threshold,
            setpoint=setpoint,
            setpoint_band=setpoint_band,
            action_source=action_source,
            action_space_n=action_space_n,
            laplace_alpha=laplace_alpha,
            filter_alive_i=filter_alive_i,
            filter_alive_j=filter_alive_j,
            interacting_only=interacting_only,
        )
        if score is not None:
            pair_scores.append(score)
    return float(np.mean(pair_scores)) if pair_scores else np.nan


def _summarize_episode_metrics(episode_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        episode_df.groupby(["condition", "seed", "evaluation_mode"])
        .agg(
            mean_return=("mean_return", "mean"),
            lifetime=("mean_lifetime", "mean"),
            death_rate=("death_rate", "mean"),
            share_rate=("share_rate", "mean"),
            forage_rate=("forage_rate", "mean"),
            argmax_share_rate=("argmax_share_rate", "mean"),
            sampled_share_rate=("sampled_share_rate", "mean"),
            food_pressure=("mean_food_pressure", "mean"),
            mean_abs_energy_error=("mean_abs_energy_error", "mean"),
            first_death_step=("first_death_step", "mean"),
        )
        .reset_index()
    )
    rows: List[Dict[str, float]] = []
    for (condition, seed), condition_df in grouped.groupby(["condition", "seed"]):
        row: Dict[str, float] = {"condition": condition, "seed": int(seed)}
        for _, metric_row in condition_df.iterrows():
            mode = str(metric_row["evaluation_mode"])
            suffix = {
                "deterministic_argmax": "det",
                "stochastic_sample": "sampled",
                "policy_distribution": "policy",
            }[mode]
            for column in [
                "mean_return",
                "lifetime",
                "death_rate",
                "share_rate",
                "forage_rate",
                "argmax_share_rate",
                "sampled_share_rate",
                "food_pressure",
                "mean_abs_energy_error",
                "first_death_step",
            ]:
                row[f"{column}_{suffix}"] = float(metric_row[column])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_coupling_table(
    pairwise_df: pd.DataFrame,
    episode_df: Optional[pd.DataFrame] = None,
    distress_threshold: float = 0.2,
    setpoint: float = 0.8,
    setpoint_band: float = 0.1,
    action_space_n: int = 7,
    laplace_alpha: float = 0.01,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for (condition, seed), condition_df in pairwise_df.groupby(["condition", "seed"]):
        if "evaluation_mode" in condition_df.columns:
            det_df = condition_df[condition_df["evaluation_mode"] == "deterministic_argmax"]
            sampled_df = condition_df[condition_df["evaluation_mode"] == "stochastic_sample"]
            policy_df = condition_df[condition_df["evaluation_mode"] == "policy_distribution"]
        else:
            det_df = condition_df
            sampled_df = condition_df
            policy_df = condition_df
        det_source = det_df if not det_df.empty else condition_df
        sampled_source = sampled_df if not sampled_df.empty else condition_df
        policy_source = policy_df if not policy_df.empty else condition_df
        row = {
            "condition": condition,
            "seed": int(seed),
            "C_argmax_alive": compute_coupling(
                det_source,
                action_source="action_i_argmax",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=True,
                filter_alive_j=True,
            ),
            "C_sampled_alive": compute_coupling(
                sampled_source,
                action_source="action_i_sampled",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=True,
                filter_alive_j=True,
            ),
            "C_policy_alive": compute_coupling(
                policy_source,
                action_source="policy_probs",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=True,
                filter_alive_j=True,
            ),
            "C_policy_interacting_alive": compute_coupling(
                policy_source,
                action_source="policy_probs",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=True,
                filter_alive_j=True,
                interacting_only=True,
            ),
            "C_all_pairs": compute_coupling(
                policy_source,
                action_source="policy_probs",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=False,
                filter_alive_j=False,
            ),
            "C_interacting_pairs": compute_coupling(
                policy_source,
                action_source="policy_probs",
                distress_threshold=distress_threshold,
                setpoint=setpoint,
                setpoint_band=setpoint_band,
                action_space_n=action_space_n,
                laplace_alpha=laplace_alpha,
                filter_alive_i=False,
                filter_alive_j=False,
                interacting_only=True,
            ),
        }
        rows.append(row)

    result = pd.DataFrame(rows).sort_values(["condition", "seed"]).reset_index(drop=True)
    if episode_df is not None and not episode_df.empty and not result.empty:
        episode_summary = _summarize_episode_metrics(episode_df)
        result = result.merge(episode_summary, on=["condition", "seed"], how="left")

    if not result.empty:
        pivot = result.pivot(index="seed", columns="condition", values="C_policy_alive")
        gap_rows = []
        for seed, seed_row in pivot.iterrows():
            if {"independent", "shared_regen", "hardcoded"}.issubset(seed_row.index):
                denom = seed_row["hardcoded"] - seed_row["independent"]
                gap = np.nan if not np.isfinite(denom) or abs(denom) < 1e-8 else (
                    (seed_row["shared_regen"] - seed_row["independent"]) / denom
                )
                gap_rows.append({"condition": "shared_regen", "seed": int(seed), "G_shared": float(gap)})
        if gap_rows:
            result = result.merge(pd.DataFrame(gap_rows), on=["condition", "seed"], how="left")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute coupling metrics from saved rollout CSV files.")
    parser.add_argument("--pairwise-csv", required=True, help="Path to pairwise rollout CSV")
    parser.add_argument("--episode-csv", help="Optional path to episode metrics CSV")
    parser.add_argument("--output-csv", required=True, help="Path to write the coupling summary table")
    parser.add_argument("--distress-threshold", type=float, default=0.2)
    parser.add_argument("--setpoint", type=float, default=0.8)
    parser.add_argument("--setpoint-band", type=float, default=0.1)
    parser.add_argument("--laplace-alpha", type=float, default=0.01)
    args = parser.parse_args()

    pairwise_df = pd.read_csv(args.pairwise_csv)
    episode_df = pd.read_csv(args.episode_csv) if args.episode_csv else None
    summary = compute_coupling_table(
        pairwise_df=pairwise_df,
        episode_df=episode_df,
        distress_threshold=args.distress_threshold,
        setpoint=args.setpoint,
        setpoint_band=args.setpoint_band,
        laplace_alpha=args.laplace_alpha,
    )
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    print(summary.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
