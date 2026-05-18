from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.coupling import jsd


CONDITIONS = ("independent", "shared_regen", "hardcoded")


def _read_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    required = {"condition", "seed", "path"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {sorted(missing)}")
    manifest = manifest.copy()
    manifest["seed"] = manifest["seed"].astype(int)
    return manifest


def _load_eval_rows(manifest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pair_frames: List[pd.DataFrame] = []
    episode_frames: List[pd.DataFrame] = []
    for _, row in manifest.iterrows():
        root = Path(str(row["path"]))
        pair_path = root / "pairwise_rollouts.csv"
        episode_path = root / "episode_metrics.csv"
        if not pair_path.exists():
            raise FileNotFoundError(pair_path)
        if not episode_path.exists():
            raise FileNotFoundError(episode_path)
        usecols = [
            "condition",
            "seed",
            "episode_id",
            "agent_i",
            "agent_j",
            "energy_j",
            "alive_i",
            "alive_j",
            *[f"pi_i_{idx}" for idx in range(7)],
        ]
        pair_df = pd.read_csv(pair_path, usecols=usecols)
        episode_df = pd.read_csv(episode_path)
        pair_frames.append(pair_df)
        episode_frames.append(episode_df)
    return pd.concat(pair_frames, ignore_index=True), pd.concat(episode_frames, ignore_index=True)


def _build_episode_pair_bins(
    pairwise_df: pd.DataFrame,
    distress_threshold: float,
    setpoint: float,
    setpoint_band: float,
) -> pd.DataFrame:
    subset = pairwise_df[(pairwise_df["alive_i"] == 1) & (pairwise_df["alive_j"] == 1)].copy()
    distressed = subset["energy_j"] < distress_threshold
    setpoint_rows = (subset["energy_j"] - setpoint).abs() < setpoint_band
    subset = subset[distressed | setpoint_rows].copy()
    subset["category"] = np.where(subset["energy_j"] < distress_threshold, "distressed", "setpoint")
    prob_cols = [f"pi_i_{idx}" for idx in range(7)]
    grouped = (
        subset.groupby(["condition", "seed", "episode_id", "agent_i", "agent_j", "category"], sort=False)[prob_cols]
        .agg(["sum", "count"])
        .reset_index()
    )
    grouped.columns = [
        "_".join(str(part) for part in column if part != "").rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in grouped.columns
    ]
    count_cols = [f"pi_i_{idx}_count" for idx in range(7)]
    grouped["row_count"] = grouped[count_cols[0]]
    return grouped.drop(columns=count_cols)


def _coupling_from_episode_pair_bins(
    bins: pd.DataFrame,
    episode_samples: Dict[Tuple[str, int], np.ndarray] | None = None,
    action_space_n: int = 7,
    laplace_alpha: float = 0.01,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    prob_sum_cols = [f"pi_i_{idx}_sum" for idx in range(action_space_n)]
    for (condition, seed), condition_df in bins.groupby(["condition", "seed"], sort=False):
        if episode_samples is not None:
            sampled_ids = episode_samples[(str(condition), int(seed))]
            pieces = []
            episode_groups = {int(episode_id): frame for episode_id, frame in condition_df.groupby("episode_id", sort=False)}
            for episode_id in sampled_ids:
                frame = episode_groups.get(int(episode_id))
                if frame is not None:
                    pieces.append(frame)
            if not pieces:
                rows.append({"condition": condition, "seed": int(seed), "C_policy_alive": np.nan})
                continue
            condition_df = pd.concat(pieces, ignore_index=True)
        pair_scores: List[float] = []
        for _, pair_df in condition_df.groupby(["agent_i", "agent_j"], sort=False):
            dist = pair_df[pair_df["category"] == "distressed"]
            setp = pair_df[pair_df["category"] == "setpoint"]
            if dist.empty or setp.empty:
                continue
            dist_count = float(dist["row_count"].sum())
            setp_count = float(setp["row_count"].sum())
            if dist_count <= 0.0 or setp_count <= 0.0:
                continue
            dist_probs = dist[prob_sum_cols].sum(axis=0).to_numpy(dtype=float) / dist_count
            setp_probs = setp[prob_sum_cols].sum(axis=0).to_numpy(dtype=float) / setp_count
            pair_scores.append(jsd(dist_probs + laplace_alpha, setp_probs + laplace_alpha))
        rows.append(
            {
                "condition": condition,
                "seed": int(seed),
                "C_policy_alive": float(np.mean(pair_scores)) if pair_scores else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["condition", "seed"]).reset_index(drop=True)


def _margin_rows(coupling_df: pd.DataFrame) -> List[Dict[str, float]]:
    pivot = coupling_df.pivot(index="seed", columns="condition", values="C_policy_alive")
    rows: List[Dict[str, float]] = []
    for seed, seed_row in pivot.iterrows():
        if not set(CONDITIONS).issubset(seed_row.index):
            continue
        floor = float(seed_row["independent"])
        shared = float(seed_row["shared_regen"])
        ceiling = float(seed_row["hardcoded"])
        denom = ceiling - floor
        rows.append(
            {
                "seed": int(seed),
                "floor": floor,
                "shared": shared,
                "ceiling": ceiling,
                "shared_minus_floor": shared - floor,
                "ceiling_minus_shared": ceiling - shared,
                "ceiling_minus_floor": ceiling - floor,
                "G_shared": np.nan if not np.isfinite(denom) or abs(denom) < 1e-8 else (shared - floor) / denom,
            }
        )
    return rows


def _summary_rows(values: Dict[str, List[float]]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for key, samples in values.items():
        array = np.array(samples, dtype=float)
        array = array[np.isfinite(array)]
        if array.size == 0:
            rows.append({"metric": key, "mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0})
            continue
        rows.append(
            {
                "metric": key,
                "mean": float(np.mean(array)),
                "ci_low": float(np.percentile(array, 2.5)),
                "ci_high": float(np.percentile(array, 97.5)),
                "n": int(array.size),
            }
        )
    return rows


def _append_bootstrap_values(
    values: Dict[str, List[float]],
    margin_rows: Iterable[Dict[str, float]],
) -> None:
    rows = list(margin_rows)
    if not rows:
        return
    for row in rows:
        seed = int(row["seed"])
        for metric in ["shared_minus_floor", "ceiling_minus_shared", "ceiling_minus_floor", "G_shared"]:
            values.setdefault(f"seed_{seed}:{metric}", []).append(float(row[metric]))
    for metric in ["shared_minus_floor", "ceiling_minus_shared", "ceiling_minus_floor", "G_shared"]:
        values.setdefault(f"mean:{metric}", []).append(float(np.nanmean([row[metric] for row in rows])))


def main() -> None:
    parser = argparse.ArgumentParser(description="Episode-cluster bootstrap for coupling margins.")
    parser.add_argument("--manifest", required=True, help="CSV with columns condition,seed,path")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distress-threshold", type=float, default=0.2)
    parser.add_argument("--setpoint", type=float, default=0.8)
    parser.add_argument("--setpoint-band", type=float, default=0.1)
    parser.add_argument("--laplace-alpha", type=float, default=0.01)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_manifest(manifest_path)
    pairwise_df, episode_df = _load_eval_rows(manifest)
    bins = _build_episode_pair_bins(
        pairwise_df=pairwise_df,
        distress_threshold=float(args.distress_threshold),
        setpoint=float(args.setpoint),
        setpoint_band=float(args.setpoint_band),
    )
    coupling_df = _coupling_from_episode_pair_bins(
        bins=bins,
        laplace_alpha=float(args.laplace_alpha),
    )
    learned_episode_df = episode_df[episode_df["policy_name"] == "learned"] if "policy_name" in episode_df.columns else episode_df
    if not learned_episode_df.empty:
        episode_summary = (
            learned_episode_df.groupby(["condition", "seed"], as_index=False)
            .agg(
                lifetime_sampled=("mean_lifetime", "mean"),
                share_rate_sampled=("share_rate", "mean"),
                forage_rate_sampled=("forage_rate", "mean"),
                mean_abs_energy_error_sampled=("mean_abs_energy_error", "mean"),
                first_death_step_sampled=("first_death_step", "mean"),
            )
        )
        coupling_df = coupling_df.merge(episode_summary, on=["condition", "seed"], how="left")
    margin_df = pd.DataFrame(_margin_rows(coupling_df))

    rng = np.random.RandomState(int(args.seed))
    values: Dict[str, List[float]] = {}
    episode_ids_by_seed = {
        (str(condition), int(seed)): np.array(sorted(group["episode_id"].unique()), dtype=int)
        for (condition, seed), group in bins.groupby(["condition", "seed"], sort=False)
    }
    for _ in range(int(args.bootstrap_samples)):
        episode_samples = {
            key: rng.choice(episode_ids, size=episode_ids.size, replace=True)
            for key, episode_ids in episode_ids_by_seed.items()
        }
        sampled_coupling_df = _coupling_from_episode_pair_bins(
            bins=bins,
            episode_samples=episode_samples,
            laplace_alpha=float(args.laplace_alpha),
        )
        _append_bootstrap_values(values, _margin_rows(sampled_coupling_df))

    bootstrap_summary_df = pd.DataFrame(_summary_rows(values)).sort_values("metric").reset_index(drop=True)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    coupling_df.to_csv(output_dir / "coupling_summary.csv", index=False)
    margin_df.to_csv(output_dir / "margins.csv", index=False)
    bins.to_csv(output_dir / "episode_pair_bins.csv", index=False)
    bootstrap_summary_df.to_csv(output_dir / "bootstrap_summary.csv", index=False)
    (output_dir / "bootstrap_summary.json").write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "bootstrap_samples": int(args.bootstrap_samples),
                "seed": int(args.seed),
                "margins": margin_df.to_dict(orient="records"),
                "bootstrap_summary": bootstrap_summary_df.to_dict(orient="records"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "rows": len(coupling_df),
                "bootstrap_metrics": len(bootstrap_summary_df),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
