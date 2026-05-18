from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config
from train.evaluate import build_policy_from_checkpoint, run_evaluation


def parse_item(raw: str) -> Tuple[str, Path, Path]:
    parts = raw.split("::")
    if len(parts) != 3:
        raise ValueError(
            "Each --item must have the form 'name::/abs/path/to/config.yaml::/abs/path/to/checkpoint.pkl'."
        )
    name, config_path, checkpoint_path = parts
    return name, Path(config_path), Path(checkpoint_path)


def evaluate_variant(
    name: str,
    config_path: Path,
    checkpoint_path: Path,
    thresholds: List[float],
    episodes: int,
    seed: int,
) -> List[Dict[str, float]]:
    config = load_config(config_path)
    env_template = ViabilityWorldMinimal(seed=seed, **config["env"])
    policy, _ = build_policy_from_checkpoint(
        checkpoint_path=checkpoint_path,
        obs_dim=env_template.observation_dim,
        action_dim=env_template.action_space_n,
    )

    policy_rows, policy_pair_rows, _ = run_evaluation(
        env=ViabilityWorldMinimal(seed=seed, **config["env"]),
        seed=seed,
        episodes=episodes,
        rng=__import__("numpy").random.RandomState(seed + 30_000),
        policy=policy,
        evaluation_mode="policy_distribution",
    )
    for row in policy_rows:
        row["condition"] = name
    for row in policy_pair_rows:
        row["condition"] = name

    rows: List[Dict[str, float]] = []
    for idx, threshold in enumerate(thresholds):
        policy.share_trigger_threshold = float(threshold)
        det_rows, det_pair_rows, _ = run_evaluation(
            env=ViabilityWorldMinimal(seed=seed, **config["env"]),
            seed=seed,
            episodes=episodes,
            rng=__import__("numpy").random.RandomState(seed + 40_000 + idx),
            policy=policy,
            evaluation_mode="deterministic_argmax",
        )
        for row in det_rows:
            row["condition"] = name
        for row in det_pair_rows:
            row["condition"] = name

        coupling = compute_coupling_table(
            pairwise_df=pd.DataFrame(det_pair_rows + policy_pair_rows),
            episode_df=pd.DataFrame(det_rows + policy_rows),
        )
        if coupling.empty:
            raise RuntimeError(f"Threshold sweep produced no coupling rows for {name} at threshold {threshold}.")
        summary = coupling.iloc[0].to_dict()
        summary["variant"] = name
        summary["threshold"] = float(threshold)
        rows.append(summary)
    return rows


def write_markdown_summary(path: Path, raw_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    lines = [
        "# Share Trigger Threshold Sweep",
        "",
        "Variant maxima:",
        "",
    ]
    for variant, variant_df in raw_df.groupby("variant"):
        best = variant_df.sort_values("C_argmax_alive", ascending=False).iloc[0]
        lines.append(
            f"- `{variant}` best argmax coupling at threshold `{best['threshold']:.3f}`: "
            f"`C_argmax_alive={best['C_argmax_alive']:.6f}`, "
            f"`share_rate_det={best['share_rate_det']:.6f}`, "
            f"`C_policy_alive={best['C_policy_alive']:.6f}`"
        )
    if not comparison_df.empty:
        lines.extend(["", "Threshold comparisons:", ""])
        for _, row in comparison_df.iterrows():
            lines.append(
                f"- threshold `{row['threshold']:.3f}`: "
                f"`gap_C_argmax_alive={row['gap_C_argmax_alive']:.6f}`, "
                f"`gap_share_rate_det={row['gap_share_rate_det']:.6f}`, "
                f"`ceiling_C_argmax_alive={row['ceiling_C_argmax_alive']:.6f}`, "
                f"`floor_C_argmax_alive={row['floor_C_argmax_alive']:.6f}`"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep deterministic share-trigger thresholds on saved checkpoints.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", required=True, help="Comma-separated thresholds, e.g. 0.05,0.08,0.1,0.12")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--item",
        action="append",
        required=True,
        help="Format: name::/abs/path/to/config.yaml::/abs/path/to/checkpoint.pkl",
    )
    parser.add_argument(
        "--comparison-names",
        default="ceiling,floor",
        help="Optional comma-separated pair of variant names for gap computation.",
    )
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    thresholds = [float(item) for item in args.thresholds.split(",") if item.strip()]
    all_rows: List[Dict[str, float]] = []
    for raw_item in args.item:
        name, config_path, checkpoint_path = parse_item(raw_item)
        all_rows.extend(
            evaluate_variant(
                name=name,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                thresholds=thresholds,
                episodes=int(args.episodes),
                seed=int(args.seed),
            )
        )

    raw_df = pd.DataFrame(all_rows).sort_values(["variant", "threshold"]).reset_index(drop=True)
    raw_df.to_csv(output_dir / "threshold_sweep_raw.csv", index=False)

    comparison_df = pd.DataFrame()
    comparison_names = [item.strip() for item in args.comparison_names.split(",") if item.strip()]
    if len(comparison_names) == 2 and set(comparison_names).issubset(set(raw_df["variant"].unique().tolist())):
        ceiling_name, floor_name = comparison_names
        ceiling_df = raw_df[raw_df["variant"] == ceiling_name].set_index("threshold")
        floor_df = raw_df[raw_df["variant"] == floor_name].set_index("threshold")
        shared_thresholds = sorted(set(ceiling_df.index).intersection(set(floor_df.index)))
        comparison_rows = []
        for threshold in shared_thresholds:
            comparison_rows.append(
                {
                    "threshold": float(threshold),
                    "ceiling_C_argmax_alive": float(ceiling_df.loc[threshold, "C_argmax_alive"]),
                    "floor_C_argmax_alive": float(floor_df.loc[threshold, "C_argmax_alive"]),
                    "gap_C_argmax_alive": float(
                        ceiling_df.loc[threshold, "C_argmax_alive"] - floor_df.loc[threshold, "C_argmax_alive"]
                    ),
                    "ceiling_share_rate_det": float(ceiling_df.loc[threshold, "share_rate_det"]),
                    "floor_share_rate_det": float(floor_df.loc[threshold, "share_rate_det"]),
                    "gap_share_rate_det": float(
                        ceiling_df.loc[threshold, "share_rate_det"] - floor_df.loc[threshold, "share_rate_det"]
                    ),
                    "ceiling_C_policy_alive": float(ceiling_df.loc[threshold, "C_policy_alive"]),
                    "floor_C_policy_alive": float(floor_df.loc[threshold, "C_policy_alive"]),
                    "gap_C_policy_alive": float(
                        ceiling_df.loc[threshold, "C_policy_alive"] - floor_df.loc[threshold, "C_policy_alive"]
                    ),
                }
            )
        comparison_df = pd.DataFrame(comparison_rows).sort_values("threshold").reset_index(drop=True)
        comparison_df.to_csv(output_dir / "threshold_sweep_comparison.csv", index=False)

    write_markdown_summary(
        path=output_dir / "THRESHOLD_SWEEP_SUMMARY.md",
        raw_df=raw_df,
        comparison_df=comparison_df,
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "variants": sorted(raw_df["variant"].unique().tolist()),
                "thresholds": thresholds,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
