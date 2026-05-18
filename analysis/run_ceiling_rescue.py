from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import train_one_run
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config
from train.evaluate import build_policy_from_checkpoint, run_evaluation, write_csv

EVAL_MODES = ["deterministic_argmax", "stochastic_sample", "policy_distribution"]


def summarize_training_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {
            "training_updates": 0.0,
            "return_start": np.nan,
            "return_end": np.nan,
            "entropy_start": np.nan,
            "entropy_end": np.nan,
            "share_rate_start": np.nan,
            "share_rate_end": np.nan,
            "lifetime_start": np.nan,
            "lifetime_end": np.nan,
        }
    frame = pd.DataFrame(rows)
    window = min(25, len(frame))
    start = frame.head(window)
    end = frame.tail(window)
    return {
        "training_updates": float(len(frame)),
        "return_start": float(start["episode_return"].mean()),
        "return_end": float(end["episode_return"].mean()),
        "entropy_start": float(start["entropy"].mean()),
        "entropy_end": float(end["entropy"].mean()),
        "share_rate_start": float(start["share_rate"].mean()),
        "share_rate_end": float(end["share_rate"].mean()),
        "lifetime_start": float(start["mean_lifetime"].mean()),
        "lifetime_end": float(end["mean_lifetime"].mean()),
    }


def evaluate_checkpoint_across_modes(
    config: Dict,
    checkpoint_path: Path,
    seed: int,
    episodes: int,
    output_dir: Path,
    variant_name: str,
    stage: str,
) -> Dict[str, pd.DataFrame]:
    env_template = ViabilityWorldMinimal(seed=seed, **config["env"])
    policy, _ = build_policy_from_checkpoint(
        checkpoint_path=checkpoint_path,
        obs_dim=env_template.observation_dim,
        action_dim=env_template.action_space_n,
    )
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for mode_idx, evaluation_mode in enumerate(EVAL_MODES):
        env = ViabilityWorldMinimal(seed=seed, **config["env"])
        rows, pairs, summary = run_evaluation(
            env=env,
            seed=seed,
            episodes=episodes,
            rng=np.random.RandomState(seed + 20_000 + mode_idx),
            policy=policy,
            evaluation_mode=evaluation_mode,
        )
        for row in rows:
            row["variant"] = variant_name
            row["stage"] = stage
            row["condition"] = f"{variant_name}__{stage}"
            episode_rows.append(row)
        for row in pairs:
            row["variant"] = variant_name
            row["stage"] = stage
            row["condition"] = f"{variant_name}__{stage}"
            pairwise_rows.append(row)
        summary["variant"] = variant_name
        summary["stage"] = stage
        summary["condition"] = f"{variant_name}__{stage}"
        summary_rows.append(summary)

    write_csv(output_dir / f"{stage}_episode_metrics.csv", episode_rows)
    write_csv(output_dir / f"{stage}_pairwise_rollouts.csv", pairwise_rows)
    write_csv(output_dir / f"{stage}_evaluation_summary.csv", summary_rows)
    coupling_df = compute_coupling_table(
        pairwise_df=pd.DataFrame(pairwise_rows),
        episode_df=pd.DataFrame(episode_rows),
    )
    coupling_df["variant"] = variant_name
    coupling_df["stage"] = stage
    coupling_df.to_csv(output_dir / f"{stage}_coupling_summary.csv", index=False)
    return {
        "episode_df": pd.DataFrame(episode_rows),
        "pairwise_df": pd.DataFrame(pairwise_rows),
        "summary_df": pd.DataFrame(summary_rows),
        "coupling_df": coupling_df,
    }


def load_audit_floor(path: Path) -> float:
    frame = pd.read_csv(path)
    subset = frame[frame["condition"] == "independent"]
    return float(subset["C_policy_alive"].mean())


def run_variant(
    config_path: Path,
    seeds: List[int],
    output_dir: Path,
    eval_episodes: int,
    audit_floor: float,
) -> pd.DataFrame:
    config_template = load_config(config_path)
    variant_name = config_path.stem
    variant_root = ensure_dir(output_dir / variant_name)
    rows: List[Dict[str, float]] = []

    for seed in seeds:
        config = json.loads(json.dumps(config_template))
        config["seed"] = seed
        config.setdefault("train", {})
        config["train"]["track_warmstart_eval"] = False
        config["train"]["save_warmstart_checkpoint"] = True
        config["train"]["eval_episodes"] = eval_episodes
        config.setdefault("evaluation", {})
        config["evaluation"]["episodes"] = eval_episodes

        seed_dir = ensure_dir(variant_root / f"seed_{seed}")
        train_result = train_one_run(config=config, seed=seed, output_dir=seed_dir)
        warmstart_path = seed_dir / "warmstart_checkpoint.pkl"
        final_path = seed_dir / "latest_checkpoint.pkl"

        if not warmstart_path.exists():
            raise FileNotFoundError(f"Missing warmstart checkpoint for {variant_name} seed {seed}: {warmstart_path}")

        warmstart_eval = evaluate_checkpoint_across_modes(
            config=config,
            checkpoint_path=warmstart_path,
            seed=seed,
            episodes=eval_episodes,
            output_dir=seed_dir,
            variant_name=variant_name,
            stage="warmstart",
        )
        final_eval = evaluate_checkpoint_across_modes(
            config=config,
            checkpoint_path=final_path,
            seed=seed,
            episodes=eval_episodes,
            output_dir=seed_dir,
            variant_name=variant_name,
            stage="final",
        )
        warmstart_c = float(warmstart_eval["coupling_df"]["C_policy_alive"].iloc[0])
        final_c = float(final_eval["coupling_df"]["C_policy_alive"].iloc[0])
        warmstart_det_share = float(warmstart_eval["coupling_df"]["share_rate_det"].iloc[0])
        final_det_share = float(final_eval["coupling_df"]["share_rate_det"].iloc[0])
        warmstart_sampled_share = float(warmstart_eval["coupling_df"]["share_rate_sampled"].iloc[0])
        final_sampled_share = float(final_eval["coupling_df"]["share_rate_sampled"].iloc[0])
        warmstart_lifetime = float(warmstart_eval["coupling_df"]["lifetime_sampled"].iloc[0])
        final_lifetime = float(final_eval["coupling_df"]["lifetime_sampled"].iloc[0])
        row = {
            "variant": variant_name,
            "seed": seed,
            "warmstart_C_policy_alive": warmstart_c,
            "final_C_policy_alive": final_c,
            "delta_C_policy_alive": final_c - warmstart_c,
            "warmstart_share_rate_det": warmstart_det_share,
            "final_share_rate_det": final_det_share,
            "warmstart_share_rate_sampled": warmstart_sampled_share,
            "final_share_rate_sampled": final_sampled_share,
            "warmstart_lifetime_sampled": warmstart_lifetime,
            "final_lifetime_sampled": final_lifetime,
            "final_beats_warmstart": float(final_c > warmstart_c),
            "final_beats_audit_floor": float(final_c > audit_floor),
            "final_det_share_positive": float(final_det_share > 0.0),
        }
        row.update(summarize_training_rows(train_result["training_rows"]))
        rows.append(row)

    result = pd.DataFrame(rows).sort_values(["variant", "seed"]).reset_index(drop=True)
    result.to_csv(variant_root / "seed_stage_comparison.csv", index=False)
    return result


def write_summary(output_dir: Path, combined_df: pd.DataFrame, audit_floor: float) -> None:
    combined_df.to_csv(output_dir / "ceiling_rescue_summary.csv", index=False)
    mean_df = combined_df.groupby("variant").mean(numeric_only=True).reset_index()
    mean_df.to_csv(output_dir / "ceiling_rescue_variant_means.csv", index=False)

    lines = [
        "# Ceiling Rescue Summary",
        "",
        f"- corrected audit floor `C_policy_alive = {audit_floor:.6f}`",
        "",
        "Variant means:",
        "",
    ]
    for _, row in mean_df.sort_values("final_C_policy_alive", ascending=False).iterrows():
        lines.append(
            f"- `{row['variant']}`: final={row['final_C_policy_alive']:.6f}, "
            f"warmstart={row['warmstart_C_policy_alive']:.6f}, "
            f"delta={row['delta_C_policy_alive']:.6f}, "
            f"final share(det)={row['final_share_rate_det']:.6f}, "
            f"final share(sampled)={row['final_share_rate_sampled']:.6f}"
        )
    lines.extend(
        [
            "",
            "Interpretation rule:",
            "",
            "- PPO should not be considered a rescue if final coupling falls below warmstart or deterministic share stays at zero.",
            "- No shared-regeneration rerun should happen until one hardcoded variant clears the corrected floor and stays visibly above its own warmstart baseline.",
        ]
    )
    (output_dir / "CEILING_RESCUE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the next-step hardcoded ceiling rescue sweep.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--audit-floor-csv", default=str(PROJECT_ROOT / "runs" / "v0_2_sprint" / "day1_metric_audit" / "coupling_summary.csv"))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--configs", nargs="+", required=True)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    audit_floor = load_audit_floor(Path(args.audit_floor_csv))

    frames = []
    for raw_path in args.configs:
        frames.append(
            run_variant(
                config_path=Path(raw_path),
                seeds=seeds,
                output_dir=output_dir,
                eval_episodes=args.eval_episodes,
                audit_floor=audit_floor,
            )
        )
    combined_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    write_summary(output_dir=output_dir, combined_df=combined_df, audit_floor=audit_floor)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "audit_floor": audit_floor,
                "variants": sorted(combined_df["variant"].unique().tolist()) if not combined_df.empty else [],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
