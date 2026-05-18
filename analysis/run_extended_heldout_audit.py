from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import evaluate_policy_and_baseline, train_one_run
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config, save_json
from train.evaluate import build_policy_from_checkpoint


PRIMARY_CONDITIONS = ("independent", "shared_regen", "hardcoded")


def _parse_seeds(value: str) -> List[int]:
    seeds: List[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            seeds.extend(range(int(left), int(right) + 1))
        else:
            seeds.append(int(item))
    return sorted(set(seeds))


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _clone_config(config: Mapping[str, object]) -> Dict[str, object]:
    return json.loads(json.dumps(config))


def _centralized_shared_config(shared_config: Mapping[str, object]) -> Dict[str, object]:
    config = _clone_config(shared_config)
    train_cfg = dict(config["train"])
    train_cfg["use_centralized_critic"] = True
    config["train"] = train_cfg
    return config


def _load_existing_manifest(paths: Iterable[Path]) -> Dict[Tuple[str, int], Path]:
    existing: Dict[Tuple[str, int], Path] = {}
    for path in paths:
        if not path.exists():
            continue
        manifest = pd.read_csv(path)
        if not {"condition", "seed", "path"}.issubset(manifest.columns):
            raise ValueError(f"Existing manifest is missing required columns: {path}")
        for _, row in manifest.iterrows():
            existing[(str(row["condition"]), int(row["seed"]))] = _resolve(str(row["path"]))
    return existing


def _rewrite_condition_in_csv(path: Path, condition_label: str) -> None:
    df = pd.read_csv(path)
    if "condition" in df.columns:
        df["condition"] = condition_label
        df.to_csv(path, index=False)


def _evaluate_or_reuse(
    condition_label: str,
    config: Dict[str, object],
    seed: int,
    train_dir: Path,
    eval_dir: Path,
    eval_episodes: int,
) -> Path:
    checkpoint_path = train_dir / "latest_checkpoint.pkl"
    if checkpoint_path.exists():
        env = ViabilityWorldMinimal(seed=seed, **config["env"])
        policy, _ = build_policy_from_checkpoint(checkpoint_path, env.observation_dim, env.action_space_n)
    else:
        ensure_dir(train_dir)
        save_json(train_dir / "audit_config_snapshot.json", config)
        result = train_one_run(config=config, seed=seed, output_dir=train_dir)
        policy = result["policy"]

    pairwise_path = eval_dir / "pairwise_rollouts.csv"
    episode_path = eval_dir / "episode_metrics.csv"
    if pairwise_path.exists() and episode_path.exists():
        return eval_dir

    ensure_dir(eval_dir)
    save_json(eval_dir / "audit_config_snapshot.json", config)
    evaluate_policy_and_baseline(
        config=config,
        seed=seed,
        output_dir=eval_dir,
        policy=policy,
        eval_episodes=eval_episodes,
    )
    for csv_path in (pairwise_path, episode_path):
        _rewrite_condition_in_csv(csv_path, condition_label=condition_label)
    summary_path = eval_dir / "evaluation_summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        for value in payload.values():
            if isinstance(value, dict) and "condition" in value:
                value["condition"] = condition_label
        save_json(summary_path, payload)
    return eval_dir


def _compute_coupling_for_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for _, row in manifest.iterrows():
        root = _resolve(str(row["path"]))
        pairwise_df = pd.read_csv(root / "pairwise_rollouts.csv")
        episode_df = pd.read_csv(root / "episode_metrics.csv")
        learned_episode_df = (
            episode_df[episode_df["policy_name"] == "learned"]
            if "policy_name" in episode_df.columns
            else episode_df
        )
        coupling = compute_coupling_table(pairwise_df=pairwise_df, episode_df=learned_episode_df)
        rows.append(coupling)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _build_condition_means(coupling_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "C_policy_alive",
        "C_policy_interacting_alive",
        "C_all_pairs",
        "C_interacting_pairs",
        "lifetime_sampled",
        "share_rate_sampled",
        "forage_rate_sampled",
        "mean_abs_energy_error_sampled",
        "first_death_step_sampled",
    ]
    available = [column for column in metric_cols if column in coupling_df.columns]
    return coupling_df.groupby("condition", as_index=False)[available].mean()


def _build_margin_table(coupling_df: pd.DataFrame) -> pd.DataFrame:
    if coupling_df.empty:
        return pd.DataFrame()
    pivot = coupling_df.pivot(index="seed", columns="condition", values="C_policy_alive")
    rows: List[Dict[str, float]] = []
    for seed, row in pivot.iterrows():
        result: Dict[str, float] = {"seed": int(seed)}
        for condition in sorted(pivot.columns):
            result[condition] = float(row[condition]) if pd.notna(row[condition]) else float("nan")
        if {"independent", "shared_regen"}.issubset(pivot.columns):
            result["shared_minus_floor"] = float(row["shared_regen"] - row["independent"])
        if {"hardcoded", "shared_regen"}.issubset(pivot.columns):
            result["hardcoded_minus_shared"] = float(row["hardcoded"] - row["shared_regen"])
        if {"shared_regen_cc", "independent"}.issubset(pivot.columns):
            result["shared_cc_minus_floor"] = float(row["shared_regen_cc"] - row["independent"])
        rows.append(result)
    return pd.DataFrame(rows)


def _seed_bootstrap_summary(margin_df: pd.DataFrame, seed: int = 0, samples: int = 10_000) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows: List[Dict[str, float]] = []
    for column in ["shared_minus_floor", "shared_cc_minus_floor", "hardcoded_minus_shared"]:
        if column not in margin_df.columns:
            continue
        values = margin_df[column].dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        boot_means = np.array(
            [rng.choice(values, size=values.size, replace=True).mean() for _ in range(samples)],
            dtype=float,
        )
        rows.append(
            {
                "metric": column,
                "mean": float(values.mean()),
                "ci_low": float(np.percentile(boot_means, 2.5)),
                "ci_high": float(np.percentile(boot_means, 97.5)),
                "positive_seeds": int(np.sum(values > 0.0)),
                "n": int(values.size),
                "bootstrap_samples": int(samples),
            }
        )
    return pd.DataFrame(rows)


def _write_markdown_summary(
    output_path: Path,
    seeds: List[int],
    coupling_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    seed_bootstrap_df: pd.DataFrame,
    included_conditions: List[str],
) -> None:
    means = _build_condition_means(coupling_df).set_index("condition")
    lines = [
        "# Extended Held-Out Audit",
        "",
        f"- Seeds: `{','.join(str(seed) for seed in seeds)}`",
        f"- Conditions: `{', '.join(included_conditions)}`",
        f"- Coupling rows: `{len(coupling_df)}`",
        "",
        "## Condition Means",
        "",
    ]
    for condition in included_conditions:
        if condition not in means.index:
            continue
        lines.append(
            f"- `{condition}`: C_policy={means.loc[condition, 'C_policy_alive']:.4f}, "
            f"lifetime={means.loc[condition, 'lifetime_sampled']:.2f}, "
            f"share_rate={means.loc[condition, 'share_rate_sampled']:.4f}"
        )
    if not margin_df.empty and "shared_minus_floor" in margin_df:
        positive = int(np.sum(margin_df["shared_minus_floor"] > 0.0))
        bootstrap_row = seed_bootstrap_df[seed_bootstrap_df["metric"] == "shared_minus_floor"]
        ci_text = ""
        if not bootstrap_row.empty:
            item = bootstrap_row.iloc[0]
            ci_text = f" seed-bootstrap 95% CI `[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}]`"
        lines.extend(
            [
                "",
                "## Shared-Floor Margin",
                "",
                f"- Mean margin: `{float(margin_df['shared_minus_floor'].mean()):+.4f}`",
                f"- Positive seeds: `{positive}/{len(margin_df)}`",
                f"- Mean-margin interval:{ci_text}" if ci_text else "- Mean-margin interval: not computed",
            ]
        )
    if not margin_df.empty and "shared_cc_minus_floor" in margin_df:
        positive = int(np.sum(margin_df["shared_cc_minus_floor"] > 0.0))
        bootstrap_row = seed_bootstrap_df[seed_bootstrap_df["metric"] == "shared_cc_minus_floor"]
        ci_text = ""
        if not bootstrap_row.empty:
            item = bootstrap_row.iloc[0]
            ci_text = f" seed-bootstrap 95% CI `[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}]`"
        lines.extend(
            [
                "",
                "## Centralized-Critic Shared Baseline",
                "",
                f"- Mean shared-CC minus floor: `{float(margin_df['shared_cc_minus_floor'].mean()):+.4f}`",
                f"- Positive seeds: `{positive}/{len(margin_df)}`",
                f"- Mean-margin interval:{ci_text}" if ci_text else "- Mean-margin interval: not computed",
            ]
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an extended held-out baseline audit without loading all rollouts into memory.")
    parser.add_argument("--output-dir", default="runs/v0_89_extended_heldout_seed5_14")
    parser.add_argument("--seeds", default="5-14")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--independent-config", default="configs/v0_46_independent_patchscope_pairedga_candidate003_contextjoint.yaml")
    parser.add_argument("--shared-config", default="configs/v0_45_shared_regen_patchscope_pairedga_candidate003_contextjoint.yaml")
    parser.add_argument("--hardcoded-config", default="configs/v0_47_hardcoded_patchscope_pairedga_candidate003_ceilingrescue_alpha8.yaml")
    parser.add_argument("--reuse-manifest", action="append", default=["runs/v0_87_heldout_seed567_audit/manifest.csv"])
    parser.add_argument("--include-centralized-shared", action="store_true")
    args = parser.parse_args()

    output_dir = ensure_dir(_resolve(args.output_dir))
    train_root = ensure_dir(output_dir / "train")
    eval_root = ensure_dir(output_dir / f"eval{int(args.eval_episodes)}")
    tables_dir = ensure_dir(output_dir / "tables")
    seeds = _parse_seeds(args.seeds)
    existing = _load_existing_manifest([_resolve(path) for path in args.reuse_manifest])

    configs: Dict[str, Dict[str, object]] = {
        "independent": load_config(_resolve(args.independent_config)),
        "shared_regen": load_config(_resolve(args.shared_config)),
        "hardcoded": load_config(_resolve(args.hardcoded_config)),
    }
    if args.include_centralized_shared:
        configs["shared_regen_cc"] = _centralized_shared_config(configs["shared_regen"])

    manifest_rows: List[Dict[str, object]] = []
    for seed in seeds:
        for condition_label, config_template in configs.items():
            if (condition_label, seed) in existing:
                manifest_rows.append(
                    {
                        "condition": condition_label,
                        "seed": seed,
                        "path": str(existing[(condition_label, seed)].relative_to(PROJECT_ROOT)),
                        "source": "reused",
                    }
                )
                continue
            config = _clone_config(config_template)
            config["seed"] = seed
            train_dir = train_root / condition_label / f"seed_{seed}"
            eval_dir = eval_root / condition_label / f"seed_{seed}"
            run_eval_dir = _evaluate_or_reuse(
                condition_label=condition_label,
                config=config,
                seed=seed,
                train_dir=train_dir,
                eval_dir=eval_dir,
                eval_episodes=int(args.eval_episodes),
            )
            manifest_rows.append(
                {
                    "condition": condition_label,
                    "seed": seed,
                    "path": str(run_eval_dir.relative_to(PROJECT_ROOT)),
                    "source": "new",
                }
            )

    manifest = pd.DataFrame(manifest_rows).sort_values(["seed", "condition"]).reset_index(drop=True)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    coupling_df = _compute_coupling_for_manifest(manifest)
    condition_means = _build_condition_means(coupling_df)
    margin_df = _build_margin_table(coupling_df)
    seed_bootstrap_df = _seed_bootstrap_summary(margin_df)
    coupling_df.to_csv(tables_dir / "coupling_summary.csv", index=False)
    condition_means.to_csv(tables_dir / "condition_means.csv", index=False)
    margin_df.to_csv(tables_dir / "margins.csv", index=False)
    seed_bootstrap_df.to_csv(tables_dir / "seed_bootstrap_summary.csv", index=False)
    _write_markdown_summary(
        output_path=output_dir / "EXTENDED_HELDOUT_SUMMARY.md",
        seeds=seeds,
        coupling_df=coupling_df,
        margin_df=margin_df,
        seed_bootstrap_df=seed_bootstrap_df,
        included_conditions=list(configs),
    )
    summary = {
        "output_dir": str(output_dir),
        "seeds": seeds,
        "conditions": list(configs),
        "manifest_rows": int(len(manifest)),
        "new_rows": int(np.sum(manifest["source"] == "new")),
        "reused_rows": int(np.sum(manifest["source"] == "reused")),
    }
    save_json(output_dir / "audit_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
