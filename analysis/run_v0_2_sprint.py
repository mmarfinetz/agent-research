from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_main_suite import train_one_run
from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from metrics.interventions import compute_interventional_coupling
from train.common import ensure_dir, load_config, load_pickle, save_json
from train.evaluate import build_policy_from_checkpoint, run_evaluation, write_csv

EVAL_MODES = ["deterministic_argmax", "stochastic_sample", "policy_distribution"]


def _evaluate_policy_across_modes(
    config: Dict,
    seed: int,
    output_dir: Path,
    episodes: int,
    policy=None,
    scripted_policy_name: Optional[str] = None,
    label_condition: Optional[str] = None,
    label_policy_name: Optional[str] = None,
) -> Dict[str, object]:
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    world_condition = str(config["env"]["condition"])
    condition_label = label_condition or world_condition
    policy_name = label_policy_name or (scripted_policy_name if scripted_policy_name is not None else "learned")

    for evaluation_mode in EVAL_MODES:
        env = ViabilityWorldMinimal(seed=seed, **config["env"])
        rows, pairs, summary = run_evaluation(
            env=env,
            seed=seed,
            episodes=episodes,
            rng=np.random.RandomState(seed + 10_000 + len(summaries)),
            policy=policy,
            scripted_policy_name=scripted_policy_name,
            evaluation_mode=evaluation_mode,
        )
        for row in rows:
            row["world_condition"] = world_condition
            row["condition"] = condition_label
            row["policy_name"] = policy_name
            episode_rows.append(row)
        for row in pairs:
            row["world_condition"] = world_condition
            row["condition"] = condition_label
            row["policy_name"] = policy_name
            pairwise_rows.append(row)
        summary["world_condition"] = world_condition
        summary["condition"] = condition_label
        summary["policy_name"] = policy_name
        summaries.append(summary)

    mode_dir = ensure_dir(output_dir / "evaluation")
    write_csv(mode_dir / f"{policy_name}_episode_metrics.csv", episode_rows)
    write_csv(mode_dir / f"{policy_name}_pairwise_rollouts.csv", pairwise_rows)
    save_json(mode_dir / f"{policy_name}_evaluation_summary.json", {"summaries": summaries})
    return {"episode_rows": episode_rows, "pairwise_rows": pairwise_rows, "summaries": summaries}


def run_metric_audit(existing_root: Path, output_dir: Path, episodes: int) -> pd.DataFrame:
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    audit_root = ensure_dir(output_dir / "day1_metric_audit")
    for condition_dir in sorted(existing_root.iterdir()):
        if not condition_dir.is_dir():
            continue
        for seed_dir in sorted(condition_dir.iterdir()):
            checkpoint_path = seed_dir / "latest_checkpoint.pkl"
            if not checkpoint_path.exists():
                continue
            checkpoint = load_pickle(checkpoint_path)
            config = json.loads(json.dumps(checkpoint["meta"]["config"]))
            seed = int(checkpoint["meta"]["seed"])
            policy, _ = build_policy_from_checkpoint(
                checkpoint_path=checkpoint_path,
                obs_dim=int(checkpoint["meta"]["observation_dim"]),
                action_dim=int(checkpoint["meta"]["action_dim"]),
            )
            result = _evaluate_policy_across_modes(
                config=config,
                seed=seed,
                output_dir=ensure_dir(audit_root / condition_dir.name / seed_dir.name),
                episodes=episodes,
                policy=policy,
                label_condition=condition_dir.name,
            )
            episode_rows.extend(result["episode_rows"])
            pairwise_rows.extend(result["pairwise_rows"])

    episode_df = pd.DataFrame(episode_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)
    coupling_df = compute_coupling_table(pairwise_df=pairwise_df, episode_df=episode_df)
    episode_df.to_csv(audit_root / "all_episode_metrics.csv", index=False)
    pairwise_df.to_csv(audit_root / "all_pairwise_rollouts.csv", index=False)
    coupling_df.to_csv(audit_root / "coupling_summary.csv", index=False)
    return coupling_df


def run_positive_controls(config_path: Path, output_dir: Path, seed: int, episodes: int) -> pd.DataFrame:
    config = load_config(config_path)
    control_root = ensure_dir(output_dir / "day2_positive_controls")
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    for policy_name in ["random", "greedy_forage", "blind_neighbor_helper", "oracle_helper"]:
        result = _evaluate_policy_across_modes(
            config=config,
            seed=seed,
            output_dir=ensure_dir(control_root / policy_name),
            episodes=episodes,
            scripted_policy_name=policy_name,
            label_condition=policy_name,
            label_policy_name=policy_name,
        )
        episode_rows.extend(result["episode_rows"])
        pairwise_rows.extend(result["pairwise_rows"])
    episode_df = pd.DataFrame(episode_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)
    coupling_df = compute_coupling_table(pairwise_df=pairwise_df, episode_df=episode_df)
    episode_df.to_csv(control_root / "all_episode_metrics.csv", index=False)
    pairwise_df.to_csv(control_root / "all_pairwise_rollouts.csv", index=False)
    coupling_df.to_csv(control_root / "coupling_summary.csv", index=False)
    return coupling_df


def summarize_training_log(training_log_path: Path) -> Dict[str, float]:
    frame = pd.read_csv(training_log_path)
    window = min(25, len(frame))
    start = frame.head(window)
    end = frame.tail(window)
    return {
        "updates": int(len(frame)),
        "return_start": float(start["episode_return"].mean()),
        "return_end": float(end["episode_return"].mean()),
        "entropy_start": float(start["entropy"].mean()),
        "entropy_end": float(end["entropy"].mean()),
        "lifetime_start": float(start["mean_lifetime"].mean()),
        "lifetime_end": float(end["mean_lifetime"].mean()),
        "first_death_start": float(start["first_death_step"].mean()),
        "first_death_end": float(end["first_death_step"].mean()),
        "share_rate_start": float(start["share_rate"].mean()),
        "share_rate_end": float(end["share_rate"].mean()),
    }


def load_or_train_diagnostic(config_path: Path, output_dir: Path, seed: int) -> Dict[str, float]:
    training_log_path = output_dir / "training_log.csv"
    if training_log_path.exists():
        return summarize_training_log(training_log_path)
    config = load_config(config_path)
    config["seed"] = seed
    train_one_run(config=config, seed=seed, output_dir=output_dir)
    return summarize_training_log(training_log_path)


def train_condition_suite(
    config_path: Path,
    seeds: List[int],
    output_dir: Path,
    eval_episodes: int,
) -> Dict[str, object]:
    config_template = load_config(config_path)
    episode_rows: List[Dict[str, object]] = []
    pairwise_rows: List[Dict[str, object]] = []
    baseline_rows: List[Dict[str, object]] = []
    training_rows: List[pd.DataFrame] = []
    seed_dirs: Dict[int, Path] = {}

    for seed in seeds:
        config = json.loads(json.dumps(config_template))
        config["seed"] = seed
        seed_dir = ensure_dir(output_dir / f"seed_{seed}")
        seed_dirs[seed] = seed_dir
        train_result = train_one_run(config=config, seed=seed, output_dir=seed_dir)
        training_rows.append(pd.DataFrame(train_result["training_rows"]))
        learned = _evaluate_policy_across_modes(
            config=config,
            seed=seed,
            output_dir=seed_dir,
            episodes=eval_episodes,
            policy=train_result["policy"],
            label_condition=str(config["env"]["condition"]),
            label_policy_name="learned",
        )
        baseline = _evaluate_policy_across_modes(
            config=config,
            seed=seed,
            output_dir=seed_dir,
            episodes=eval_episodes,
            scripted_policy_name="random",
            label_condition=str(config["env"]["condition"]),
            label_policy_name="random",
        )
        episode_rows.extend(learned["episode_rows"])
        pairwise_rows.extend(learned["pairwise_rows"])
        baseline_rows.extend(baseline["episode_rows"])

    learned_episode_df = pd.DataFrame(episode_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)
    baseline_df = pd.DataFrame(baseline_rows)
    training_df = pd.concat(training_rows, ignore_index=True)
    coupling_df = compute_coupling_table(pairwise_df=pairwise_df, episode_df=learned_episode_df)

    learned_episode_df.to_csv(output_dir / "all_learned_episode_metrics.csv", index=False)
    baseline_df.to_csv(output_dir / "all_random_episode_metrics.csv", index=False)
    pairwise_df.to_csv(output_dir / "all_pairwise_rollouts.csv", index=False)
    training_df.to_csv(output_dir / "all_training_logs.csv", index=False)
    coupling_df.to_csv(output_dir / "coupling_summary.csv", index=False)

    baseline_summary = (
        baseline_df[baseline_df["evaluation_mode"] == "policy_distribution"]
        .groupby(["condition", "seed"])
        .agg(random_mean_lifetime=("mean_lifetime", "mean"), random_share_rate=("share_rate", "mean"))
        .reset_index()
    )
    if not baseline_summary.empty:
        coupling_df = coupling_df.merge(baseline_summary, on=["condition", "seed"], how="left")
        coupling_df.to_csv(output_dir / "coupling_summary.csv", index=False)
    return {
        "coupling_df": coupling_df,
        "training_df": training_df,
        "episode_df": learned_episode_df,
        "baseline_df": baseline_df,
        "pairwise_df": pairwise_df,
        "seed_dirs": seed_dirs,
    }


def run_interventions_for_suite(
    config_path: Path,
    coupling_df: pd.DataFrame,
    seed_dirs: Dict[int, Path],
    output_dir: Path,
) -> Dict[str, object]:
    config = load_config(config_path)
    sorted_rows = coupling_df.dropna(subset=["C_policy_alive"]).sort_values("C_policy_alive")
    median_seed = int(sorted_rows.iloc[len(sorted_rows) // 2]["seed"])
    checkpoint_path = seed_dirs[median_seed] / "latest_checkpoint.pkl"
    env = ViabilityWorldMinimal(seed=median_seed, **config["env"])
    policy, _ = build_policy_from_checkpoint(checkpoint_path, env.observation_dim, env.action_space_n)
    result = compute_interventional_coupling(
        env=env,
        policy=policy,
        seed=median_seed,
        episodes=8,
        horizon=5,
        sample_limit=80,
        distressed_energy=env.death_threshold + 0.1 * max(1e-8, env.setpoint - env.death_threshold),
        setpoint_energy=env.setpoint,
    )
    result["summary"]["selected_seed"] = median_seed
    pd.DataFrame(result["samples"]).to_csv(output_dir / f"intervention_samples_seed_{median_seed}.csv", index=False)
    save_json(output_dir / "intervention_summary.json", result["summary"])
    return result


def write_day7_memo(
    output_dir: Path,
    audit_df: pd.DataFrame,
    controls_df: pd.DataFrame,
    floor_diagnostic: Dict[str, float],
    alpha_rows: List[Dict[str, float]],
    final_summary_df: pd.DataFrame,
    intervention_df: pd.DataFrame,
) -> None:
    condition_means = final_summary_df.groupby("condition").mean(numeric_only=True)
    c_floor = float(condition_means.loc["independent", "C_policy_alive"]) if "independent" in condition_means.index else float("nan")
    c_shared = float(condition_means.loc["shared_regen", "C_policy_alive"]) if "shared_regen" in condition_means.index else float("nan")
    c_ceiling = float(condition_means.loc["hardcoded", "C_policy_alive"]) if "hardcoded" in condition_means.index else float("nan")
    denom = c_ceiling - c_floor if np.isfinite(c_floor) and np.isfinite(c_ceiling) else float("nan")
    g_shared = float(condition_means.loc["shared_regen", "G_shared"]) if "shared_regen" in condition_means.index and "G_shared" in condition_means.columns else float("nan")
    audit_means = audit_df.groupby("condition").mean(numeric_only=True)
    audit_floor = float(audit_means.loc["independent", "C_policy_alive"]) if "independent" in audit_means.index else float("nan")
    audit_ceiling = float(audit_means.loc["hardcoded", "C_policy_alive"]) if "hardcoded" in audit_means.index else float("nan")
    control_means = controls_df.groupby("condition").mean(numeric_only=True)
    oracle_control = float(control_means.loc["oracle_helper", "C_policy_alive"]) if "oracle_helper" in control_means.index else float("nan")
    blind_control = float(control_means.loc["blind_neighbor_helper", "C_policy_alive"]) if "blind_neighbor_helper" in control_means.index else float("nan")
    intervention_lookup = intervention_df.set_index("condition")["C_intervention"].to_dict()

    if np.isfinite(c_shared) and np.isfinite(c_floor) and np.isfinite(c_ceiling) and c_shared > c_floor and c_ceiling > c_shared:
        decision = "Decision A: Continue Paper 1."
    elif np.isfinite(c_ceiling) and np.isfinite(c_floor) and c_ceiling > c_floor and not (np.isfinite(c_shared) and c_shared > c_floor):
        decision = "Decision B: Redesign ecological mechanism."
    elif np.isfinite(c_ceiling) and np.isfinite(c_floor) and c_ceiling > c_floor:
        decision = "Decision A: Continue Paper 1."
    elif floor_diagnostic["lifetime_end"] > floor_diagnostic["lifetime_start"] and floor_diagnostic["entropy_end"] < 1.5:
        decision = "Decision C: Redesign learning/action structure."
    else:
        decision = "Decision D: Stop the minimal formulation until viability learning is fixed."

    lines = [
        "# Day 7 Decision Memo: v0.2 Ceiling-Rescue Sprint",
        "",
        "## 1. Day 1 Metric Audit",
        "",
        f"- Existing-checkpoint `C_policy_alive`: floor={audit_floor:.4f}, ceiling={audit_ceiling:.4f}.",
        "- This audit was used only as a measurement check, not as evidence that the old training run was sufficient.",
        "",
        "## 2. Day 2 Positive Controls",
        "",
        f"- `C_policy_alive` blind neighbor helper={blind_control:.4f}.",
        f"- `C_policy_alive` oracle helper={oracle_control:.4f}.",
        "- The controls were run under the same minimal environment with policy-probability logging and alive filtering.",
        "",
        "## 3. Day 3 Floor Diagnostic",
        "",
        f"- Return: start={floor_diagnostic['return_start']:.2f}, end={floor_diagnostic['return_end']:.2f}.",
        f"- Entropy: start={floor_diagnostic['entropy_start']:.3f}, end={floor_diagnostic['entropy_end']:.3f}.",
        f"- Mean lifetime: start={floor_diagnostic['lifetime_start']:.2f}, end={floor_diagnostic['lifetime_end']:.2f}.",
        f"- First death step: start={floor_diagnostic['first_death_start']:.2f}, end={floor_diagnostic['first_death_end']:.2f}.",
        "",
        "## 4. Day 4 Alpha Sweep",
        "",
    ]
    for row in alpha_rows:
        lines.append(
            f"- alpha={row['alpha']:.1f}: C_policy_alive={row['C_policy_alive']:.4f}, "
            f"share_rate_sampled={row['share_rate_sampled']:.4f}, lifetime_sampled={row['lifetime_sampled']:.2f}."
        )
    lines.extend(
        [
            "",
            "## 5. Day 5-6 Main v0.2 Result",
            "",
            f"- `C_floor = {c_floor:.4f}`",
            f"- `C_shared = {c_shared:.4f}`",
            f"- `C_ceiling = {c_ceiling:.4f}`",
            f"- `G_shared = {g_shared:.4f}`" if np.isfinite(denom) and denom > 1e-8 and np.isfinite(g_shared) else "- `G_shared` is not reported because the ceiling-floor denominator is not stable and positive.",
            "",
            "Seed-averaged stochastic evaluation metrics:",
            "",
            f"- floor share_rate={condition_means.loc['independent', 'share_rate_sampled']:.4f}, lifetime={condition_means.loc['independent', 'lifetime_sampled']:.2f}.",
            f"- shared share_rate={condition_means.loc['shared_regen', 'share_rate_sampled']:.4f}, lifetime={condition_means.loc['shared_regen', 'lifetime_sampled']:.2f}.",
            f"- ceiling share_rate={condition_means.loc['hardcoded', 'share_rate_sampled']:.4f}, lifetime={condition_means.loc['hardcoded', 'lifetime_sampled']:.2f}.",
            "",
            "Seed-averaged deterministic evaluation metrics:",
            "",
            f"- floor share_rate={condition_means.loc['independent', 'share_rate_det']:.4f}, lifetime={condition_means.loc['independent', 'lifetime_det']:.2f}.",
            f"- shared share_rate={condition_means.loc['shared_regen', 'share_rate_det']:.4f}, lifetime={condition_means.loc['shared_regen', 'lifetime_det']:.2f}.",
            f"- ceiling share_rate={condition_means.loc['hardcoded', 'share_rate_det']:.4f}, lifetime={condition_means.loc['hardcoded', 'lifetime_det']:.2f}.",
            "",
            "## 6. Interventions",
            "",
            f"- floor intervention={intervention_lookup.get('independent', float('nan')):.4f}",
            f"- shared intervention={intervention_lookup.get('shared_regen', float('nan')):.4f}",
            f"- ceiling intervention={intervention_lookup.get('hardcoded', float('nan')):.4f}",
            "",
            "## 7. Decision",
            "",
            decision,
            "",
            "Next priority if ceiling still fails:",
            "",
            "- Do not change the research scope. Strengthen the help-expression path first: share mechanics, encounter rate, then critic/training changes only if the alpha/share sweep still fails.",
        ]
    )
    (output_dir / "DAY7_DECISION_MEMO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the v0.2 ceiling-rescue sprint.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--existing-root", default=str(PROJECT_ROOT / "runs" / "main_suite"))
    parser.add_argument("--floor-diagnostic-config", default=str(PROJECT_ROOT / "configs" / "v0_2_floor_diagnostic.yaml"))
    parser.add_argument("--independent-config", default=str(PROJECT_ROOT / "configs" / "v0_2_independent.yaml"))
    parser.add_argument("--shared-config", default=str(PROJECT_ROOT / "configs" / "v0_2_shared_regen.yaml"))
    parser.add_argument("--alpha1-config", default=str(PROJECT_ROOT / "configs" / "v0_2_hardcoded_alpha1.yaml"))
    parser.add_argument("--alpha2-config", default=str(PROJECT_ROOT / "configs" / "v0_2_hardcoded_alpha2.yaml"))
    parser.add_argument("--alpha4-config", default=str(PROJECT_ROOT / "configs" / "v0_2_hardcoded_alpha4.yaml"))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--audit-episodes", type=int, default=50)
    parser.add_argument("--control-episodes", type=int, default=50)
    parser.add_argument("--suite-eval-episodes", type=int, default=50)
    parser.add_argument("--skip-floor-diagnostic-train", action="store_true")
    parser.add_argument("--floor-diagnostic-source", help="Optional existing floor-diagnostic run directory")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]

    audit_df = run_metric_audit(Path(args.existing_root), output_dir, episodes=args.audit_episodes)
    controls_df = run_positive_controls(Path(args.independent_config), output_dir, seed=0, episodes=args.control_episodes)

    floor_diag_dir = ensure_dir(output_dir / "day3_floor_diagnostic" / "seed_0")
    source_dir = Path(args.floor_diagnostic_source) if args.floor_diagnostic_source else None
    if source_dir is not None and (source_dir / "training_log.csv").exists():
        floor_diagnostic = summarize_training_log(source_dir / "training_log.csv")
    elif args.skip_floor_diagnostic_train and (floor_diag_dir / "training_log.csv").exists():
        floor_diagnostic = summarize_training_log(floor_diag_dir / "training_log.csv")
    else:
        floor_diagnostic = load_or_train_diagnostic(Path(args.floor_diagnostic_config), floor_diag_dir, seed=0)
    save_json(output_dir / "day3_floor_diagnostic_summary.json", floor_diagnostic)

    alpha_suite_rows: List[Dict[str, float]] = []
    alpha_results: Dict[float, Dict[str, object]] = {}
    for alpha_value, config_path in [
        (1.0, Path(args.alpha1_config)),
        (2.0, Path(args.alpha2_config)),
        (4.0, Path(args.alpha4_config)),
    ]:
        suite_dir = ensure_dir(output_dir / "day4_alpha_sweep" / f"alpha_{str(alpha_value).replace('.', '_')}")
        suite = train_condition_suite(config_path=config_path, seeds=seeds, output_dir=suite_dir, eval_episodes=args.suite_eval_episodes)
        alpha_results[alpha_value] = suite
        condition_means = suite["coupling_df"].groupby("condition").mean(numeric_only=True)
        alpha_suite_rows.append(
            {
                "alpha": alpha_value,
                "C_policy_alive": float(condition_means.loc["hardcoded", "C_policy_alive"]),
                "share_rate_det": float(condition_means.loc["hardcoded", "share_rate_det"]),
                "share_rate_sampled": float(condition_means.loc["hardcoded", "share_rate_sampled"]),
                "lifetime_sampled": float(condition_means.loc["hardcoded", "lifetime_sampled"]),
            }
        )
    alpha_df = pd.DataFrame(alpha_suite_rows).sort_values("alpha")
    alpha_df.to_csv(output_dir / "day4_alpha_sweep_summary.csv", index=False)
    best_alpha_row = alpha_df.sort_values(["C_policy_alive", "share_rate_sampled"], ascending=False).iloc[0]
    best_alpha = float(best_alpha_row["alpha"])
    best_hardcoded = alpha_results[best_alpha]
    audit_floor = float(audit_df[audit_df["condition"] == "independent"]["C_policy_alive"].mean())
    if best_alpha_row["C_policy_alive"] <= audit_floor and float(best_alpha_row["share_rate_det"]) <= 1e-8:
        lines = [
            "# Day 7 Decision Memo: v0.2 Ceiling-Rescue Sprint",
            "",
            "The run stopped at the Day 4 gate.",
            "",
            f"- corrected old-checkpoint floor audit `C_policy_alive = {audit_floor:.6f}`",
            f"- best hardcoded alpha from the v0.2 sweep: `alpha = {best_alpha:.1f}`",
            f"- best hardcoded `C_policy_alive = {float(best_alpha_row['C_policy_alive']):.6f}`",
            f"- best hardcoded sampled share rate = {float(best_alpha_row['share_rate_sampled']):.6f}",
            "",
            "Reason for stopping:",
            "",
            "- the hardcoded ceiling failed to exceed the corrected floor audit,",
            "- deterministic share remained zero,",
            "- the scripted positive controls already showed the metric/action path was working.",
            "",
            "Decision C: redesign training/action structure.",
            "",
            "Days 5-6 were intentionally skipped because shared-regeneration comparisons are not meaningful until the ceiling separates cleanly.",
        ]
        (output_dir / "DAY7_DECISION_MEMO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "output_dir": str(output_dir),
                    "best_alpha": best_alpha,
                    "status": "stopped_after_day4_gate",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    floor_suite = train_condition_suite(Path(args.independent_config), seeds=seeds, output_dir=ensure_dir(output_dir / "day5_floor"), eval_episodes=args.suite_eval_episodes)
    shared_suite = train_condition_suite(Path(args.shared_config), seeds=seeds, output_dir=ensure_dir(output_dir / "day6_shared"), eval_episodes=args.suite_eval_episodes)

    final_coupling_df = pd.concat(
        [
            floor_suite["coupling_df"],
            shared_suite["coupling_df"],
            best_hardcoded["coupling_df"],
        ],
        ignore_index=True,
    ).sort_values(["condition", "seed"])
    final_coupling_df.to_csv(output_dir / "day6_main_coupling_summary.csv", index=False)

    interventions: List[Dict[str, float]] = []
    for condition, suite, config_path in [
        ("independent", floor_suite, Path(args.independent_config)),
        ("shared_regen", shared_suite, Path(args.shared_config)),
        (
            "hardcoded",
            best_hardcoded,
            {1.0: Path(args.alpha1_config), 2.0: Path(args.alpha2_config), 4.0: Path(args.alpha4_config)}[best_alpha],
        ),
    ]:
        condition_output_dir = ensure_dir(output_dir / "interventions" / condition)
        result = run_interventions_for_suite(
            config_path=config_path,
            coupling_df=suite["coupling_df"],
            seed_dirs=suite["seed_dirs"],
            output_dir=condition_output_dir,
        )
        summary = dict(result["summary"])
        summary["condition"] = condition
        interventions.append(summary)
    intervention_df = pd.DataFrame(interventions).sort_values("condition")
    intervention_df.to_csv(output_dir / "day6_intervention_summary.csv", index=False)

    write_day7_memo(
        output_dir=output_dir,
        audit_df=audit_df,
        controls_df=controls_df,
        floor_diagnostic=floor_diagnostic,
        alpha_rows=alpha_suite_rows,
        final_summary_df=final_coupling_df,
        intervention_df=intervention_df,
    )

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "best_alpha": best_alpha,
                "audit_rows": int(len(audit_df)),
                "control_rows": int(len(controls_df)),
                "final_rows": int(len(final_coupling_df)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
