from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from metrics.coupling import compute_coupling_table
from metrics.interventions import compute_interventional_coupling
from train.common import ensure_dir, load_config, load_pickle, save_json, save_pickle
from train.evaluate import run_evaluation, write_csv
from train.policies import SimpleActorCriticPolicy
from train.train_ippo import (
    auxiliary_bc_update,
    build_policy,
    build_checkpoint_payload,
    build_scripted_dataset_from_config,
    collect_episode,
    evaluate_policy_snapshot,
    merge_batches,
    warmstart_policy_with_scripted_rollouts,
)


def resolve_evaluation_mode(config: Dict) -> str:
    evaluation_cfg = config.get("evaluation", {})
    if "mode" in evaluation_cfg:
        return str(evaluation_cfg["mode"])
    deterministic = bool(evaluation_cfg.get("deterministic", True))
    return "deterministic_argmax" if deterministic else "stochastic_sample"


def resolve_init_checkpoint_path(train_cfg: Dict, seed: int) -> Path | None:
    template = train_cfg.get("init_checkpoint_template")
    if template:
        return Path(str(template).format(seed=int(seed)))
    path = train_cfg.get("init_checkpoint_path")
    if path:
        return Path(str(path))
    return None


def maybe_copy_checkpoint_parameters(
    policy: SimpleActorCriticPolicy,
    state_dict: Dict[str, np.ndarray],
    train_cfg: Dict,
) -> List[Dict[str, str]]:
    if not bool(train_cfg.get("init_checkpoint_copy_main_to_share_encoder", False)):
        return []
    copied: List[Dict[str, str]] = []
    for target_name, source_name in (("W1_share", "W1"), ("b1_share", "b1")):
        if target_name not in policy.params or target_name in state_dict:
            continue
        if source_name not in policy.params:
            raise ValueError(f"Missing source parameter {source_name} for init copy into {target_name}.")
        if policy.params[target_name].shape != policy.params[source_name].shape:
            raise ValueError(
                f"Shape mismatch when copying {source_name} -> {target_name}: "
                f"{policy.params[source_name].shape} vs {policy.params[target_name].shape}"
            )
        policy.params[target_name] = np.array(policy.params[source_name], copy=True)
        copied.append({"target": target_name, "source": source_name})
    return copied


def initialize_policy_from_checkpoint(
    policy: SimpleActorCriticPolicy,
    train_cfg: Dict,
    seed: int,
) -> Dict[str, object] | None:
    checkpoint_path = resolve_init_checkpoint_path(train_cfg, seed)
    if checkpoint_path is None:
        return None
    checkpoint = load_pickle(checkpoint_path)
    meta = checkpoint.get("meta", {})
    if bool(train_cfg.get("init_checkpoint_require_arch_match", True)):
        expected = {
            "hidden_size": int(train_cfg.get("hidden_size", 64)),
            "actor_mode": str(train_cfg.get("actor_mode", "flat")),
            "use_centralized_critic": bool(train_cfg.get("use_centralized_critic", False)),
            "observation_stack": max(1, int(train_cfg.get("observation_stack", 1))),
        }
        observed = {
            "hidden_size": int(meta.get("hidden_size", expected["hidden_size"])),
            "actor_mode": str(meta.get("actor_mode", expected["actor_mode"])),
            "use_centralized_critic": bool(meta.get("use_centralized_critic", expected["use_centralized_critic"])),
            "observation_stack": int(meta.get("observation_stack", expected["observation_stack"])),
        }
        if observed != expected:
            raise ValueError(
                f"Init checkpoint architecture mismatch for seed {seed}: expected {expected}, observed {observed} from {checkpoint_path}"
            )
    policy.load_state_dict(checkpoint["state_dict"])
    copied_parameters = maybe_copy_checkpoint_parameters(
        policy=policy,
        state_dict=checkpoint["state_dict"],
        train_cfg=train_cfg,
    )
    return {
        "checkpoint_path": str(checkpoint_path),
        "copied_parameters": copied_parameters,
    }


def train_one_run(config: Dict, seed: int, output_dir: Path) -> Dict[str, object]:
    env = ViabilityWorldMinimal(seed=seed, **config["env"])
    train_cfg = config["train"]
    policy = build_policy(env=env, train_cfg=train_cfg, seed=seed)
    init_checkpoint_info = initialize_policy_from_checkpoint(policy=policy, train_cfg=train_cfg, seed=seed)
    warmstart_stats = warmstart_policy_with_scripted_rollouts(
        policy=policy,
        env_config=config["env"],
        train_cfg=train_cfg,
        seed=seed,
    )
    auxiliary_bc_dataset = build_scripted_dataset_from_config(
        env_config=config["env"],
        train_cfg=train_cfg,
        seed=seed,
        policy_key="auxiliary_bc_policy",
        episodes_key="auxiliary_bc_episodes",
        seed_span_key="auxiliary_bc_seed_span",
    )
    warmstart_eval_summary = None
    save_warmstart_checkpoint = bool(train_cfg.get("save_warmstart_checkpoint", False))
    if (save_warmstart_checkpoint or bool(train_cfg.get("track_warmstart_eval", False))) and train_cfg.get("warmstart_policy"):
        save_pickle(
            output_dir / "warmstart_checkpoint.pkl",
            build_checkpoint_payload(policy=policy, env=env, config=config, seed=seed, update=-1),
        )
    if bool(train_cfg.get("track_warmstart_eval", False)) and train_cfg.get("warmstart_policy"):
        warmstart_eval_summary = evaluate_policy_snapshot(
            config=config,
            seed=seed,
            output_dir=output_dir,
            policy=policy,
            prefix="warmstart",
        )
    rng = np.random.RandomState(seed)
    rows: List[Dict[str, float]] = []

    for update_idx in range(int(train_cfg["total_updates"])):
        batches = []
        metrics = []
        for episode_offset in range(int(train_cfg["episodes_per_update"])):
            result = collect_episode(
                env=env,
                policy=policy,
                rng=rng,
                gamma=float(train_cfg["gamma"]),
                gae_lambda=float(train_cfg["gae_lambda"]),
                seed=seed + update_idx * int(train_cfg["episodes_per_update"]) + episode_offset,
                share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
                share_credit_stride=int(train_cfg.get("share_credit_stride", 1)),
                share_credit_margin=float(train_cfg.get("share_credit_margin", 0.0)),
                share_credit_mode=str(train_cfg.get("share_credit_mode", "donor_q_advantage")),
                share_credit_positive_only=bool(train_cfg.get("share_credit_positive_only", False)),
                share_credit_collect=int(train_cfg.get("share_credit_update_epochs", 0)) > 0,
            )
            batches.append(result["batch"])
            metrics.append(result["metrics"])

        batch = merge_batches(batches=batches, obs_dim=policy.obs_dim, critic_obs_dim=policy.critic_obs_dim)
        update_stats = policy.ppo_update(
            batch=batch,
            learning_rate=float(train_cfg["learning_rate"]),
            clip_ratio=float(train_cfg["clip_ratio"]),
            value_coef=float(train_cfg["value_coef"]),
            entropy_coef=float(train_cfg["entropy_coef"]),
            ppo_epochs=int(train_cfg["ppo_epochs"]),
            minibatch_size=int(train_cfg["minibatch_size"]),
            max_grad_norm=float(train_cfg["max_grad_norm"]),
            share_credit_aux_coef=float(train_cfg.get("share_credit_aux_coef", 0.0)),
            trainable_param_group=train_cfg.get("ppo_trainable_param_group"),
        )
        direct_share_credit_stats = {
            "share_credit_direct_loss": 0.0,
            "share_credit_direct_samples": 0.0,
            "share_credit_direct_positive_rate": 0.0,
            "share_credit_direct_grad_norm": 0.0,
        }
        share_credit_update_epochs = int(train_cfg.get("share_credit_update_epochs", 0))
        if share_credit_update_epochs > 0:
            direct_share_credit_stats = policy.share_credit_update(
                obs=batch["obs"],
                targets=batch["share_credit_targets"],
                weights=batch["share_credit_weights"],
                learning_rate=float(train_cfg.get("share_credit_update_learning_rate", train_cfg["learning_rate"])),
                epochs=share_credit_update_epochs,
                minibatch_size=int(train_cfg.get("share_credit_update_minibatch_size", train_cfg["minibatch_size"])),
                max_grad_norm=float(train_cfg.get("share_credit_update_max_grad_norm", train_cfg["max_grad_norm"])),
                trainable_param_group=train_cfg.get("share_credit_update_trainable_param_group"),
            )
        auxiliary_bc_stats = {"bc_loss": 0.0, "bc_accuracy": 0.0, "grad_norm": 0.0, "samples": 0}
        auxiliary_bc_every = int(train_cfg.get("auxiliary_bc_every_updates", 0))
        if auxiliary_bc_every > 0 and (update_idx + 1) % auxiliary_bc_every == 0:
            auxiliary_bc_stats = auxiliary_bc_update(
                policy=policy,
                dataset=auxiliary_bc_dataset,
                train_cfg=train_cfg,
            )
        row = {
            "update": update_idx,
            "seed": seed,
            "condition": env.condition,
            "episode_return": float(np.mean([item["episode_return"] for item in metrics])),
            "mean_lifetime": float(np.mean([item["mean_lifetime"] for item in metrics])),
            "death_rate": float(np.mean([item["death_rate"] for item in metrics])),
            "mean_energy": float(np.mean([item["mean_energy"] for item in metrics])),
            "share_rate": float(np.mean([item["share_rate"] for item in metrics])),
            "forage_rate": float(np.mean([item["forage_rate"] for item in metrics])),
            "entropy": float(np.mean([item["entropy"] for item in metrics])),
            "mean_abs_energy_error": float(np.mean([item["mean_abs_energy_error"] for item in metrics])),
            "policy_loss": float(update_stats["policy_loss"]),
            "value_loss": float(update_stats["value_loss"]),
            "grad_norm": float(update_stats["grad_norm"]),
            "share_credit_loss": float(update_stats["share_credit_loss"]),
            "share_credit_samples": float(update_stats["share_credit_samples"]),
            "share_credit_positive_rate": float(update_stats["share_credit_positive_rate"]),
            "share_credit_direct_loss": float(direct_share_credit_stats["share_credit_direct_loss"]),
            "share_credit_direct_samples": float(direct_share_credit_stats["share_credit_direct_samples"]),
            "share_credit_direct_positive_rate": float(direct_share_credit_stats["share_credit_direct_positive_rate"]),
            "share_credit_direct_grad_norm": float(direct_share_credit_stats["share_credit_direct_grad_norm"]),
            "aux_bc_loss": float(auxiliary_bc_stats["bc_loss"]),
            "aux_bc_accuracy": float(auxiliary_bc_stats["bc_accuracy"]),
            "aux_bc_grad_norm": float(auxiliary_bc_stats["grad_norm"]),
            "aux_bc_samples": float(auxiliary_bc_stats["samples"]),
        }
        rows.append(row)

    checkpoint = build_checkpoint_payload(policy=policy, env=env, config=config, seed=seed, update=len(rows) - 1)
    save_pickle(output_dir / "latest_checkpoint.pkl", checkpoint)
    write_csv(output_dir / "training_log.csv", rows)
    save_json(output_dir / "warmstart_summary.json", warmstart_stats)
    if init_checkpoint_info is not None:
        summary = {"seed": seed}
        summary.update(init_checkpoint_info)
        save_json(output_dir / "init_checkpoint_summary.json", summary)
    if warmstart_eval_summary is not None:
        save_json(output_dir / "warmstart_eval_summary.json", warmstart_eval_summary)
    return {
        "policy": policy,
        "training_rows": rows,
        "warmstart": warmstart_stats,
        "warmstart_eval": warmstart_eval_summary,
        "init_checkpoint_path": None if init_checkpoint_info is None else init_checkpoint_info["checkpoint_path"],
    }


def evaluate_policy_and_baseline(
    config: Dict,
    seed: int,
    output_dir: Path,
    policy: SimpleActorCriticPolicy,
    eval_episodes: int,
) -> Dict[str, object]:
    env = ViabilityWorldMinimal(seed=seed, **config["env"])
    evaluation_mode = resolve_evaluation_mode(config)
    learned_rows, learned_pairs, learned_summary = run_evaluation(
        env=env,
        seed=seed,
        episodes=eval_episodes,
        rng=np.random.RandomState(seed + 50_000),
        policy=policy,
        evaluation_mode=evaluation_mode,
    )
    baseline_env = ViabilityWorldMinimal(seed=seed, **config["env"])
    random_rows, _, random_summary = run_evaluation(
        env=baseline_env,
        seed=seed,
        episodes=eval_episodes,
        rng=np.random.RandomState(seed + 60_000),
        scripted_policy_name="random",
        evaluation_mode=evaluation_mode,
    )
    for row in learned_rows:
        row["policy_name"] = "learned"
    for row in random_rows:
        row["policy_name"] = "random"
    learned_summary["policy_name"] = "learned"
    random_summary["policy_name"] = "random"
    write_csv(output_dir / "episode_metrics.csv", learned_rows + random_rows)
    write_csv(output_dir / "pairwise_rollouts.csv", learned_pairs)
    save_json(output_dir / "evaluation_summary.json", {"learned": learned_summary, "random": random_summary})
    return {
        "episode_rows": learned_rows + random_rows,
        "pairwise_rows": learned_pairs,
        "learned_summary": learned_summary,
        "random_summary": random_summary,
    }


def run_suite(config_paths: Dict[str, Path], seeds: List[int], eval_episodes: int, output_dir: Path) -> Dict[str, object]:
    all_episode_rows: List[Dict[str, object]] = []
    all_pairwise_rows: List[Dict[str, object]] = []
    training_logs: List[pd.DataFrame] = []
    per_seed_summaries: List[Dict[str, object]] = []

    for condition, config_path in config_paths.items():
        config = load_config(config_path)
        for seed in seeds:
            seed_dir = ensure_dir(output_dir / condition / f"seed_{seed}")
            config = json.loads(json.dumps(config))
            config["seed"] = seed
            result = train_one_run(config=config, seed=seed, output_dir=seed_dir)
            policy = result["policy"]
            training_logs.append(pd.DataFrame(result["training_rows"]))
            evaluation = evaluate_policy_and_baseline(
                config=config,
                seed=seed,
                output_dir=seed_dir,
                policy=policy,
                eval_episodes=eval_episodes,
            )
            all_episode_rows.extend(evaluation["episode_rows"])
            all_pairwise_rows.extend(evaluation["pairwise_rows"])
            per_seed_summaries.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "learned_mean_lifetime": evaluation["learned_summary"]["mean_lifetime"],
                    "random_mean_lifetime": evaluation["random_summary"]["mean_lifetime"],
                    "learned_mean_abs_energy_error": evaluation["learned_summary"]["mean_abs_energy_error"],
                    "random_mean_abs_energy_error": evaluation["random_summary"]["mean_abs_energy_error"],
                    "learned_share_rate": evaluation["learned_summary"]["share_rate"],
                    "random_share_rate": evaluation["random_summary"]["share_rate"],
                }
            )

    all_episode_df = pd.DataFrame(all_episode_rows)
    all_pairwise_df = pd.DataFrame(all_pairwise_rows)
    training_df = pd.concat(training_logs, ignore_index=True)
    coupling_df = compute_coupling_table(
        pairwise_df=all_pairwise_df,
        episode_df=all_episode_df[all_episode_df["policy_name"] == "learned"],
    )
    write_csv(output_dir / "all_episode_metrics.csv", all_episode_rows)
    write_csv(output_dir / "all_pairwise_rollouts.csv", all_pairwise_rows)
    training_df.to_csv(output_dir / "all_training_logs.csv", index=False)
    coupling_df.to_csv(output_dir / "coupling_summary.csv", index=False)
    pd.DataFrame(per_seed_summaries).to_csv(output_dir / "seed_training_comparison.csv", index=False)
    return {
        "episode_df": all_episode_df,
        "pairwise_df": all_pairwise_df,
        "training_df": training_df,
        "coupling_df": coupling_df,
        "seed_df": pd.DataFrame(per_seed_summaries),
    }


def run_interventions(config_paths: Dict[str, Path], coupling_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    for condition, config_path in config_paths.items():
        config = load_config(config_path)
        candidates = coupling_df[coupling_df["condition"] == condition].dropna(subset=["C_policy_alive"]).sort_values("C_policy_alive")
        if candidates.empty:
            continue
        median_idx = len(candidates) // 2
        seed = int(candidates.iloc[median_idx]["seed"])
        checkpoint_path = output_dir / condition / f"seed_{seed}" / "latest_checkpoint.pkl"
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        payload["seed"] = seed
        env = ViabilityWorldMinimal(seed=seed, **payload["env"])
        policy_payload = checkpoint_path
        from train.evaluate import build_policy_from_checkpoint

        policy, _ = build_policy_from_checkpoint(policy_payload, env.observation_dim, env.action_space_n)
        distressed_energy = env.death_threshold + 0.1 * max(1e-8, env.setpoint - env.death_threshold)
        result = compute_interventional_coupling(
            env=env,
            policy=policy,
            seed=seed,
            episodes=8,
            horizon=5,
            sample_limit=80,
            distressed_energy=distressed_energy,
            setpoint_energy=env.setpoint,
        )
        result["summary"]["selected_seed"] = seed
        rows.append(result["summary"])
        pd.DataFrame(result["samples"]).to_csv(output_dir / f"intervention_samples_{condition}.csv", index=False)
    intervention_df = pd.DataFrame(rows)
    intervention_df.to_csv(output_dir / "intervention_summary.csv", index=False)
    return intervention_df


def write_day14_memo(output_dir: Path, suite: Dict[str, object], intervention_df: pd.DataFrame) -> None:
    coupling_df = suite["coupling_df"]
    seed_df = suite["seed_df"]

    condition_means = coupling_df.groupby("condition").mean(numeric_only=True)
    c_floor = float(condition_means.loc["independent", "C_policy_alive"]) if "independent" in condition_means.index else float("nan")
    c_shared = float(condition_means.loc["shared_regen", "C_policy_alive"]) if "shared_regen" in condition_means.index else float("nan")
    c_ceiling = float(condition_means.loc["hardcoded", "C_policy_alive"]) if "hardcoded" in condition_means.index else float("nan")
    denom = c_ceiling - c_floor if np.isfinite(c_ceiling) and np.isfinite(c_floor) else float("nan")
    g_shared = float(
        coupling_df[coupling_df["condition"] == "shared_regen"]["G_shared"].dropna().mean()
    ) if "G_shared" in coupling_df.columns else float("nan")
    valid_gap = np.isfinite(denom) and denom > 1e-8

    learned_beats_random = seed_df[seed_df["condition"] == "independent"]
    lifetime_ratio = float(
        (learned_beats_random["learned_mean_lifetime"] / learned_beats_random["random_mean_lifetime"]).mean()
    ) if not learned_beats_random.empty else float("nan")

    lines = [
        "# Day 14 Decision Memo: Shared Regeneration Functional Coupling",
        "",
        "## 1. What We Built",
        "",
        "- One-variable energy world with food-only ecology and a single `share` rescue action.",
        "- Three conditions: independent floor, shared regeneration, and hardcoded coupling ceiling.",
        "- Shared-policy PPO/IPPO-style training with stochastic evaluation rollouts for coupling estimation.",
        "- Binned JSD coupling estimator on saved pairwise rollout logs.",
        "- Counterfactual partner-energy intervention estimator using full state cloning.",
        "",
        "## 2. Main Empirical Result",
        "",
        f"- `C_floor = {c_floor:.4f}`",
        f"- `C_shared = {c_shared:.4f}`",
        f"- `C_ceiling = {c_ceiling:.4f}`",
        f"- `G_shared = {g_shared:.4f}`" if valid_gap and np.isfinite(g_shared) else "- `G_shared` is not interpretable because `C_ceiling <= C_floor`.",
        "",
        "## 3. Did Shared Regeneration Close the Gap?",
        "",
    ]

    if np.isfinite(c_shared) and np.isfinite(c_floor) and c_shared > c_floor and valid_gap:
        lines.append(
            f"Yes. Shared regeneration exceeded the floor with `G_shared = {g_shared:.4f}` under a valid ceiling-floor denominator."
        )
    elif np.isfinite(c_shared) and np.isfinite(c_floor) and c_shared > c_floor:
        lines.append(
            "Shared regeneration exceeded the floor, but the hardcoded ceiling failed to clear the floor, so the emergence-gap denominator is invalid."
        )
    else:
        lines.append("No. Shared regeneration did not produce a reliable increase over the independent floor in this run.")

    lines.extend(["", "## 4. Did the Intervention Support the Causal Story?", ""])
    if not intervention_df.empty:
        ordered = intervention_df.set_index("condition")["C_intervention"].to_dict()
        lines.append(
            f"Observed interventional JSDs: floor={ordered.get('independent', float('nan')):.4f}, "
            f"shared={ordered.get('shared_regen', float('nan')):.4f}, "
            f"ceiling={ordered.get('hardcoded', float('nan')):.4f}."
        )
    else:
        lines.append("Interventions did not complete, so the causal check remains unresolved.")

    lines.extend(
        [
            "",
            "## 5. What Failed?",
            "",
            "- The scripted calibration heuristics were not universally aligned with the intended survival ordering, so environment tuning mattered.",
            "- This PPO harness is intentionally lightweight and may underperform a production MAPPO/IPPO implementation.",
            "- Coupling estimates remain seed-sensitive at small sample counts.",
            "",
            "## 6. Decision",
            "",
        ]
    )

    if np.isfinite(c_shared) and np.isfinite(c_floor) and np.isfinite(c_ceiling) and c_shared > c_floor and c_ceiling > c_floor:
        lines.append("Decision A: Continue to Paper 1.")
    elif np.isfinite(c_ceiling) and np.isfinite(c_floor) and c_ceiling > c_floor:
        lines.append("Decision B: Redesign environment.")
    elif np.isfinite(lifetime_ratio) and lifetime_ratio >= 1.0:
        lines.append("Decision C: Redesign training/action structure.")
    else:
        lines.append("Decision D: Stop this formulation until viability learning is fixed.")

    lines.extend(
        [
            "",
            "## 7. Immediate Next Step",
            "",
            "- If continuing: increase seeds and evaluation episodes, then tighten the coupling and intervention confidence intervals.",
            "- If redesigning: adjust scarcity/encounter-rate/share parameters before rerunning the full suite.",
        ]
    )
    (output_dir / "DAY14_DECISION_MEMO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the main multi-seed Paper 1 suite.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--independent-config", required=True)
    parser.add_argument("--shared-config", required=True)
    parser.add_argument("--hardcoded-config", required=True)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    config_paths = {
        "independent": Path(args.independent_config),
        "shared_regen": Path(args.shared_config),
        "hardcoded": Path(args.hardcoded_config),
    }

    suite = run_suite(config_paths=config_paths, seeds=seeds, eval_episodes=args.eval_episodes, output_dir=output_dir)
    intervention_df = run_interventions(config_paths=config_paths, coupling_df=suite["coupling_df"], output_dir=output_dir)
    write_day14_memo(output_dir=output_dir, suite=suite, intervention_df=intervention_df)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "coupling_rows": len(suite["coupling_df"]),
                "intervention_rows": len(intervention_df),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
