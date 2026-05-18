from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.viability_world import ViabilityWorldMinimal
from PIL import Image, ImageDraw, ImageFont
from metrics.coupling import compute_coupling_table
from train.common import ensure_dir, load_config

CONDITION_ORDER = ["independent", "shared_regen", "hardcoded"]
WINDOWS: Sequence[Tuple[str, int, int]] = (
    ("steps_0_500", 1, 500),
    ("steps_50_250", 50, 250),
    ("steps_100_400", 100, 400),
)
CONFIG_PATHS = {
    "independent": PROJECT_ROOT / "configs" / "v0_46_independent_patchscope_pairedga_candidate003_contextjoint.yaml",
    "shared_regen": PROJECT_ROOT / "configs" / "v0_45_shared_regen_patchscope_pairedga_candidate003_contextjoint.yaml",
    "hardcoded": PROJECT_ROOT / "configs" / "v0_47_hardcoded_patchscope_pairedga_candidate003_ceilingrescue_alpha8.yaml",
}


def resolve_train_dir(condition: str, seed: int) -> Path:
    if condition == "shared_regen":
        prefix = "v0_45_shared_candidate003"
    elif condition == "independent":
        prefix = "v0_41_independent_top" if seed <= 2 else "v0_46_independent_candidate003"
    else:
        prefix = "v0_43_hardcoded_top" if seed <= 2 else "v0_47_hardcoded_candidate003"
    return PROJECT_ROOT / "runs" / f"{prefix}_seed{int(seed)}"


def resolve_eval_dir(condition: str, seed: int) -> Path:
    if condition == "shared_regen":
        return PROJECT_ROOT / "runs" / f"v0_45_eval100_shared_candidate003_seed{int(seed)}"
    if condition == "independent":
        if seed <= 2:
            return PROJECT_ROOT / "runs" / f"v0_41_eval100_independent_top_seed{int(seed)}"
        return PROJECT_ROOT / "runs" / f"v0_46_eval100_independent_candidate003_seed{int(seed)}"
    if seed <= 2:
        return PROJECT_ROOT / "runs" / f"v0_43_eval100_hardcoded_top_seed{int(seed)}"
    return PROJECT_ROOT / "runs" / f"v0_47_eval100_hardcoded_candidate003_seed{int(seed)}"


def _load_rows(paths: Iterable[Path], filename: str) -> pd.DataFrame:
    frames = []
    for path in paths:
        csv_path = path / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing required artifact: {csv_path}")
        frames.append(pd.read_csv(csv_path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _subset_window(df: pd.DataFrame, step_min: int, step_max: int) -> pd.DataFrame:
    subset = df[df["timestep"] >= int(step_min)]
    subset = subset[subset["timestep"] <= int(step_max)]
    return subset.copy()


def _compute_eval_coupling(eval_dir: Path) -> pd.DataFrame:
    summary_path = eval_dir / "coupling_summary.csv"
    if summary_path.exists():
        return pd.read_csv(summary_path)
    pairwise_df = pd.read_csv(eval_dir / "pairwise_rollouts.csv")
    episode_df = pd.read_csv(eval_dir / "episode_metrics.csv")
    coupling_df = compute_coupling_table(pairwise_df=pairwise_df, episode_df=episode_df)
    coupling_df.to_csv(summary_path, index=False)
    return coupling_df


def _compute_eval_window_coupling(eval_dir: Path) -> pd.DataFrame:
    pairwise_df = pd.read_csv(eval_dir / "pairwise_rollouts.csv")
    rows = []
    for label, step_min, step_max in WINDOWS:
        coupling_df = compute_coupling_table(pairwise_df=_subset_window(pairwise_df, step_min=step_min, step_max=step_max))
        if coupling_df.empty:
            continue
        coupling_df["window"] = label
        rows.append(coupling_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _attach_gap_closed(df: pd.DataFrame, group_keys: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df
    result = df.copy()
    pivot = result.pivot_table(index=list(group_keys), columns="condition", values="C_policy_alive", aggfunc="mean")
    gap_rows = []
    for index, row in pivot.iterrows():
        if not {"independent", "shared_regen", "hardcoded"}.issubset(set(row.index)):
            continue
        denom = row["hardcoded"] - row["independent"]
        gap = np.nan if not np.isfinite(denom) or denom <= 1e-8 else (
            (row["shared_regen"] - row["independent"]) / denom
        )
        if not isinstance(index, tuple):
            index = (index,)
        payload = {key: value for key, value in zip(group_keys, index)}
        payload.update({"condition": "shared_regen", "G_shared": float(gap)})
        gap_rows.append(payload)
    if not gap_rows:
        return result
    return result.merge(pd.DataFrame(gap_rows), on=list(group_keys) + ["condition"], how="left")


def promoted_leakage_audit(env_config: Dict[str, object]) -> Dict[str, object]:
    env = ViabilityWorldMinimal(seed=123, **env_config)
    env.reset(seed=123)
    center = env.grid_size // 2
    env.agents[0].position = (center, center)
    env.agents[1].position = (center, min(env.grid_size - 1, center + 1))
    env.agents[2].position = (0, 0)
    env.agents[3].position = (env.grid_size - 1, env.grid_size - 1)
    env.food_active[:, :] = False
    env.food_active[center, center] = True
    env.food_active[center, min(env.grid_size - 1, center + 1)] = True

    env.agents[1].energy = 0.1
    env.agents[2].energy = 0.4
    env.agents[3].energy = 1.2
    obs_a = env.get_observations()[0].copy()

    env.agents[1].energy = 1.4
    env.agents[2].energy = 0.05
    env.agents[3].energy = 0.8
    obs_b = env.get_observations()[0].copy()

    env.agents[1].alive = True
    obs_live = env.get_observations()[0].copy()
    env.agents[1].alive = False
    obs_dead = env.get_observations()[0].copy()

    return {
        "observation_dim": int(env.observation_dim),
        "obs_radius": int(env.obs_radius),
        "partner_energy_max_abs_diff": float(np.max(np.abs(obs_a - obs_b))),
        "partner_energy_leakage_detected": bool(not np.allclose(obs_a, obs_b)),
        "corpse_visibility_change_l1": float(np.sum(np.abs(obs_dead - obs_live))),
        "corpse_visible_only_after_death": bool(np.sum(np.abs(obs_dead - obs_live)) > 0.0),
        "corpse_channel_nonzero_after_death": bool(np.any(obs_dead > obs_live)),
    }


def _condition_color(condition: str) -> str:
    return {
        "independent": "#577590",
        "shared_regen": "#43aa8b",
        "hardcoded": "#f9844a",
    }[condition]


def _default_font(size: int = 16):
    try:
        return ImageFont.truetype("Arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _new_canvas(width: int = 900, height: int = 540) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width, height), "white")
    return image, ImageDraw.Draw(image)


def _draw_axes(draw: ImageDraw.ImageDraw, width: int, height: int, left: int = 80, right: int = 40, top: int = 40, bottom: int = 70) -> Tuple[int, int, int, int]:
    x0, y0 = left, height - bottom
    x1, y1 = width - right, top
    draw.line((x0, y0, x1, y0), fill="black", width=2)
    draw.line((x0, y0, x0, y1), fill="black", width=2)
    return x0, y0, x1, y1


def _save_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def draw_environment_schematic(output_path: Path) -> None:
    image, draw = _new_canvas(900, 420)
    title_font = _default_font(24)
    label_font = _default_font(18)
    draw.text((30, 20), "Environment schematic", fill="black", font=title_font)
    boxes = [
        ((70, 110, 250, 180), "#f4d35e", "Selfish agents"),
        ((350, 110, 550, 180), "#90be6d", "Food resource"),
        ((640, 110, 850, 180), "#4d908e", "Shared regeneration"),
    ]
    for box, color, text in boxes:
        draw.rounded_rectangle(box, radius=16, fill=color, outline="black", width=2)
        draw.text((box[0] + 18, box[1] + 24), text, fill="black", font=label_font)
    draw.line((250, 145, 350, 145), fill="black", width=4)
    draw.polygon([(350, 145), (336, 137), (336, 153)], fill="black")
    draw.line((550, 145, 640, 145), fill="black", width=4)
    draw.polygon([(640, 145), (626, 137), (626, 153)], fill="black")
    draw.line((760, 220, 180, 305), fill="black", width=2)
    draw.text((270, 260), "No direct observation of partner energy", fill="black", font=label_font)
    _save_image(image, output_path)


def plot_training_curve(training_df: pd.DataFrame, output_path: Path) -> None:
    image, draw = _new_canvas()
    width, height = image.size
    x0, y0, x1, y1 = _draw_axes(draw, width, height)
    title_font = _default_font(22)
    label_font = _default_font(16)
    draw.text((width // 2 - 150, 10), "Training sanity on promoted branch", fill="black", font=title_font)
    max_update = max(1, int(training_df["update"].max()))
    max_lifetime = max(1.0, float(training_df["mean_lifetime"].max()))
    def scale_x(value: float) -> float:
        return x0 + (float(value) / max_update) * (x1 - x0)
    def scale_y(value: float) -> float:
        return y0 - (float(value) / max_lifetime) * (y0 - y1)
    for condition in CONDITION_ORDER:
        subset = training_df[training_df["condition"] == condition]
        if subset.empty:
            continue
        grouped = subset.groupby("update")["mean_lifetime"].mean().reset_index()
        points = [(scale_x(row["update"]), scale_y(row["mean_lifetime"])) for _, row in grouped.iterrows()]
        if len(points) >= 2:
            draw.line(points, fill=_condition_color(condition), width=3)
        elif points:
            draw.ellipse((points[0][0] - 3, points[0][1] - 3, points[0][0] + 3, points[0][1] + 3), fill=_condition_color(condition))
        draw.text((x1 - 150, y1 + 20 * CONDITION_ORDER.index(condition)), condition, fill=_condition_color(condition), font=label_font)
    draw.text((width // 2 - 30, height - 35), "Update", fill="black", font=label_font)
    draw.text((10, y1 + 10), "Lifetime", fill="black", font=label_font)
    _save_image(image, output_path)


def plot_coupling_summary(coupling_df: pd.DataFrame, output_path: Path) -> None:
    image, draw = _new_canvas(820, 520)
    width, height = image.size
    x0, y0, x1, y1 = _draw_axes(draw, width, height)
    title_font = _default_font(22)
    label_font = _default_font(16)
    draw.text((width // 2 - 95, 10), "Main coupling result", fill="black", font=title_font)
    x_positions = {condition: x0 + (idx + 0.5) * (x1 - x0) / len(CONDITION_ORDER) for idx, condition in enumerate(CONDITION_ORDER)}
    max_value = max(0.08, float(coupling_df["C_policy_alive"].max()) * 1.1)
    def scale_y(value: float) -> float:
        return y0 - (float(value) / max_value) * (y0 - y1)
    for condition in CONDITION_ORDER:
        subset = coupling_df[coupling_df["condition"] == condition]
        if subset.empty:
            continue
        base_x = x_positions[condition]
        jitter = np.linspace(-18, 18, num=max(1, len(subset)))
        for idx, (_, row) in enumerate(subset.iterrows()):
            cx = base_x + jitter[idx]
            cy = scale_y(row["C_policy_alive"])
            draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=_condition_color(condition), outline="black")
        mean_y = scale_y(float(subset["C_policy_alive"].mean()))
        draw.line((base_x - 28, mean_y, base_x + 28, mean_y), fill="black", width=3)
        draw.text((base_x - 38, y0 + 10), condition, fill="black", font=label_font)
    draw.text((10, y1 + 10), "C_policy_alive", fill="black", font=label_font)
    _save_image(image, output_path)


def plot_gap_closed(coupling_df: pd.DataFrame, output_path: Path) -> None:
    gap_df = coupling_df[coupling_df["condition"] == "shared_regen"].dropna(subset=["G_shared"]).sort_values("seed")
    image, draw = _new_canvas(760, 500)
    width, height = image.size
    x0, y0, x1, y1 = _draw_axes(draw, width, height)
    title_font = _default_font(22)
    label_font = _default_font(16)
    draw.text((width // 2 - 100, 10), "Gap closed on promoted branch", fill="black", font=title_font)
    max_seed = max(1, int(gap_df["seed"].max()) if not gap_df.empty else 1)
    max_gap = max(1.0, float(gap_df["G_shared"].max()) * 1.1 if not gap_df.empty else 1.0)
    def scale_x(value: float) -> float:
        return x0 + (float(value) / max_seed) * (x1 - x0)
    def scale_y(value: float) -> float:
        return y0 - (float(value) / max_gap) * (y0 - y1)
    for _, row in gap_df.iterrows():
        cx = scale_x(row["seed"])
        cy = scale_y(row["G_shared"])
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill="#277da1", outline="black")
    if not gap_df.empty:
        mean_y = scale_y(float(gap_df["G_shared"].mean()))
        draw.line((x0, mean_y, x1, mean_y), fill="black", width=2)
    draw.text((width // 2 - 18, height - 35), "Seed", fill="black", font=label_font)
    draw.text((10, y1 + 10), "G_shared", fill="black", font=label_font)
    _save_image(image, output_path)


def plot_intervention(intervention_df: pd.DataFrame, output_path: Path) -> None:
    image, draw = _new_canvas(760, 500)
    width, height = image.size
    x0, y0, x1, y1 = _draw_axes(draw, width, height)
    title_font = _default_font(22)
    label_font = _default_font(16)
    draw.text((width // 2 - 120, 10), "Counterfactual partner-energy intervention", fill="black", font=title_font)
    ordered = intervention_df.set_index("condition").reindex(CONDITION_ORDER).reset_index()
    max_value = max(0.3, float(ordered["C_intervention"].max()) * 1.1 if not ordered.empty else 0.3)
    bar_width = int((x1 - x0) / (len(CONDITION_ORDER) * 1.8))
    for idx, row in ordered.iterrows():
        center_x = x0 + int((idx + 0.5) * (x1 - x0) / len(CONDITION_ORDER))
        top_y = y0 - int((float(row["C_intervention"]) / max_value) * (y0 - y1))
        draw.rectangle((center_x - bar_width // 2, top_y, center_x + bar_width // 2, y0), fill=_condition_color(row["condition"]), outline="black")
        draw.text((center_x - 38, y0 + 10), row["condition"], fill="black", font=label_font)
    draw.text((10, y1 + 10), "C_intervention", fill="black", font=label_font)
    _save_image(image, output_path)


def build_main_table(coupling_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "condition",
        "seed",
        "C_policy_alive",
        "C_argmax_alive",
        "C_sampled_alive",
        "C_policy_interacting_alive",
        "C_all_pairs",
        "C_interacting_pairs",
        "lifetime_sampled",
        "death_rate_sampled",
        "share_rate_sampled",
        "food_pressure_sampled",
        "mean_abs_energy_error_sampled",
        "G_shared",
    ]
    available = [column for column in columns if column in coupling_df.columns]
    return coupling_df[available].sort_values(["condition", "seed"]).reset_index(drop=True)


def build_condition_means(coupling_df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        "C_policy_alive",
        "C_argmax_alive",
        "C_sampled_alive",
        "C_policy_interacting_alive",
        "C_all_pairs",
        "C_interacting_pairs",
        "lifetime_sampled",
        "death_rate_sampled",
        "share_rate_sampled",
        "food_pressure_sampled",
        "mean_abs_energy_error_sampled",
    ]
    grouped = coupling_df.groupby("condition")[numeric_columns].mean().reindex(CONDITION_ORDER)
    return grouped.reset_index()


def compute_window_robustness(pairwise_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, step_min, step_max in WINDOWS:
        window_df = _subset_window(pairwise_df, step_min=step_min, step_max=step_max)
        coupling_df = compute_coupling_table(pairwise_df=window_df)
        if coupling_df.empty:
            continue
        coupling_df["window"] = label
        rows.append(coupling_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_markdown_summary(
    output_path: Path,
    coupling_df: pd.DataFrame,
    condition_means_df: pd.DataFrame,
    intervention_df: pd.DataFrame,
    leakage_audit: Dict[str, object],
) -> None:
    means = condition_means_df.set_index("condition")
    gap_df = coupling_df[coupling_df["condition"] == "shared_regen"].dropna(subset=["G_shared"])
    g_mean = float(gap_df["G_shared"].mean()) if not gap_df.empty else float("nan")
    invalid_gap_count = int(
        coupling_df[coupling_df["condition"] == "shared_regen"]["G_shared"].isna().sum()
    ) if "G_shared" in coupling_df.columns else 0
    lines = [
        "# Promoted Branch Summary",
        "",
        "## Main Result",
        "",
        f"- `C_floor = {means.loc['independent', 'C_policy_alive']:.4f}`",
        f"- `C_shared = {means.loc['shared_regen', 'C_policy_alive']:.4f}`",
        f"- `C_ceiling = {means.loc['hardcoded', 'C_policy_alive']:.4f}`",
        f"- `G_shared = {g_mean:.4f}`" if np.isfinite(g_mean) else "- `G_shared` invalid because one or more seeds lacked a valid ceiling-floor denominator.",
        f"- `invalid_gap_seeds = {invalid_gap_count}`",
        "",
        "## Intervention",
        "",
    ]
    if not intervention_df.empty:
        ordered = intervention_df.set_index("condition")["C_intervention"].to_dict()
        lines.extend(
            [
                f"- `C_intervention_floor = {ordered.get('independent', float('nan')):.4f}`",
                f"- `C_intervention_shared = {ordered.get('shared_regen', float('nan')):.4f}`",
                f"- `C_intervention_ceiling = {ordered.get('hardcoded', float('nan')):.4f}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Leakage Audit",
            "",
            f"- `partner_energy_leakage_detected = {leakage_audit['partner_energy_leakage_detected']}`",
            f"- `corpse_visible_only_after_death = {leakage_audit['corpse_visible_only_after_death']}`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package promoted-branch figures, tables, and robustness checks.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--intervention-csv", default=str(PROJECT_ROOT / "runs" / "v0_45_interventions_seed1" / "intervention_summary.csv"))
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    tables_dir = ensure_dir(output_dir / "tables")
    robustness_dir = ensure_dir(output_dir / "robustness")

    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    train_dirs = [resolve_train_dir(condition, seed) for condition in CONDITION_ORDER for seed in seeds]
    eval_dirs = [resolve_eval_dir(condition, seed) for condition in CONDITION_ORDER for seed in seeds]

    training_df = _load_rows(train_dirs, "training_log.csv")
    episode_df = _load_rows(eval_dirs, "episode_metrics.csv")
    intervention_df = pd.read_csv(args.intervention_csv) if Path(args.intervention_csv).exists() else pd.DataFrame()
    coupling_df = _attach_gap_closed(
        pd.concat([_compute_eval_coupling(eval_dir) for eval_dir in eval_dirs], ignore_index=True),
        group_keys=["seed"],
    )
    window_df = _attach_gap_closed(
        pd.concat([_compute_eval_window_coupling(eval_dir) for eval_dir in eval_dirs], ignore_index=True),
        group_keys=["window", "seed"],
    )
    condition_means_df = build_condition_means(coupling_df)
    main_table_df = build_main_table(coupling_df)
    window_means_df = (
        window_df.groupby(["window", "condition"], as_index=False)[["C_policy_alive", "C_all_pairs", "C_interacting_pairs"]].mean()
        if not window_df.empty
        else pd.DataFrame()
    )
    leakage_audit = promoted_leakage_audit(load_config(CONFIG_PATHS["shared_regen"])["env"])

    training_df.to_csv(tables_dir / "all_training_logs.csv", index=False)
    episode_df.to_csv(tables_dir / "all_episode_metrics.csv", index=False)
    coupling_df.to_csv(tables_dir / "main_coupling_table.csv", index=False)
    main_table_df.to_csv(tables_dir / "table_1_main_metrics.csv", index=False)
    condition_means_df.to_csv(tables_dir / "condition_means.csv", index=False)
    intervention_df.to_csv(tables_dir / "intervention_summary.csv", index=False)
    window_df.to_csv(robustness_dir / "time_window_coupling.csv", index=False)
    window_means_df.to_csv(robustness_dir / "time_window_means.csv", index=False)
    (robustness_dir / "leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2, sort_keys=True), encoding="utf-8")

    draw_environment_schematic(figures_dir / "figure_1_environment_schematic.png")
    plot_training_curve(training_df=training_df, output_path=figures_dir / "figure_2_training_sanity.png")
    plot_coupling_summary(coupling_df=coupling_df, output_path=figures_dir / "figure_3_main_coupling.png")
    plot_gap_closed(coupling_df=coupling_df, output_path=figures_dir / "figure_4_gap_closed.png")
    if not intervention_df.empty:
        plot_intervention(intervention_df=intervention_df, output_path=figures_dir / "figure_5_intervention.png")

    write_markdown_summary(
        output_path=output_dir / "PROMOTED_BRANCH_SUMMARY.md",
        coupling_df=coupling_df,
        condition_means_df=condition_means_df,
        intervention_df=intervention_df,
        leakage_audit=leakage_audit,
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "figure_count": 5 if not intervention_df.empty else 4,
                "seed_count": len(seeds),
                "coupling_rows": len(coupling_df),
                "window_rows": len(window_df),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
