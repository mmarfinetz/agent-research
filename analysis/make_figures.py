from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd


def draw_environment_schematic(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(0.1, 0.75, "Selfish agents", fontsize=14, bbox={"boxstyle": "round", "fc": "#f4d35e"})
    ax.text(0.45, 0.75, "Food resource", fontsize=14, bbox={"boxstyle": "round", "fc": "#90be6d"})
    ax.text(0.75, 0.75, "Shared regeneration", fontsize=14, bbox={"boxstyle": "round", "fc": "#4d908e"})
    ax.text(0.45, 0.25, "No direct observation\nof partner energy", ha="center", fontsize=13)
    ax.annotate("", xy=(0.42, 0.74), xytext=(0.24, 0.74), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.annotate("", xy=(0.73, 0.74), xytext=(0.56, 0.74), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.annotate("", xy=(0.18, 0.63), xytext=(0.74, 0.38), arrowprops={"arrowstyle": "-|>", "lw": 1.5, "ls": "--"})
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_training_curve(training_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(training_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    for condition, group in df.groupby("condition"):
        ax.plot(group["update"], group["mean_lifetime"], label=condition)
    ax.set_xlabel("Update")
    ax.set_ylabel("Mean lifetime")
    ax.set_title("Training sanity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_coupling_summary(coupling_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(coupling_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    order = ["independent", "shared_regen", "hardcoded"]
    plot_df = df.dropna(subset=["C_all_pairs"])
    ax.scatter(plot_df["condition"], plot_df["C_all_pairs"], alpha=0.7)
    means = plot_df.groupby("condition")["C_all_pairs"].mean().reindex(order)
    ax.plot(order, means.values, color="black", linewidth=2)
    ax.set_ylabel("C_all_pairs")
    ax.set_title("Main coupling result")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_gap_closed(coupling_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(coupling_csv)
    gap_df = df[df["condition"] == "shared_regen"].dropna(subset=["G_shared"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(gap_df["seed"], gap_df["G_shared"], color="#577590")
    ax.axhline(gap_df["G_shared"].mean() if not gap_df.empty else 0.0, color="black", linestyle="--")
    ax.set_xlabel("Seed")
    ax.set_ylabel("G_shared")
    ax.set_title("Emergence gap closed")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_intervention(intervention_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(intervention_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["C_intervention"], bins=15, color="#f28482", edgecolor="black")
    ax.set_xlabel("Counterfactual JSD")
    ax.set_ylabel("Count")
    ax.set_title("Interventional result")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diagnostic figures for the sprint outputs.")
    parser.add_argument("--figures-dir", required=True)
    parser.add_argument("--training-csv")
    parser.add_argument("--coupling-csv")
    parser.add_argument("--intervention-csv")
    args = parser.parse_args()

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    draw_environment_schematic(figures_dir / "figure_1_environment_schematic.png")
    if args.training_csv:
        plot_training_curve(Path(args.training_csv), figures_dir / "figure_2_training_sanity.png")
    if args.coupling_csv:
        plot_coupling_summary(Path(args.coupling_csv), figures_dir / "figure_3_main_coupling.png")
        plot_gap_closed(Path(args.coupling_csv), figures_dir / "figure_4_gap_closed.png")
    if args.intervention_csv:
        plot_intervention(Path(args.intervention_csv), figures_dir / "figure_5_intervention.png")


if __name__ == "__main__":
    main()
