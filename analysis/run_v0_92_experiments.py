"""Run the v0.92 research-improvement experiments and emit the figure + table.

Two analyses, both trained from scratch with the existing PPO harness (no cached
artifacts exist in the repo):

  #2 Dose-response: sweep the coupling knob ``shared_regen_gamma`` and measure policy
     coupling C_policy per (gamma, seed).  -> figures/figure_dose_response_coupling.png

  #1 Own-state residualization: for a matched independent vs shared(gamma=4) pair,
     report raw C_policy and own-state-residualized C_policy, and how much of the
     shared-minus-independent margin survives.  -> analysis/out/residualized_coupling_table.{csv,md,tex}

Usage:
    python3 analysis/run_v0_92_experiments.py                 # full run, seeds 0-4
    python3 analysis/run_v0_92_experiments.py --seeds 0,1,2   # fewer seeds
    python3 analysis/run_v0_92_experiments.py --quick         # tiny smoke run
    python3 analysis/run_v0_92_experiments.py --skip-train    # re-analyze existing runs
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.coupling import compute_coupling, compute_stratified_coupling

CONFIG_DIR = PROJECT_ROOT / "configs"
GAMMAS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
SHARED_GAMMA_FOR_RESIDUAL = 4.0

# Publication style, mirroring analysis/make_publication_plots.py.
CONDITION_COLORS = {
    "raw": (72, 161, 92),        # green  -> C_policy
    "residualized": (72, 117, 174),  # blue -> own-state-residualized C_policy
    "independent": (120, 120, 120),
}


def _gamma_tag(gamma: float) -> str:
    return str(int(gamma)) if float(gamma).is_integer() else str(gamma).replace(".", "p")


def _dose_config(gamma: float) -> Path:
    return CONFIG_DIR / f"v0_92_doseresponse_gamma{_gamma_tag(gamma)}.yaml"


def _independent_config() -> Path:
    return CONFIG_DIR / "v0_92_residualization_independent.yaml"


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _train_one(args: Tuple[str, int, str, bool]) -> Tuple[str, int, str, int]:
    config_path, seed, output_dir, quick = args
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "train" / "train_ippo.py"),
        "--config", config_path,
        "--seed", str(seed),
        "--output-dir", output_dir,
    ]
    env_extra = {}
    if quick:
        # Shrink via a temp config override written next to the run.
        cfg = json.loads(Path(config_path).read_text())
        cfg["train"]["total_updates"] = 2
        cfg["train"]["warmstart_epochs"] = 2
        cfg["evaluation"]["episodes"] = 3
        tmp = Path(output_dir).with_suffix(".quickcfg.yaml")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(cfg))
        cmd[cmd.index("--config") + 1] = str(tmp)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] {config_path} seed={seed}\n{proc.stderr[-2000:]}\n")
    return (config_path, seed, output_dir, proc.returncode)


def _run_training(jobs: List[Tuple[str, int, str, bool]], workers: int) -> None:
    print(f"Training {len(jobs)} runs with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for config_path, seed, output_dir, rc in pool.map(_train_one, jobs):
            status = "ok" if rc == 0 else f"FAILED(rc={rc})"
            print(f"  [{status}] {Path(config_path).stem} seed={seed}")


# --------------------------------------------------------------------------------------
# Coupling computation
# --------------------------------------------------------------------------------------

def _load_pairwise(output_dir: str) -> Optional[pd.DataFrame]:
    csv_path = Path(output_dir) / "final_eval_pairwise_rollouts.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def _coupling_pair(df: pd.DataFrame) -> Tuple[float, float]:
    """Return (raw C_policy_alive, own-state-residualized C_policy)."""
    raw = compute_coupling(
        df, action_source="policy_probs", filter_alive_i=True, filter_alive_j=True,
    )
    residual = compute_stratified_coupling(df)
    return float(raw), float(residual)


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = [rng.choice(values, size=values.size, replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def compute_dose_response(runs_dir: Path, seeds: List[int]) -> pd.DataFrame:
    rows = []
    for gamma in GAMMAS:
        for seed in seeds:
            out = runs_dir / f"dose_gamma{_gamma_tag(gamma)}_seed{seed}"
            df = _load_pairwise(str(out))
            if df is None:
                print(f"  missing run: {out}")
                continue
            raw, residual = _coupling_pair(df)
            rows.append({"gamma": gamma, "seed": seed,
                         "C_policy": raw, "C_policy_residualized": residual})
    return pd.DataFrame(rows)


def compute_residualization_table(runs_dir: Path, seeds: List[int]) -> pd.DataFrame:
    """Independent vs shared(gamma=4): raw and residualized coupling per seed."""
    rows = []
    for seed in seeds:
        arms = {
            "independent": runs_dir / f"residual_independent_seed{seed}",
            "shared_regen": runs_dir / f"dose_gamma{_gamma_tag(SHARED_GAMMA_FOR_RESIDUAL)}_seed{seed}",
        }
        for condition, out in arms.items():
            df = _load_pairwise(str(out))
            if df is None:
                print(f"  missing run: {out}")
                continue
            raw, residual = _coupling_pair(df)
            rows.append({"condition": condition, "seed": seed,
                         "C_policy": raw, "C_policy_residualized": residual})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Outputs: table + figure
# --------------------------------------------------------------------------------------

def write_residualization_table(per_seed: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = (per_seed.groupby("condition")[["C_policy", "C_policy_residualized"]]
           .mean().reindex(["independent", "shared_regen"]))
    per_seed.to_csv(out_dir / "residualized_coupling_per_seed.csv", index=False)
    agg.to_csv(out_dir / "residualized_coupling_table.csv")

    ind, sha = agg.loc["independent"], agg.loc["shared_regen"]
    raw_margin = sha["C_policy"] - ind["C_policy"]
    res_margin = sha["C_policy_residualized"] - ind["C_policy_residualized"]
    surviving = (res_margin / raw_margin) if abs(raw_margin) > 1e-9 else float("nan")

    # Markdown
    md = [
        "# Own-state-residualized policy coupling (independent vs shared, gamma=4)",
        "",
        "| Condition | raw C_policy | residualized C_policy |",
        "|---|---|---|",
        f"| Independent | {ind['C_policy']:.4f} | {ind['C_policy_residualized']:.4f} |",
        f"| Shared regeneration | {sha['C_policy']:.4f} | {sha['C_policy_residualized']:.4f} |",
        f"| **Shared - Independent margin** | **{raw_margin:+.4f}** | **{res_margin:+.4f}** |",
        "",
        f"Fraction of the raw shared-minus-independent margin surviving own-state "
        f"residualization: **{surviving:.1%}**.",
        "",
        "Residualized C_policy stratifies each ordered pair's low- vs near-setpoint "
        "partner-energy comparison within bins of the actor's own energy and own local "
        "food, holding the actor's own observable state fixed.",
    ]
    (out_dir / "residualized_coupling_table.md").write_text("\n".join(md) + "\n")

    # LaTeX
    tex = [
        r"\begin{table}[H]", r"\centering",
        r"\begin{tabular}{lcc}", r"\toprule",
        r"Condition & raw $C_{\mathrm{policy}}$ & residualized $C_{\mathrm{policy}}$ \\",
        r"\midrule",
        f"Independent & {ind['C_policy']:.4f} & {ind['C_policy_residualized']:.4f} \\\\",
        f"Shared regeneration & {sha['C_policy']:.4f} & {sha['C_policy_residualized']:.4f} \\\\",
        f"Shared $-$ Independent & {raw_margin:+.4f} & {res_margin:+.4f} \\\\",
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Own-state-residualized policy coupling. The residualized column holds "
        r"the actor's own energy and own local food fixed by stratification; "
        f"{surviving:.0%} of the raw shared-minus-independent margin survives.}}",
        r"\label{tab:residualized-coupling}", r"\end{table}",
    ]
    (out_dir / "residualized_coupling_table.tex").write_text("\n".join(tex) + "\n")

    print("\n=== Residualization table ===")
    print(agg.to_string())
    print(f"raw margin={raw_margin:+.4f}  residualized margin={res_margin:+.4f}  "
          f"surviving={surviving:.1%}")
    return agg


def make_dose_response_figure(dose: pd.DataFrame, fig_path: Path) -> None:
    import os
    cache_dir = PROJECT_ROOT / ".matplotlib-cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
    })

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    fig.patch.set_facecolor("white")

    def _series(col, key, label, marker, linestyle):
        color = tuple(c / 255 for c in CONDITION_COLORS[key])
        gammas, means, los, his = [], [], [], []
        for gamma in GAMMAS:
            vals = dose.loc[dose["gamma"] == gamma, col].to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            lo, hi = _bootstrap_ci(vals)
            gammas.append(gamma); means.append(vals.mean()); los.append(lo); his.append(hi)
            # per-seed points
            ax.scatter([gamma] * vals.size, vals, s=16, color=color, alpha=0.28,
                       edgecolors="none", zorder=2)
        gammas = np.array(gammas)
        ax.fill_between(gammas, los, his, color=color, alpha=0.15, zorder=1)
        ax.plot(gammas, means, marker=marker, linestyle=linestyle, color=color,
                linewidth=1.8, markersize=6, markeredgecolor="#202020",
                markeredgewidth=0.7, label=label, zorder=3)

    _series("C_policy", "raw", r"Raw $C_{\mathrm{policy}}$", "o", "-")
    _series("C_policy_residualized", "residualized",
            r"Own-state-residualized $C_{\mathrm{policy}}$", "s", "--")

    ax.axvline(0.0, color="#bbbbbb", linewidth=1.0, linestyle=":", zorder=0)
    ax.annotate("independent-\nequivalent", xy=(0.0, ax.get_ylim()[1]),
                xytext=(0.15, 0.94), textcoords="axes fraction",
                fontsize=7.5, color="#666666", va="top")
    ax.set_xlabel(r"Ecological coupling strength  $\gamma$  (shared_regen_gamma)")
    ax.set_ylabel(r"Policy coupling  $C_{\mathrm{policy}}$")
    ax.set_title("Policy coupling scales with ecological coupling strength",
                 loc="left", fontweight="bold")
    ax.set_xticks(GAMMAS)
    ax.grid(True, color="#dedede", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {fig_path}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs" / "v0_92"))
    parser.add_argument("--figures-dir", default=str(PROJECT_ROOT / "figures"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "analysis" / "out"))
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        jobs: List[Tuple[str, int, str, bool]] = []
        for gamma in GAMMAS:
            cfg = str(_dose_config(gamma))
            for seed in seeds:
                out = str(runs_dir / f"dose_gamma{_gamma_tag(gamma)}_seed{seed}")
                jobs.append((cfg, seed, out, args.quick))
        indep_cfg = str(_independent_config())
        for seed in seeds:
            out = str(runs_dir / f"residual_independent_seed{seed}")
            jobs.append((indep_cfg, seed, out, args.quick))
        _run_training(jobs, workers=args.workers)

    dose = compute_dose_response(runs_dir, seeds)
    dose.to_csv(runs_dir / "dose_response_coupling.csv", index=False)
    print("\n=== Dose-response (mean C_policy by gamma) ===")
    print(dose.groupby("gamma")[["C_policy", "C_policy_residualized"]].mean().to_string())

    per_seed = compute_residualization_table(runs_dir, seeds)
    write_residualization_table(per_seed, Path(args.out_dir))

    make_dose_response_figure(dose, Path(args.figures_dir) / "figure_dose_response_coupling.png")


if __name__ == "__main__":
    main()
