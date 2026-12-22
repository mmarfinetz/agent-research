"""Does the LLM population behave like its scripted BC-teacher proxy? Ecology side by side.

Inputs: LLM lineage-run directories (``agents.runner`` output with ``config.json``; see
``analysis/lineage_run_report.py``) and the proxy's held-out runs on the same config
(``analysis/calibration_v2/round3_teacher/heldout_runs.csv``, rows ``policy == "calibration"``, which for round 3
is the BC-teacher proxy, ``policy_name == "teacherproxy"``).

For each metric (extinction, fraction of steps at the cap, mean live, births per 1,000 steps, starvation share
of deaths, highest generation) reports:
* the LLM value per run, and the mean per founder-sigma group;
* the proxy value for the same seed, and the proxy mean and min-max over all its held-out seeds;
* whether each LLM run falls inside the proxy's min-max range.
Measured values only: the proxy is a different policy, so same-seed pairs share the environment seed (initial
layout and food draws start from the same seed) but not the trajectory.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.lineage_run_report import report  # noqa: E402

METRICS = ("extinct", "frac_steps_at_cap", "mean_live", "births_per_1000_steps", "starvation_share", "highest_generation")


def proxy_table(path: Path, config_id: str) -> pd.DataFrame:
    runs = pd.read_csv(path)
    p = runs[(runs.config_id == config_id) & (runs.policy == "calibration")].copy()
    if "policy_name" in p and not (p.policy_name == "teacherproxy").all():
        raise ValueError(f"{path}: competent-policy rows for {config_id} are not the teacher proxy")
    p["starvation_share"] = p.starvation_deaths / p.deaths.where(p.deaths > 0)
    p["highest_generation"] = p.max_generation
    p["extinct"] = p.extinct.astype(float)
    return p.set_index("seed")[list(METRICS)]


def llm_table(run_dirs) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        r = report(Path(d))
        cfg = json.loads((Path(d) / "config.json").read_text())
        deaths = r["deaths_starvation"] + r["deaths_age"] + r["deaths_other"]
        rows.append({"run": r["run"], "seed": int(cfg["seed"]),
                     "founder_sigma": float(cfg["harness"]["genome"]["founder_sigma"]),
                     "extinct": float(r["extinct"]), "frac_steps_at_cap": r["frac_steps_at_cap"], "mean_live": r["mean_live"],
                     "births_per_1000_steps": r["births_per_1000_steps"],
                     "starvation_share": r["deaths_starvation"] / deaths if deaths else float("nan"),
                     "highest_generation": r["highest_generation"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--proxy-runs", default="analysis/calibration_v2/round3_teacher/heldout_runs.csv")
    ap.add_argument("--config-id", default="c134_r00")
    ap.add_argument("--out", default=None, help="CSV prefix: writes <out>_runs.csv and <out>_summary.csv")
    args = ap.parse_args(argv)
    proxy = proxy_table(PROJECT_ROOT / args.proxy_runs if not Path(args.proxy_runs).is_absolute() else Path(args.proxy_runs),
                        args.config_id)
    llm = llm_table(args.runs)
    for m in METRICS:
        llm[f"proxy_same_seed_{m}"] = llm.seed.map(proxy[m]) if len(proxy) else float("nan")
        llm[f"in_proxy_range_{m}"] = llm[m].between(proxy[m].min(), proxy[m].max())
    summary = []
    for sigma, g in llm.groupby("founder_sigma"):
        for m in METRICS:
            summary.append({"founder_sigma": sigma, "metric": m, "llm_runs": len(g), "llm_mean": g[m].mean(),
                            "llm_min": g[m].min(), "llm_max": g[m].max(),
                            "proxy_same_seeds_mean": g[f"proxy_same_seed_{m}"].mean(),
                            "proxy_all_seeds_mean": proxy[m].mean(), "proxy_all_seeds_min": proxy[m].min(),
                            "proxy_all_seeds_max": proxy[m].max(), "proxy_seeds": len(proxy),
                            "llm_runs_inside_proxy_range": int(g[f"in_proxy_range_{m}"].sum())})
    summary = pd.DataFrame(summary)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        llm.to_csv(f"{args.out}_runs.csv", index=False)
        summary.to_csv(f"{args.out}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
