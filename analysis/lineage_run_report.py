"""Per-run ecology report for lineage runs written by ``agents.runner`` (scripted or LLM policies).

For each run directory (``steps.csv``, ``lineage.csv``, ``birth_failures.csv``, ``run_summary.json`` and a
``config.json`` copy of the run's config) reports:
* steps executed, mean live agents, fraction of steps with the population at ``max_population``;
* births, births per 1,000 steps, birth failures by reason (``low_energy``, ``cooldown``,
  ``insufficient_after_costs``, ``no_slot``, ``no_free_cell``);
* deaths by cause (starvation, age), highest generation, extinction;
* wall-clock seconds, agent-steps and seconds per agent-step (from ``run_summary.json``).
Writes ``--out`` (CSV) and prints JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

REASONS = ("low_energy", "cooldown", "insufficient_after_costs", "no_slot", "no_free_cell")


def read(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def report(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    cap = int(cfg["env"]["max_population"])
    steps = read(run_dir / "steps.csv")
    live = Counter(int(r["global_step"]) for r in steps)
    n_steps = len(live)
    lineage = read(run_dir / "lineage.csv")
    births = read(run_dir / "births.csv")
    fails = read(run_dir / "birth_failures.csv") if (run_dir / "birth_failures.csv").exists() else []
    summary = json.loads((run_dir / "run_summary.json").read_text()) if (run_dir / "run_summary.json").exists() else {}
    deaths = Counter(r.get("death_cause") or "" for r in lineage if r["death_step"] not in ("", None))
    reasons = Counter(r["reason"] for r in fails)
    out = {
        "run": run_dir.name, "max_population": cap, "steps": n_steps,
        "mean_live": sum(live.values()) / n_steps if n_steps else 0.0,
        "frac_steps_at_cap": sum(1 for v in live.values() if v >= cap) / n_steps if n_steps else 0.0,
        "births": len(births), "births_per_1000_steps": 1000.0 * len(births) / n_steps if n_steps else 0.0,
        "birth_failures": len(fails), **{f"birth_fail_{k}": int(reasons.get(k, 0)) for k in REASONS},
        "deaths_starvation": int(deaths.get("starvation", 0)), "deaths_age": int(deaths.get("age", 0)),
        "deaths_other": int(sum(v for k, v in deaths.items() if k not in ("starvation", "age"))),
        "highest_generation": max(int(r["generation"]) for r in lineage) if lineage else 0,
        "extinct": bool(summary.get("extinct", False)),
        "wall_seconds": summary.get("wall_seconds"), "agent_steps": summary.get("agent_steps", len(steps)),
        "seconds_per_agent_step": summary.get("seconds_per_agent_step"),
    }
    unknown = set(reasons) - set(REASONS)
    if unknown:
        out["birth_fail_unknown_reasons"] = sorted(unknown)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = [report(Path(r)) for r in args.runs]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
