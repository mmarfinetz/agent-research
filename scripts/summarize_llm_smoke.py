"""Summarise an LLM lineage run's logs (pipeline checks only, not behavioural findings).

Usage: ``python scripts/summarize_llm_smoke.py runs/v2_2/llm_lora_smoke``

Prints JSON: births, highest generation, parent-child adapter L2 distances, mean
label-token probability mass, mean action entropy, label-mass quantiles.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def read(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(run_dir: Path) -> dict:
    births = read(run_dir / "births.csv")
    lineage = read(run_dir / "lineage.csv")
    policy = read(run_dir / "policy.csv")
    genomes = read(run_dir / "genomes.csv") if (run_dir / "genomes.csv").exists() else []
    dists = [float(g["dist_to_parent"]) for g in genomes if g["dist_to_parent"] != ""]
    mass = np.array([float(r["label_mass"]) for r in policy if r["label_mass"] != ""])
    ent = np.array([float(r["entropy"]) for r in policy])
    out = {
        "run_dir": str(run_dir),
        "agent_steps": len(policy),
        "births": len(births),
        "agents_ever": len(lineage),
        "highest_generation": max(int(r["generation"]) for r in lineage) if lineage else None,
        "parent_child_l2": {"n": len(dists), "min": min(dists) if dists else None,
                            "mean": float(np.mean(dists)) if dists else None, "max": max(dists) if dists else None},
        "mean_label_mass": float(mass.mean()) if mass.size else None,
        "label_mass_quantiles": {q: float(np.quantile(mass, q)) for q in (0.01, 0.1, 0.5)} if mass.size else None,
        "mean_action_entropy_nats": float(ent.mean()) if ent.size else None,
    }
    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        out["run_summary"] = json.loads(summary_path.read_text())
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=1))
