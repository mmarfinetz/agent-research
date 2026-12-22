"""Compare behaviour-cloning adapters trained for different numbers of epochs.

Inputs: for each adapter, its ``bc_metrics.json`` (from ``analysis/llm_bc_train.py``) and a competence-probe
summary (``<tag>_summary.json`` from ``analysis/llm_competence_probe.py --founder-base <adapter>``, which
scores the adapter as model ``bc``). Prints and writes a table: validation cross-entropy, legal-argmax
accuracy overall and by action category (``move_toward_food`` first), label mass, and on the probe states
P(forage | food), P(toward | move), P(reproduce | legal) and label mass of the adapter.

Usage: ``python analysis/bc_epochs_report.py e1=<adapter_dir>:<probe_summary>[:<reproduce_set_summary>] e2=... --out <csv>``

With the optional reproduce-set summary (``states_reproduce.json``), P(reproduce | legal) is also reported
on those states. The 200-state set has few reproduce-legal states: 7 in the c044_r08 set.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CATS = ("move_toward_food", "forage_on_food", "reproduce", "wait", "move_other", "signal")


def row_for(name: str, adapter: Path, probe: Path, repro: Path = None) -> dict:
    m = json.loads((adapter / "bc_metrics.json").read_text())
    v = m["val_after"]
    out = {"adapter": name, "epochs": m.get("epochs"), "train_seconds": m.get("train_seconds"),
           "val_cross_entropy": v["cross_entropy"], "val_accuracy": v["legal_argmax_accuracy"],
           "val_label_mass": v["mean_label_mass"]}
    for c in CATS:
        out[f"val_acc_{c}"] = v["accuracy_by_category"].get(c, {}).get("accuracy")
    if probe and probe.exists():
        p = json.loads(probe.read_text())["models"]["bc"]
        out.update({"probe_p_forage_given_food": p["p_forage_given_food_own"],
                    "probe_p_toward_given_move": p["p_toward_given_move"],
                    "probe_uniform_move_baseline": p["chance"]["p_toward_given_uniform_over_legal_moves"],
                    "probe_p_reproduce_given_legal": p["p_reproduce_given_legal"],
                    "probe_label_mass": p["label_mass_mean"], "probe_n_reproduce_legal": p["n_reproduce_legal"]})
    if repro and repro.exists():
        q = json.loads(repro.read_text())["models"]["bc"]
        out.update({"repro_set_p_reproduce_given_legal": q["p_reproduce_given_legal"],
                    "repro_set_n_states": q["n_reproduce_legal"],
                    "repro_set_chance": q["chance"]["p_reproduce_given_legal"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+", help="name=<adapter_dir>:<probe_summary.json>")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = []
    for spec in args.adapters:
        name, rest = spec.split("=", 1)
        adapter, probe, repro = (rest.split(":", 2) + ["", ""])[:3]
        rows.append(row_for(name, Path(adapter), Path(probe) if probe else None, Path(repro) if repro else None))
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
