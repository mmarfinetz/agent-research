"""Step 4, Phase A report (CPU): do notes help children, and does it matter whose note it is?

    python analysis/step4_phase_a_report.py runs/step4_phase_a/seed4* --out runs/step4_phase_a/report

Rule (docs/V2_PARENT_CHILD_MEDIA.md): own above none AND own above shuffled in survival to age 100, each with a 95%
interval above zero. Intervals are over runs, as in the rehearsal that set the number of runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from step4_teach_receiver import first_step  # noqa: E402

AGE = 100
CONTRASTS = (("own", "none"), ("own", "shuffled"), ("shuffled", "none"))
MOVES = {"N": 0, "E": 1, "S": 2, "W": 3}


def read(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def children(run: Path) -> List[Dict[str, object]]:
    """One row per birth whose first 100 steps the run covers. ``eligible``: the parent has a note and a donor exists."""
    horizon = int(json.loads((run / "run_summary.json").read_text())["global_steps"])
    life = {r["uid"]: r for r in read(run / "lineage.csv")}
    founder = {}
    for uid in sorted(life, key=int):
        founder[uid] = founder[life[uid]["parent_uid"]] if life[uid]["parent_uid"] else uid
    out = []
    for n in read(run / "notes.csv"):
        rec = life[n["child_uid"]]
        born, died = int(rec["birth_step"]), rec["death_step"]
        if born > horizon - AGE:
            continue
        out.append({"run": run.name, "uid": n["child_uid"], "arm": n["arm"], "family": founder[n["child_uid"]],
                    "eligible": n["has_note"] == "1" and n["has_donor"] == "1", "has_note": n["has_note"] == "1",
                    "note_true": n["food_there"] == "1", "listed_ok": n["listed_ok"] == "1",
                    "survived": int(died == "" or int(died) - born >= AGE)})
    return out


def interval(diffs: np.ndarray, variances: np.ndarray) -> Dict[str, float]:
    """Mean over runs with a random-effects 95% interval, as in the rehearsal."""
    n, within = len(diffs), variances.mean()
    between = max(0.0, diffs.var(ddof=1) - within) if n > 1 else 0.0
    half = 1.96 * np.sqrt((within + between) / n)
    return {"diff": float(diffs.mean()), "lo": float(diffs.mean() - half), "hi": float(diffs.mean() + half), "runs": n,
            "runs_positive": int((diffs > 0).sum())}


def contrast(rows: Sequence[Dict[str, object]], a: str, b: str, shuffles: int = 2000, seed: int = 0) -> Dict[str, object]:
    d, v, groups = [], [], []
    for run in dict.fromkeys(r["run"] for r in rows):
        x, y = (np.array([r["survived"] for r in rows if r["run"] == run and r["arm"] == arm], dtype=float) for arm in (a, b))
        if len(x) < 2 or len(y) < 2:
            continue
        d.append(x.mean() - y.mean())
        v.append(max(x.var(ddof=1), 1e-3) / len(x) + max(y.var(ddof=1), 1e-3) / len(y))
        groups.append((np.concatenate([x, y]), len(x)))
    out = {"contrast": f"{a} - {b}", **interval(np.array(d), np.array(v))}
    rng, null = np.random.default_rng(seed), np.zeros(shuffles)  # check: arms were drawn at random within runs
    for pooled, k in groups:
        for i in range(shuffles):
            z = rng.permutation(pooled)
            null[i] += (z[:k].mean() - z[k:].mean()) / len(groups)
    out["p_shuffle_one_sided"] = float((np.sum(null >= out["diff"] - 1e-12) + 1) / (shuffles + 1))
    return out


def following(run: Path) -> Dict[str, float]:
    """How often a move takes the note's first step, for steps with a note and no food underfoot."""
    shown = {(r["global_step"], r["uid"]): (int(r["rows"]), int(r["cols"])) for r in read(run / "notes_shown.csv")}
    took = moves = 0
    for r in read(run / "steps.csv"):
        off = shown.get((r["global_step"], r["uid"]))
        if off and r["action_label"] in MOVES:
            moves += 1
            took += MOVES[r["action_label"]] == first_step(*off)
    return {"run": run.name, "moves_with_note": moves, "takes_note_step": took / moves if moves else float("nan")}


def main(argv: Sequence[str] = None) -> Dict[str, object]:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "runs/step4_phase_a/report"))
    args = ap.parse_args(argv)
    dirs = [Path(r) for r in args.runs if (Path(r) / "run_summary.json").exists()]
    rows = [r for d in dirs for r in children(d)]
    use = [r for r in rows if r["eligible"]]
    table = [contrast(use, a, b) for a, b in CONTRASTS]
    noted = [r for r in rows if r["has_note"]]
    result = {
        "runs": [d.name for d in dirs], "births_scored": len(rows), "births_eligible": len(use),
        "survival": {a: float(np.mean([r["survived"] for r in use if r["arm"] == a])) for a in ("none", "shuffled", "own")},
        "contrasts": table, "notes_naming_food": float(np.mean([r["note_true"] for r in noted])) if noted else float("nan"),
        "following": [following(d) for d in dirs],
        "passes": bool(table[0]["lo"] > 0 and table[1]["lo"] > 0),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase_a.json").write_text(json.dumps(result, indent=1))
    with (out / "phase_a_children.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(dirs)} runs, {len(use)} of {len(rows)} births eligible | survival to {AGE}:",
          {k: round(v, 3) for k, v in result["survival"].items()}, "| notes naming food:", round(result["notes_naming_food"], 3))
    for t in table:
        print(f"{t['contrast']:16s} {100 * t['diff']:+6.1f} points [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}]  "
              f"{t['runs_positive']}/{t['runs']} runs  shuffle p = {t['p_shuffle_one_sided']:.4f}")
    print("moves that take the note's step:", [round(f["takes_note_step"], 2) for f in result["following"]])
    print("PHASE A PASSES" if result["passes"] else "PHASE A DOES NOT PASS")
    return result


if __name__ == "__main__":
    main()
