"""Selection on probe-measured behaviour in LLM lineage runs (Price-equation style), from run files only.

Inputs: lineage-run directories, each with ``lineage.csv`` (uid, parent_uid, generation, birth/death steps,
death_cause, genome_id) and ``genome_probs.npz`` (each genome's policy probabilities on the fixed probe states,
from ``analysis/llm_heredity_tv.py --stage score``), plus the probe-state file those scores were made on.

Per genome (one per agent):
* **traits** from its probabilities on the probe states (same definitions as ``llm_competence_probe``):
  ``forage_on_food`` P(F | food on own cell); ``forage_on_food_high_energy`` the same at energy >= 1.2;
  ``wait_high_energy`` P(Z) at energy >= 1.2; ``toward_given_move`` P(move toward nearest visible food | move);
  ``reproduce_given_legal`` P(R | R legal); ``share`` mean P(G); ``move`` mean P(N, E, S or W);
* **fitness**: number of offspring. Only agents whose life ended within the run (death_step set) enter the
  selection estimates; agents alive at the end have incomplete counts. Lifespan is reported as well.

Per run, among completed lives: relative fitness w = offspring / mean offspring; each trait standardized
(z-score) within the run; the **selection differential** S = cov(z, w) (equal to the univariate regression slope
of w on z); the multivariate **selection gradient** beta from regressing w on all standardized traits jointly.
Across runs: mean S per trait with a bootstrap 95% CI resampling runs, and a **permutation p-value** from
shuffling offspring counts among completed lives within each run (the null of no association), using the mean
of S across runs as the statistic.

Founder families. Each run starts from a few founders and descendants inherit almost exactly, so most trait
variation lies *between* founder families, and individuals of one family are not independent. Two further
estimates separate the levels: **within families** (trait relative to its family mean, offspring shuffled only
within families for the p-value), and **between families** (Spearman correlation of each founder's trait with
its family's number of descendants, founders' traits shuffled within runs for the p-value). The individual-level
p-value (``S_perm_p_individuals``) ignores family structure and is anti-conservative; it is reported for
completeness only.

Also per trait: the **parent-offspring regression** slope (pooled over runs; an h^2-type estimate for a single
parent) and the **change across generations** (OLS slope of the trait on generation, per run, then mean and
bootstrap CI). Writes ``selection_genomes.csv``, ``selection_runs.csv`` and ``selection_summary.csv`` to --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRAITS = ("forage_on_food", "forage_on_food_high_energy", "wait_high_energy", "toward_given_move",
          "reproduce_given_legal", "share", "move")
F_ID, G_ID, Z_ID, R_ID = 4, 5, 6, 7


def trait_matrix(probs: np.ndarray, states: Sequence[dict]) -> Dict[str, np.ndarray]:
    """probs: (genomes, states, 12) policy probabilities. Returns trait -> (genomes,) values."""
    masks = np.array([s["mask"] for s in states], dtype=float)
    food = np.array([s["food_own"] for s in states])
    high = np.array([s["energy_bin"] == 3 for s in states])
    r_legal = masks[:, R_ID] > 0
    tw = [(i, [a for a in s["toward"] if masks[i, a] > 0]) for i, s in enumerate(states)]
    tw = [(i, t) for i, t in tw if t and not states[i]["food_own"]]
    move = probs[:, :, :4].sum(axis=2)
    toward = np.stack([probs[:, i, t].sum(axis=1) / np.maximum(move[:, i], 1e-12) for i, t in tw], axis=1)
    return {
        "forage_on_food": probs[:, food, F_ID].mean(axis=1),
        "forage_on_food_high_energy": probs[:, food & high, F_ID].mean(axis=1),
        "wait_high_energy": probs[:, high, Z_ID].mean(axis=1),
        "toward_given_move": toward.mean(axis=1),
        "reproduce_given_legal": probs[:, r_legal, R_ID].mean(axis=1) if r_legal.any() else np.full(len(probs), np.nan),
        "share": probs[:, :, G_ID].mean(axis=1),
        "move": move.mean(axis=1),
    }


def load_run(run_dir: Path, states) -> List[dict]:
    lin = list(csv.DictReader((run_dir / "lineage.csv").open(newline="", encoding="utf-8")))
    z = np.load(run_dir / "genome_probs.npz")
    gid_index = {str(g): i for i, g in enumerate(z["genome_ids"])}
    traits = trait_matrix(z["probs"].astype(float), states)
    children: Dict[str, int] = {}
    for r in lin:
        if r["parent_uid"] not in ("", None):
            children[r["parent_uid"]] = children.get(r["parent_uid"], 0) + 1
    parent = {r["uid"]: r["parent_uid"] for r in lin}

    def root(uid):
        while parent.get(uid) not in ("", None):
            uid = parent[uid]
        return int(uid)

    rows = []
    for r in lin:
        i = gid_index[r["genome_id"]]
        done = r["death_step"] not in ("", None)
        rows.append({"run": run_dir.name, "uid": int(r["uid"]),
                     "parent_uid": int(r["parent_uid"]) if r["parent_uid"] not in ("", None) else None,
                     "genome_id": r["genome_id"], "founder": root(r["uid"]), "generation": int(r["generation"]), "birth_step": int(r["birth_step"]),
                     "completed": done, "death_cause": r.get("death_cause") or "",
                     "lifespan": (int(r["death_step"]) - int(r["birth_step"])) if done else None,
                     "offspring": children.get(r["uid"], 0), **{t: float(traits[t][i]) for t in TRAITS}})
    return rows


def zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def run_stats(rows: List[dict]) -> Dict[str, float]:
    done = [r for r in rows if r["completed"]]
    off = np.array([r["offspring"] for r in done], dtype=float)
    w = off / off.mean() if off.mean() > 0 else off
    out = {"run": rows[0]["run"], "agents": len(rows), "completed": len(done), "mean_offspring": float(off.mean()),
           "var_offspring": float(off.var()), "opportunity_for_selection": float(w.var())}
    Z = []
    for t in TRAITS:
        x = np.array([r[t] for r in done], dtype=float)
        ok = ~np.isnan(x)
        zx = zscore(x[ok])
        out[f"S_{t}"] = float(np.mean(zx * (w[ok] - w[ok].mean()))) if ok.sum() > 2 else float("nan")
        Z.append(zscore(np.nan_to_num(x, nan=np.nanmean(x)) if ok.any() else x))
    fam = np.array([r["founder"] for r in done])
    for t in TRAITS:  # within founder families: trait relative to the family mean (mutation-driven variation)
        x = np.array([r[t] for r in done], dtype=float)
        if np.isnan(x).any():
            out[f"S_within_{t}"] = float("nan")
            out[f"between_founder_var_frac_{t}"] = float("nan")
            continue
        fm = {f: x[fam == f].mean() for f in set(fam)}
        dev = x - np.array([fm[f] for f in fam])
        out[f"S_within_{t}"] = float(np.mean(zscore(dev) * (w - w.mean())))
        out[f"between_founder_var_frac_{t}"] = float(1 - dev.var() / x.var()) if x.var() > 0 else float("nan")
    X = np.column_stack([np.ones(len(done))] + Z)
    beta = np.linalg.lstsq(X, w, rcond=None)[0]
    for t, b in zip(TRAITS, beta[1:]):
        out[f"beta_{t}"] = float(b)
    for t in TRAITS:  # change across generations (all genomes)
        g = np.array([r["generation"] for r in rows], dtype=float)
        x = np.array([r[t] for r in rows], dtype=float)
        ok = ~np.isnan(x)
        out[f"gen_slope_{t}"] = float(np.polyfit(g[ok], x[ok], 1)[0]) if ok.sum() > 2 and g[ok].std() > 0 else float("nan")
    return out


def permutation_p(per_run: List[List[dict]], trait: str, n_perm: int, rng: np.random.RandomState,
                  within_families: bool = False) -> float:
    """Two-sided p for mean-over-runs S(trait), shuffling offspring among completed lives within each run.

    within_families=True: the trait is taken relative to its founder-family mean and offspring are shuffled only
    within families, so differences between families (founder luck) cannot produce a signal.
    """
    prepared = []
    for rows in per_run:
        done = [r for r in rows if r["completed"]]
        x = np.array([r[trait] for r in done], dtype=float)
        off = np.array([r["offspring"] for r in done], dtype=float)
        fam = np.array([r["founder"] for r in done])
        if np.isnan(x).any() or len(x) <= 2 or off.mean() == 0:
            continue
        if within_families:
            x = x - np.array([x[fam == f].mean() for f in fam])
        prepared.append((zscore(x), off / off.mean(), fam))
    if not prepared:
        return float("nan")
    stat = lambda trip: np.mean([np.mean(z * (w - w.mean())) for z, w, _ in trip])

    def shuffle(w, fam):
        if not within_families:
            return rng.permutation(w)
        w = w.copy()
        for f in set(fam):
            idx = np.where(fam == f)[0]
            w[idx] = w[rng.permutation(idx)]
        return w

    obs = stat(prepared)
    null = np.array([stat([(z, shuffle(w, fam), fam) for z, w, fam in prepared]) for _ in range(n_perm)])
    return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def family_table(rows: List[dict]) -> List[dict]:
    """One row per founder family: the founder's traits and the family's reproductive output."""
    out = []
    for f in sorted({r["founder"] for r in rows}):
        fam = [r for r in rows if r["founder"] == f]
        founder = next(r for r in fam if r["uid"] == f)
        out.append({"run": founder["run"], "founder": f, "family_size": len(fam),
                    "descendants": len(fam) - 1, "alive_at_end": sum(not r["completed"] for r in fam),
                    "max_generation": max(r["generation"] for r in fam), **{t: founder[t] for t in TRAITS}})
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def family_level(per_run: List[List[dict]], trait: str, n_perm: int, rng: np.random.RandomState):
    """Mean over runs of the Spearman correlation between each founder's trait and its family's number of
    descendants; two-sided p from shuffling the founders' traits within each run. Returns (mean rho, p, n families)."""
    tabs = []
    for rows in per_run:
        fam = family_table(rows)
        x = np.array([f[trait] for f in fam], dtype=float)
        y = np.array([f["descendants"] for f in fam], dtype=float)
        if not np.isnan(x).any() and len(x) > 2:
            tabs.append((x, y))
    if not tabs:
        return float("nan"), float("nan"), 0
    stat = lambda pairs: float(np.nanmean([_spearman(x, y) for x, y in pairs]))
    obs = stat(tabs)
    null = np.array([stat([(rng.permutation(x), y) for x, y in tabs]) for _ in range(n_perm)])
    p = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))
    return obs, p, int(sum(len(x) for x, _ in tabs))


def boot_ci(values: Sequence[float], n_boot: int, rng: np.random.RandomState):
    v = np.array([x for x in values if not np.isnan(x)])
    if len(v) == 0:
        return float("nan"), float("nan")
    m = v[rng.randint(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def parent_offspring_slope(rows: List[dict], trait: str) -> float:
    by_uid = {(r["run"], r["uid"]): r for r in rows}
    pairs = [(by_uid[(r["run"], r["parent_uid"])][trait], r[trait]) for r in rows
             if r["parent_uid"] is not None and (r["run"], r["parent_uid"]) in by_uid]
    a = np.array([p for p in pairs if not any(np.isnan(p))])
    if len(a) < 3 or a[:, 0].std() == 0:
        return float("nan")
    return float(np.polyfit(a[:, 0], a[:, 1], 1)[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--states", default="analysis/llm_probe/states.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-by", default="sigma", help="sigma: group runs by founder_sigma read from config.json")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    import pandas as pd

    states = json.loads((PROJECT_ROOT / args.states).read_text())["states"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups: Dict[str, List[List[dict]]] = {}
    all_rows = []
    for d in args.runs:
        d = Path(d)
        rows = load_run(d, states)
        sigma = json.loads((d / "config.json").read_text())["harness"]["genome"]["founder_sigma"]
        for r in rows:
            r["founder_sigma"] = sigma
        groups.setdefault(f"sigma{sigma}", []).append(rows)
        all_rows += rows
    pd.DataFrame(all_rows).to_csv(out / "selection_genomes.csv", index=False)
    run_rows, summary = [], []
    rng = np.random.RandomState(args.seed)
    for name, per_run in list(groups.items()) + [("all", [r for runs in groups.values() for r in runs])]:
        stats = [run_stats(rows) for rows in per_run]
        if name != "all":
            run_rows += [dict(s, group=name) for s in stats]
        pooled = [r for rows in per_run for r in rows]
        for t in TRAITS:
            S = [s[f"S_{t}"] for s in stats]
            B = [s[f"beta_{t}"] for s in stats]
            G = [s[f"gen_slope_{t}"] for s in stats]
            lo, hi = boot_ci(S, args.n_boot, rng)
            glo, ghi = boot_ci(G, args.n_boot, rng)
            summary.append({"group": name, "trait": t, "runs": len(stats),
                            "completed_lives": int(sum(s["completed"] for s in stats)),
                            "S_mean": float(np.nanmean(S)), "S_ci95_lo": lo, "S_ci95_hi": hi,
                            "S_runs_positive": int(np.sum(np.array(S) > 0)),
                            "S_perm_p_individuals": permutation_p(per_run, t, args.n_perm, rng),
                            "S_within_mean": float(np.nanmean([s[f"S_within_{t}"] for s in stats])),
                            "S_within_perm_p": permutation_p(per_run, t, args.n_perm, rng, within_families=True),
                            "between_founder_var_frac": float(np.nanmean([s[f"between_founder_var_frac_{t}"] for s in stats])),
                            **dict(zip(("family_rho_mean", "family_rho_p", "families"), family_level(per_run, t, args.n_perm, rng))),
                            "beta_mean": float(np.nanmean(B)),
                            "parent_offspring_slope": parent_offspring_slope(pooled, t),
                            "gen_slope_mean": float(np.nanmean(G)), "gen_slope_ci95_lo": glo, "gen_slope_ci95_hi": ghi,
                            "trait_mean": float(np.nanmean([r[t] for r in pooled])),
                            "trait_sd": float(np.nanstd([r[t] for r in pooled]))})
    pd.DataFrame(run_rows).to_csv(out / "selection_runs.csv", index=False)
    pd.DataFrame([f for runs in groups.values() for rows in runs for f in family_table(rows)]).to_csv(
        out / "selection_families.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(out / "selection_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
