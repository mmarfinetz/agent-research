"""Behaviour-cloning data for the LLM warm start: (prompt, scripted action) pairs from CalibrationPolicy.

Runs CalibrationPolicy lineage runs on the LLM smoke config (c044_r08 ecology; the smoke config's
renderer, memory and rules) at forage ceilings 0.8, 0.9, ..., 1.5. Every live agent-step's prompt is
rendered exactly as the runner renders it, and the label is the action the runner actually took (sampled
from CalibrationPolicy's distribution with the runner's action RNG). Pooled: every ``--every``-th step for
all agents, plus every successful reproduce action (a birth followed) at any step.

Sampling (deterministic under ``--sample-seed``):
* successful reproduce actions (a birth followed) first, up to ``--reproduce-frac`` of the set, spread
  evenly over ceilings;
* then the rest stratified evenly over ceiling x energy bin x food on own cell, drawn only from the
  every-k-th-step pool (cells short of examples give their remainder to the others); reproduce actions in
  that draw come on top of the quota.
CalibrationPolicy attempts reproduce whenever it is legal, including attempts that fail (no free cell or a
full population); each example records ``birth_succeeded``. By default (``--failed-reproduce drop``) failed
attempts are left out of the stratified fill; they were 55% of the regular pool at the default settings.

Writes ``<out>/train.jsonl``, ``<out>/val.jsonl`` (one example per line: prompt, mask, action, label,
features) and ``<out>/manifest.json`` (counts by action category, ceiling, energy bin; file SHA-256),
and copies the manifest to ``analysis/llm_bc/manifest.json``. Training and validation use disjoint seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.policy import CalibrationPolicy  # noqa: E402
from agents.render import render_prompt  # noqa: E402
from agents.runner import LineageRunner, load_config  # noqa: E402
from llm_competence_probe import ENERGY_BINS, energy_bin, toward_moves  # noqa: E402

CEILINGS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
LABELS = "N E S W F G Z R 0 1 2 3".split()


def category(action: int, toward: list, food_own: bool) -> str:
    if action == 4:
        return "forage_on_food" if food_own else "forage_no_food"
    if action in (0, 1, 2, 3):
        return "move_toward_food" if action in toward else "move_other"
    return {5: "share", 6: "wait", 7: "reproduce"}.get(action, "signal")


def collect(job):
    """One lineage run at one ceiling: pooled examples (prompt rendered before the step)."""
    config_path, ceiling, seed, episodes, every = job
    cfg = load_config(config_path)
    cfg["seed"] = int(seed)
    cfg["policy"] = {"name": "calibration"}
    cfg["harness"]["genome"] = {"dim": 8, "init_scale": 1.0, "sigma": 0.05}
    cfg["harness"]["log_policy"] = False
    cfg["harness"].pop("hidden_capture", None)
    runner = LineageRunner(cfg, policy=CalibrationPolicy(forage_ceiling=float(ceiling)),
                           output_dir=Path(tempfile.mkdtemp()))
    runner.log_policy = False
    runner.start()
    out, step, done_eps, agent_steps = [], 0, 0, 0
    while runner.env.live_slots():
        live = runner.env.live_slots()
        masks = runner.env.get_action_masks()
        pending = []
        for slot in live:
            v = runner.env.get_agent_view(slot)
            r = int(v["obs_radius"])
            pending.append((slot, v, render_prompt(v, runner.memory.entries(v["uid"]), runner.render_config),
                            [float(x) for x in masks[slot]], bool(v["food"][r][r]), toward_moves(v["food"])))
        n_before = len(runner.step_rows)
        births_before = len(runner.env.birth_log)
        done = runner.step()
        parents = {int(b["parent_uid"]) for b in runner.env.birth_log[births_before:]}
        rows = runner.step_rows[n_before:]
        assert [row["slot"] for row in rows] == live
        agent_steps += len(live)
        for (slot, v, prompt, mask, food_own, toward), row in zip(pending, rows):
            a = int(row["action"])
            succeeded = a == 7 and int(v["uid"]) in parents
            if step % every == 0 or succeeded:  # failed reproduce attempts enter only via the regular sample
                out.append({"ceiling": float(ceiling), "seed": int(seed), "global_step": int(row["global_step"]),
                            "uid": int(v["uid"]), "energy": float(v["energy"]), "energy_bin": energy_bin(float(v["energy"])),
                            "food_own": food_own, "toward": toward, "mask": mask, "action": a, "label": LABELS[a],
                            "category": category(a, toward, food_own), "regular": step % every == 0,
                            "birth_succeeded": bool(succeeded), "prompt": prompt})
        step += 1
        if done:
            done_eps += 1
            if done_eps >= episodes:
                break
            runner.env.start_next_episode()
    return out, agent_steps


def sample(pool, n, reproduce_frac, rng, failed_reproduce="drop"):
    """Reproduce examples first (spread over ceilings), then even over ceiling x energy bin x food cells."""
    idx_r = [i for i, e in enumerate(pool) if e["action"] == 7 and e["birth_succeeded"]]
    want_r = min(len(idx_r), int(round(reproduce_frac * n)))
    by_c = {}
    for i in idx_r:
        by_c.setdefault(pool[i]["ceiling"], []).append(i)
    chosen = set(_even_take(by_c, want_r, rng))
    cells = {}
    for i, e in enumerate(pool):
        # Fill only from the regular (every-k-th-step) pool so the extra reproduce examples are not over-drawn.
        if i not in chosen and e["regular"] and not (failed_reproduce == "drop" and e["action"] == 7
                                                      and not e["birth_succeeded"]):
            cells.setdefault((e["ceiling"], e["energy_bin"], e["food_own"]), []).append(i)
    chosen |= set(_even_take(cells, n - len(chosen), rng))
    return sorted(chosen)


def _even_take(groups, n, rng):
    """Take n items as evenly as possible across groups (without replacement), deterministically."""
    keys = sorted(groups)
    pools = {k: list(rng.permutation(groups[k])) for k in keys}
    taken = []
    while len(taken) < n:
        live = [k for k in keys if pools[k]]
        if not live:
            break
        share = max(1, (n - len(taken)) // len(live))
        for k in live:
            take = pools[k][:share]
            pools[k] = pools[k][share:]
            taken += [int(x) for x in take[: n - len(taken)]]
            if len(taken) >= n:
                break
    return taken


def counts(examples):
    out = {"n": len(examples), "by_category": {}, "by_ceiling": {}, "by_energy_bin": {}, "food_own": 0,
           "by_label": {}, "reproduce_birth_succeeded": int(sum(e.get("birth_succeeded", False) for e in examples))}
    for e in examples:
        for key, val in (("by_category", e["category"]), ("by_ceiling", str(e["ceiling"])),
                         ("by_energy_bin", str(e["energy_bin"])), ("by_label", e["label"])):
            out[key][val] = out[key].get(val, 0) + 1
        out["food_own"] += int(e["food_own"])
    for key in ("by_category", "by_ceiling", "by_energy_bin", "by_label"):
        out[key] = dict(sorted(out[key].items()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    # The committed data/manifest (and the trained adapter) come from the c044_r08 ecology; keep it reproducible.
    ap.add_argument("--config", default="configs/v2_2_llm_lora_smoke_c044.yaml")
    ap.add_argument("--out", default="runs/bc_data")
    ap.add_argument("--ceilings", default=",".join(map(str, CEILINGS)))
    ap.add_argument("--train-seed0", type=int, default=7000)
    ap.add_argument("--val-seed0", type=int, default=7500)
    ap.add_argument("--runs-per-ceiling", type=int, default=5)
    ap.add_argument("--val-runs-per-ceiling", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--reproduce-frac", type=float, default=0.10)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--failed-reproduce", choices=["drop", "keep"], default="drop",
                    help="drop (default): failed reproduce attempts are excluded from the stratified fill. Measured on "
                         "the default data: they were 81,322 of the ~149,000 regular pooled agent-steps (CalibrationPolicy "
                         "attempts R whenever legal; at a full population the attempt fails and no cooldown starts) and "
                         "would have made R 37%% of the labels")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--manifest-copy", default="analysis/llm_bc/manifest.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    ceilings = [float(c) for c in args.ceilings.split(",")]
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"config": args.config, "ceilings": ceilings, "episodes": args.episodes, "every": args.every,
                "failed_reproduce": args.failed_reproduce,
                "reproduce_frac": args.reproduce_frac, "sample_seed": args.sample_seed, "energy_bins": ENERGY_BINS,
                "labels": LABELS, "splits": {}}
    for split, seed0, per, n in (("train", args.train_seed0, args.runs_per_ceiling, args.n_train),
                                 ("val", args.val_seed0, args.val_runs_per_ceiling, args.n_val)):
        jobs = [(str(PROJECT_ROOT / args.config), c, seed0 + 100 * ci + k, args.episodes, args.every)
                for ci, c in enumerate(ceilings) for k in range(per)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(collect, jobs, chunksize=1))
        pooled = [e for exs, _ in results for e in exs]
        rng = np.random.RandomState(args.sample_seed + (0 if split == "train" else 1))
        chosen = [pooled[i] for i in sample(pooled, n, args.reproduce_frac, rng, args.failed_reproduce)]
        order = rng.permutation(len(chosen))
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for i in order:
                fh.write(json.dumps(chosen[i]) + "\n")
        manifest["splits"][split] = {
            "seeds": [j[2] for j in jobs], "runs": len(jobs), "agent_steps_simulated": int(sum(a for _, a in results)),
            "pool_size": len(pooled), "pool_reproduce": int(sum(e["action"] == 7 for e in pooled)),
            "pool_reproduce_succeeded": int(sum(e["birth_succeeded"] for e in pooled)),
            "pool_counts": counts(pooled), "counts": counts(chosen),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
        }
    manifest["wall_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if args.manifest_copy:
        dst = PROJECT_ROOT / args.manifest_copy
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({s: {k: v for k, v in d.items() if k in ("runs", "pool_size", "pool_reproduce", "counts")}
                      for s, d in manifest["splits"].items()}, indent=1))
    print(f"wall {manifest['wall_seconds']:.1f} s")


if __name__ == "__main__":
    main()
