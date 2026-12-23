"""Competence probe for the LLM policy on states from CalibrationPolicy runs of c044_r08.

Two parts:

* ``--stage states``: run CalibrationPolicy lineage runs on the LLM smoke config (c044_r08 ecology, the
  smoke config's render and memory settings), pool every live agent every ``--every`` steps, and draw a
  stratified sample: energy bin x food on own cell (yes/no), ``--per-stratum`` states each. Also checks every
  pooled prompt for the forage rule and the "Food on your cell" line. Writes ``states.json`` (prompts,
  masks, per-state features) and ``prompt_check.json``. No model needed.
* ``--stage score``: score the sampled states with the base model, ``--n-founders`` founders at
  ``--founder-sigma`` and ``--n-children`` children of founder 0 at ``--mutation-sigma``, with the reference
  ``TransformersScorer`` (the policy's own scoring code). Probabilities are the policy's: label
  log-probabilities renormalised over legal actions at temperature 1. Writes ``<tag>_probs.npz`` (after each
  adapter, so a partial run keeps what finished) and ``<tag>_summary.json``.

Measures (per model): P(forage | food on own cell), P(forage | no food on own cell), P(move toward the
nearest visible food | no food on own cell, food visible), P(reproduce | reproduce legal), label mass, and
the same split by energy bin; plus chance baselines (uniform over legal actions) and TV distances
(founder vs base, founder vs founder, child vs parent).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.render import render_prompt  # noqa: E402
from agents.runner import LineageRunner, load_config  # noqa: E402

LABELS = "N E S W F G Z R 0 1 2 3".split()
MOVE_IDS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # N E S W as (row, col) deltas; row 0 is north
F_ID, R_ID = 4, 7
ENERGY_BINS = (0.0, 0.4, 0.8, 1.2, 1.5000001)
FORAGE_RULE = "F: if there is food on your cell, eat it and gain"
FOOD_LINE = "Food on your cell: "


def toward_moves(food) -> list:
    """Move ids that reduce the Manhattan distance to the nearest visible food cell (own cell excluded)."""
    r = len(food) // 2
    cells = [(i - r, j - r) for i in range(len(food)) for j in range(len(food)) if food[i][j] and (i, j) != (r, r)]
    if not cells:
        return []
    d = min(abs(a) + abs(b) for a, b in cells)
    nearest = [(a, b) for a, b in cells if abs(a) + abs(b) == d]
    out = []
    for aid, (da, db) in MOVE_IDS.items():
        if any(abs(a - da) + abs(b - db) < d for a, b in nearest):
            out.append(aid)
    return out


def bin_label(b: int) -> str:
    last = b == len(ENERGY_BINS) - 2
    return f"[{ENERGY_BINS[b]:.1f},{min(ENERGY_BINS[b + 1], 1.5):.1f}{']' if last else ')'}"


def energy_bin(e: float) -> int:
    return int(np.searchsorted(ENERGY_BINS, e, side="right") - 1)


def stage_states(args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = []
    check = {"prompts": 0, "missing_food_line": 0, "missing_forage_rule": 0, "food_line_disagrees_with_view": 0}
    for seed in range(args.seed0, args.seed0 + args.n_runs):
        cfg = load_config(args.config)
        cfg["seed"] = seed
        cfg["policy"] = {"name": "calibration"}
        cfg["harness"]["genome"] = {"dim": 8, "init_scale": 1.0, "sigma": 0.05}  # no LoRA needed to sample states
        cfg["harness"]["log_policy"] = False
        cfg["harness"].pop("hidden_capture", None)
        cfg["run"] = {"episodes": args.episodes}
        runner = LineageRunner(cfg, output_dir=Path(tempfile.mkdtemp()))
        runner.log_policy = False
        runner.start()
        step, episodes_done = 0, 0
        while True:
            if step % args.every == 0:
                masks = runner.env.get_action_masks()
                for slot in runner.env.live_slots():
                    v = runner.env.get_agent_view(slot)
                    prompt = render_prompt(v, runner.memory.entries(v["uid"]), runner.render_config)
                    r = int(v["obs_radius"])
                    food_own = bool(v["food"][r][r])
                    check["prompts"] += 1
                    check["missing_food_line"] += FOOD_LINE not in prompt
                    check["missing_forage_rule"] += FORAGE_RULE not in prompt
                    check["food_line_disagrees_with_view"] += (FOOD_LINE + ("yes" if food_own else "no")) not in prompt
                    pool.append({"seed": seed, "step": step, "uid": int(v["uid"]), "energy": float(v["energy"]),
                                 "food_own": food_own, "toward": toward_moves(v["food"]),
                                 "mask": [float(x) for x in masks[slot]], "prompt": prompt})
            done = runner.step()
            step += 1
            if not runner.env.live_slots():
                break
            if done:
                episodes_done += 1
                if episodes_done >= args.episodes:
                    break
                runner.env.start_next_episode()
    rng = np.random.RandomState(args.sample_seed)
    strata = {}
    for i, s in enumerate(pool):
        strata.setdefault((energy_bin(s["energy"]), s["food_own"]), []).append(i)
    chosen, counts = [], {}
    for b in range(len(ENERGY_BINS) - 1):
        for fo in (False, True):
            idx = strata.get((b, fo), [])
            take = sorted(rng.choice(idx, size=min(args.per_stratum, len(idx)), replace=False).tolist()) if idx else []
            counts[f"energy{bin_label(b)}_food_{'yes' if fo else 'no'}"] = {
                "pool": len(idx), "sampled": len(take)}
            for i in take:
                chosen.append(dict(pool[i], energy_bin=b))
    if args.extra_reproduce:
        used = {(s["seed"], s["step"], s["uid"]) for s in chosen}
        r_idx = [i for i, s in enumerate(pool) if s["mask"][R_ID] > 0 and (s["seed"], s["step"], s["uid"]) not in used]
        take = sorted(rng.choice(r_idx, size=min(args.extra_reproduce, len(r_idx)), replace=False).tolist()) if r_idx else []
        extra = [dict(pool[i], energy_bin=energy_bin(pool[i]["energy"])) for i in take]
        (out / "states_reproduce.json").write_text(json.dumps({"config": args.config, "reproduce_legal_pool": len(r_idx),
                                                               "energy_bins": ENERGY_BINS, "states": extra}), encoding="utf-8")
        check["reproduce_legal"] = {"pool": len(r_idx), "sampled": len(take)}
    check["pool_size"] = len(pool)
    check["strata"] = counts
    (out / "states.json").write_text(json.dumps({"config": args.config, "seeds": [args.seed0, args.seed0 + args.n_runs - 1],
                                                 "every": args.every, "episodes": args.episodes,
                                                 "energy_bins": ENERGY_BINS, "states": chosen}), encoding="utf-8")
    (out / "prompt_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    print(json.dumps(check, indent=1))


def tv(p, q):
    return 0.5 * np.abs(p - q).sum(axis=-1)


def summarize(probs: np.ndarray, mass: np.ndarray, states) -> dict:
    masks = np.array([s["mask"] for s in states])
    food = np.array([s["food_own"] for s in states])
    eb = np.array([s["energy_bin"] for s in states])
    n_legal = masks.sum(axis=1)
    tw = [(i, [a for a in s["toward"] if masks[i, a] > 0]) for i, s in enumerate(states)]
    tw = [(i, t) for i, t in tw if t and not states[i]["food_own"]]
    r_legal = masks[:, R_ID] > 0

    def m(x):
        return float(np.mean(x)) if len(x) else None

    out = {
        "n_states": len(states),
        "p_forage_given_food_own": m(probs[food, F_ID]), "n_food_own": int(food.sum()),
        "p_forage_given_no_food_own": m(probs[~food, F_ID]), "n_no_food_own": int((~food).sum()),
        "p_toward_food_given_no_food_own_food_visible": m([probs[i, t].sum() for i, t in tw]), "n_toward_states": len(tw),
        "p_move_given_no_food_own_food_visible": m([probs[i, :4].sum() for i, t in tw]),
        "p_toward_given_move": m([probs[i, t].sum() / max(probs[i, :4].sum(), 1e-12) for i, t in tw]),
        "p_reproduce_given_legal": m(probs[r_legal, R_ID]), "n_reproduce_legal": int(r_legal.sum()),
        "label_mass_mean": float(mass.mean()), "label_mass_min": float(mass.min()),
        "mean_probs": probs.mean(axis=0).round(4).tolist(),
        "chance": {"p_forage_given_food_own": m(1.0 / n_legal[food]),
                   "p_toward": m([len(t) / n_legal[i] for i, t in tw]),
                   "p_toward_given_uniform_over_legal_moves": m([len(t) / masks[i, :4].sum() for i, t in tw]),
                   "p_reproduce_given_legal": m(1.0 / n_legal[r_legal])},
        "by_energy_bin": {},
    }
    for b in sorted(set(eb.tolist())):
        sel = eb == b
        twb = [(i, t) for i, t in tw if eb[i] == b]
        out["by_energy_bin"][bin_label(b)] = {
            "p_forage_given_food_own": m(probs[sel & food, F_ID]),
            "p_forage_given_no_food_own": m(probs[sel & ~food, F_ID]),
            "p_toward": m([probs[i, t].sum() for i, t in twb]),
            "p_wait": m(probs[sel, 6]), "label_mass_mean": float(mass[sel].mean())}
    return out


def stage_score(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from agents.genome import GenomeRegistry
    from agents.genome_lora import LoRAGenomeBackend, load_hf_config
    from agents.llm_policy import TransformersScorer, build_chat_prompt, scores_from_label_logprobs, select_label_tokens

    out = Path(args.out_dir)
    data = json.loads((out / args.states_file).read_text())
    states = data["states"]
    if args.limit:
        rng = np.random.RandomState(args.sample_seed + 1)
        keep = []
        by = {}
        for i, s in enumerate(states):
            by.setdefault((s["energy_bin"], s["food_own"]), []).append(i)
        per = max(1, args.limit // len(by))
        for k in sorted(by):
            keep += sorted(rng.choice(by[k], size=min(per, len(by[k])), replace=False).tolist())
        states = [states[i] for i in keep]
    if args.threads:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    lt = select_label_tokens(tok, LABELS, "auto_space")
    assert lt.texts[:4] == [" N", " E", " S", " W"], lt.texts
    ids = [tok.encode(build_chat_prompt(tok, s["prompt"]), add_special_tokens=False) for s in states]
    masks = np.array([s["mask"] for s in states])
    scorer = TransformersScorer(args.model, lt.token_ids, [], device=args.device, dtype=args.dtype, tokenizer=tok,
                                lora_rank=8, max_batch=1)
    model_cfg = load_hf_config(args.model)
    backend = LoRAGenomeBackend(args.model, model_config=model_cfg, founder_sigma=args.founder_sigma,
                                mutation_sigma=args.mutation_sigma, adapter_dir=tempfile.mkdtemp(),
                                founder_base=args.founder_base)
    reg = GenomeRegistry(backend)
    rng = np.random.RandomState(args.genome_seed)
    founders = [reg.create_founder(rng) for _ in range(args.n_founders)]
    children = [reg.create_child(founders[0], rng) for _ in range(args.n_children)] if founders else []
    paths = {}
    models = [("base", None)]
    if args.founder_base:
        # The warm-start adapter itself (founder_sigma 0 around it), scored as its own model "bc".
        bc_backend = LoRAGenomeBackend(args.model, model_config=model_cfg, founder_sigma=0.0,
                                       adapter_dir=tempfile.mkdtemp(), founder_base=args.founder_base)
        bc_reg = GenomeRegistry(bc_backend)
        bc_gid = bc_reg.create_founder(np.random.RandomState(0))
        paths["bc"] = lambda: str(bc_backend.materialize("bc", bc_reg.get(bc_gid)))
        models.append(("bc", "bc"))
    for i, g in enumerate(founders):
        paths[g] = (lambda g=g: str(backend.materialize(g, reg.get(g))))
    models += [(f"founder_{i}", g) for i, g in enumerate(founders)] + \
              [(f"child_{i}_of_founder_0", g) for i, g in enumerate(children)]
    for g in children:
        paths[g] = (lambda g=g: str(backend.materialize(g, reg.get(g))))
    tag = args.tag
    npz = out / f"{tag}_probs.npz"
    saved = dict(np.load(npz)) if (npz.exists() and args.resume) else {}
    timing = {}
    for name, gid in models:
        if f"probs__{name}" in saved:
            continue
        if gid is not None:
            scorer.sync_adapters({gid: paths[gid]()})
        t0 = time.perf_counter()
        res = scorer.score(ids, [gid] * len(ids))
        timing[name] = time.perf_counter() - t0
        d = scores_from_label_logprobs(res.label_logprobs, masks)
        saved[f"probs__{name}"] = d["probs"]
        saved[f"mass__{name}"] = d["label_mass"]
        saved[f"logprobs__{name}"] = res.label_logprobs
        np.savez(npz, **saved)
        print(f"{name}: {timing[name]:.1f} s for {len(ids)} states", flush=True)
        if gid is not None:
            scorer.sync_adapters({})
    summary = {"model": args.model, "dtype": args.dtype, "device": args.device, "torch": torch.__version__, "threads": torch.get_num_threads(),
               "n_states": len(states), "prompt_tokens": {"mean": float(np.mean([len(x) for x in ids])),
                                                          "max": int(max(len(x) for x in ids))},
               "founder_sigma": args.founder_sigma, "mutation_sigma": args.mutation_sigma,
               "founder_base": args.founder_base, "founder_base_sha256": backend.founder_base_sha256,
               "genome_seed": args.genome_seed, "seconds_per_model": timing,
               "seconds_per_state": {k: v / len(ids) for k, v in timing.items()}, "models": {}}
    for name, _ in models:
        summary["models"][name] = summarize(saved[f"probs__{name}"], saved[f"mass__{name}"], states)
    base = saved["probs__base"]
    fp = [saved[f"probs__founder_{i}"] for i in range(len(founders))]
    if fp:
        summary["tv"] = {
            "founder_vs_base_mean": float(np.mean([tv(p, base).mean() for p in fp])),
            "between_founders_mean": (float(np.mean([tv(fp[i], fp[j]).mean() for i in range(len(fp))
                                                     for j in range(i + 1, len(fp))])) if len(fp) > 1 else None),
            "child_vs_parent_mean": (float(np.mean([tv(saved[f"probs__child_{i}_of_founder_0"], fp[0]).mean()
                                                    for i in range(len(children))])) if children else None),
        }
        if "probs__bc" in saved:
            summary["tv"]["founder_vs_bc_mean"] = float(np.mean([tv(p, saved["probs__bc"]).mean() for p in fp]))
            summary["tv"]["bc_vs_base_mean"] = float(tv(saved["probs__bc"], base).mean())
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def stage_summarize(args) -> None:
    """Recompute ``<tag>_summary.json`` metrics from a saved ``<tag>_probs.npz`` (no model)."""
    out = Path(args.out_dir)
    states = json.loads((out / args.states_file).read_text())["states"]
    z = np.load(out / f"{args.tag}_probs.npz")
    path = out / f"{args.tag}_summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {"tag": args.tag}
    names = [k[len("probs__"):] for k in z.files if k.startswith("probs__")]
    summary["models"] = {n: summarize(z[f"probs__{n}"], z[f"mass__{n}"], states) for n in names}
    fp = [z[f"probs__{n}"] for n in names if n.startswith("founder_")]
    if fp:
        ch = [z[f"probs__{n}"] for n in names if n.startswith("child_")]
        summary["tv"] = {
            "founder_vs_base_mean": float(np.mean([tv(p, z["probs__base"]).mean() for p in fp])),
            "between_founders_mean": (float(np.mean([tv(fp[i], fp[j]).mean() for i in range(len(fp))
                                                     for j in range(i + 1, len(fp))])) if len(fp) > 1 else None),
            "child_vs_parent_mean": float(np.mean([tv(c, fp[0]).mean() for c in ch])) if ch else None,
        }
        if "probs__bc" in z.files:
            summary["tv"]["founder_vs_bc_mean"] = float(np.mean([tv(p, z["probs__bc"]).mean() for p in fp]))
            summary["tv"]["bc_vs_base_mean"] = float(tv(z["probs__bc"], z["probs__base"]).mean())
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["states", "score", "summarize"], required=True)
    ap.add_argument("--out-dir", default="analysis/llm_probe")
    ap.add_argument("--config", default="configs/v2_2_llm_lora_smoke.yaml")
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--n-runs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--per-stratum", type=int, default=25)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="qwen15_fp32")
    ap.add_argument("--n-founders", type=int, default=3)
    ap.add_argument("--n-children", type=int, default=2)
    ap.add_argument("--founder-sigma", type=float, default=0.02)
    ap.add_argument("--mutation-sigma", type=float, default=0.002)
    ap.add_argument("--genome-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="score a stratified subset of this many states")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--founder-base", default=None,
                    help="PEFT adapter dir (e.g. the BC warm start): founders = it + noise; also scores it as 'bc'")
    ap.add_argument("--states-file", default="states.json")
    ap.add_argument("--extra-reproduce", type=int, default=0,
                    help="states stage: also write states_reproduce.json with this many reproduce-legal states "
                         "drawn after the stratified sample (same pool, same RNG stream)")
    args = ap.parse_args(argv)
    {"states": stage_states, "score": stage_score, "summarize": stage_summarize}[args.stage](args)


if __name__ == "__main__":
    main()
