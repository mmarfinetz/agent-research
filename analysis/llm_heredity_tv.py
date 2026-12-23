"""Heredity of LLM policy behaviour along LoRA-genome lineages (main deliverable of the warm-start study).

Two stages.

``--stage score`` (GPU; vLLM by default): for each lineage run directory (written by ``agents.runner`` with
the LoRA genome backend, plus a ``config.json`` copy of the run's config), rebuild every genome's adapter
from its seed chain (``genomes.csv``) with the run's genome settings (founder base, sigmas, rank), and score
it on the fixed competence-probe states (``analysis/llm_probe/states.json``, 200 states). Writes
``<run>/genome_probs.npz`` (policy probabilities over legal actions, per genome x state) and
``<run>/genome_scoring.json`` (timing). Genome ids are remapped to run-unique vLLM adapter ids, because the
same genome id names different adapters in different runs.

``--stage analyze`` (CPU): from the scored runs, the mean total-variation distance (TV, averaged over the
probe states) for four pair types:
* parent-child;
* siblings (same parent);
* grandparent-grandchild;
* unrelated same-generation pairs (same generation, different founder), up to ``--max-unrelated`` per run,
  sampled with a fixed seed.
Per run: the mean TV of each pair type and the pair counts. Across runs in a group (e.g. founder_sigma 0.02):
the mean of run means and a bootstrap 95% CI resampling runs (seeds) with replacement. Writes
``heredity_tv_runs.csv`` and ``heredity_tv_summary.csv`` to ``--out``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABELS = "N E S W F G Z R 0 1 2 3".split()
PAIR_TYPES = ("parent_child", "siblings", "grandparent_grandchild", "unrelated_same_generation")


def read_genomes(run_dir: Path) -> List[dict]:
    with (run_dir / "genomes.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["seed_chain"] = [int(x) for x in r["seed_chain"].split(";")]
        r["generation"] = int(r["generation"])
    return rows


def pairs_for(genomes: Sequence[dict], max_unrelated: int, seed: int) -> Dict[str, List[Tuple[str, str]]]:
    """Genome-id pairs of each type (see module docstring)."""
    parent = {g["genome_id"]: (g["parent_genome_id"] or None) for g in genomes}
    root = {g["genome_id"]: g["seed_chain"][0] for g in genomes}
    gen = {g["genome_id"]: g["generation"] for g in genomes}
    children: Dict[str, List[str]] = {}
    for gid, par in parent.items():
        if par is not None:
            children.setdefault(par, []).append(gid)
    out = {k: [] for k in PAIR_TYPES}
    for gid, par in sorted(parent.items()):
        if par is None:
            continue
        out["parent_child"].append((par, gid))
        gp = parent.get(par)
        if gp is not None:
            out["grandparent_grandchild"].append((gp, gid))
    for par, kids in sorted(children.items()):
        kids = sorted(kids)
        out["siblings"] += [(kids[i], kids[j]) for i in range(len(kids)) for j in range(i + 1, len(kids))]
    by_gen: Dict[int, List[str]] = {}
    for gid in sorted(gen):
        by_gen.setdefault(gen[gid], []).append(gid)
    candidates = [(a, b) for ids in by_gen.values() for i, a in enumerate(ids) for b in ids[i + 1:] if root[a] != root[b]]
    if len(candidates) > max_unrelated:
        rng = np.random.RandomState(seed)
        candidates = [candidates[i] for i in sorted(rng.choice(len(candidates), size=max_unrelated, replace=False))]
    out["unrelated_same_generation"] = candidates
    return out


def mean_tv(probs: Dict[str, np.ndarray], pairs: Sequence[Tuple[str, str]]) -> float:
    if not pairs:
        return float("nan")
    return float(np.mean([0.5 * np.abs(probs[a] - probs[b]).sum(axis=-1).mean() for a, b in pairs]))


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Tuple[float, float]:
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def stage_score(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from agents.genome_lora import LoRAGenomeBackend, load_hf_config
    from agents.llm_policy import build_chat_prompt, scores_from_label_logprobs, select_label_tokens

    states = json.loads((PROJECT_ROOT / args.states).read_text())["states"]
    masks = np.array([s["mask"] for s in states])
    tok = AutoTokenizer.from_pretrained(args.model)
    lt = select_label_tokens(tok, LABELS, "auto_space")
    ids = [tok.encode(build_chat_prompt(tok, s["prompt"]), add_special_tokens=False) for s in states]
    if args.backend == "vllm":
        from agents.llm_policy import VLLMScorer

        scorer = VLLMScorer(args.model, lt.token_ids, [], max_loras=args.batch_adapters, max_lora_rank=8,
                            max_model_len=4096, dtype=args.dtype, tokenizer=tok, gpu_memory_utilization=args.gpu_mem)
    else:
        from agents.llm_policy import TransformersScorer

        scorer = TransformersScorer(args.model, lt.token_ids, [], device=args.device, dtype=args.dtype, tokenizer=tok,
                                    max_batch=args.max_batch)
    try:
        model_cfg = load_hf_config(args.model)
        for run_index, run in enumerate(args.runs):
            run_dir = Path(run)
            out_npz = run_dir / "genome_probs.npz"
            if out_npz.exists() and not args.overwrite:
                print(f"skip {run_dir} (scored)", flush=True)
                continue
            cfg = json.loads((run_dir / "config.json").read_text())
            g = dict(cfg["harness"]["genome"])
            g.pop("backend", None)
            g.pop("adapter_dir", None)
            g.pop("keep_adapter_files", None)
            backend = LoRAGenomeBackend(model_config=model_cfg, adapter_dir=tempfile.mkdtemp(), **g)
            genomes = read_genomes(run_dir)
            # Unique vLLM adapter ids across runs: "g" + digits, offset per run.
            alias = {r["genome_id"]: f"g{(run_index + 1) * 1_000_000 + i:09d}" for i, r in enumerate(genomes)}
            probs, t0 = {}, time.perf_counter()
            for start in range(0, len(genomes), args.batch_adapters):
                chunk = genomes[start:start + args.batch_adapters]
                live = {alias[r["genome_id"]]: str(backend.materialize(alias[r["genome_id"]], {"seed_chain": r["seed_chain"]}))
                        for r in chunk}
                scorer.sync_adapters(live)
                names = [alias[r["genome_id"]] for r in chunk for _ in ids]
                res = scorer.score([x for _ in chunk for x in ids], names)
                lp = res.label_logprobs.reshape(len(chunk), len(ids), -1)
                for k, r in enumerate(chunk):
                    probs[r["genome_id"]] = scores_from_label_logprobs(lp[k], masks)["probs"].astype(np.float32)
                for a in live:
                    backend.release(a)
                print(f"{run_dir.name}: {min(start + len(chunk), len(genomes))}/{len(genomes)} genomes "
                      f"({time.perf_counter() - t0:.1f} s)", flush=True)
            scorer.sync_adapters({})
            if args.device.startswith("cuda") or args.backend == "vllm":
                torch.cuda.synchronize() if torch.cuda.is_available() else None
            secs = time.perf_counter() - t0
            np.savez_compressed(out_npz, genome_ids=np.array(sorted(probs)), probs=np.stack([probs[k] for k in sorted(probs)]))
            (run_dir / "genome_scoring.json").write_text(json.dumps({
                "genomes": len(genomes), "states": len(ids), "seconds": secs, "seconds_per_genome": secs / max(1, len(genomes)),
                "backend": args.backend, "dtype": args.dtype, "model": args.model,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=1), encoding="utf-8")
    finally:
        scorer.close()  # stop the vLLM engine even after an error; see VLLMScorer.close


def analyze_run(run_dir: Path, max_unrelated: int, seed: int) -> Dict[str, object]:
    z = np.load(run_dir / "genome_probs.npz")
    probs = {str(g): z["probs"][i] for i, g in enumerate(z["genome_ids"])}
    genomes = [g for g in read_genomes(run_dir) if g["genome_id"] in probs]
    pairs = pairs_for(genomes, max_unrelated, seed)
    row = {"run": str(run_dir), "genomes": len(genomes), "max_generation": max(g["generation"] for g in genomes)}
    for k in PAIR_TYPES:
        row[f"n_{k}"] = len(pairs[k])
        row[f"tv_{k}"] = mean_tv(probs, pairs[k])
    return row


def stage_analyze(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups: Dict[str, List[str]] = {}
    for spec in args.groups:
        name, dirs = spec.split("=", 1)
        groups[name] = dirs.split(",")
    rows, summary = [], []
    for name, dirs in groups.items():
        g_rows = [dict(analyze_run(Path(d), args.max_unrelated, args.seed), group=name) for d in dirs]
        rows += g_rows
        rec = {"group": name, "runs": len(g_rows)}
        for k in PAIR_TYPES:
            vals = [r[f"tv_{k}"] for r in g_rows]
            lo, hi = bootstrap_ci(vals, args.n_boot, args.seed)
            rec[f"tv_{k}_mean"] = float(np.nanmean(vals)) if not all(np.isnan(vals)) else float("nan")
            rec[f"tv_{k}_ci95_lo"], rec[f"tv_{k}_ci95_hi"] = lo, hi
            rec[f"n_{k}_total"] = int(sum(r[f"n_{k}"] for r in g_rows))
        summary.append(rec)
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "heredity_tv_runs.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "heredity_tv_summary.csv", index=False)
    print(pd.DataFrame(summary).T.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["score", "analyze"], required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="score: lineage run dirs (each with genomes.csv, config.json)")
    ap.add_argument("--groups", nargs="*", default=[], help="analyze: name=dir1,dir2,... (one per founder_sigma)")
    ap.add_argument("--states", default="analysis/llm_probe/states.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-adapters", type=int, default=16)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-unrelated", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/llm_gpu/heredity")
    args = ap.parse_args(argv)
    (stage_score if args.stage == "score" else stage_analyze)(args)


if __name__ == "__main__":
    from agents.runner import finish_process

    try:
        main()
    finally:
        finish_process()
