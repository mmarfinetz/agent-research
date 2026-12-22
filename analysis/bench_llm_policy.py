"""Benchmark the LLM policy backends and extrapolate GPU-hours per lineage run.

For each population size P (default 4, 8, 16) the script:

1. Records a real prompt sequence: the calibrated-baseline environment with P founders,
   births off, driven by ``HomeostaticPolicy`` for ``--steps`` steps (so the P agents stay
   alive and every step has P prompts that change the way they do in a run: map, energy,
   step counter, memory).
2. Creates P LoRA founder genomes and registers their adapters.
3. Replays the sequence: one batched scoring call per step, each prompt under its own
   adapter, timed after ``--warmup`` untimed steps.

Reported per backend and P: batched steps/s, seconds per agent-step, peak GPU memory,
prefix-cache hit rate (vLLM: cached prompt tokens / prompt tokens, from each request's
``num_cached_tokens``; transformers has no prefix cache), mean label-token mass.

GPU memory: for transformers, ``torch.cuda.max_memory_allocated``; for vLLM, the device
memory in use (``total - free`` from ``torch.cuda.mem_get_info``) after the run, which
includes the KV cache vLLM preallocates according to ``gpu_memory_utilization``.

The GPU-hour estimate multiplies measured seconds per agent-step by the live
agent-steps per lineage run from ``docs/V2_CALIBRATION_MEMO.md`` (defaults below). It is
an extrapolation from measured rates, not a measured run time.

Usage::

    python analysis/bench_llm_policy.py --backend both --pops 4,8,16 --steps 60 --warmup 5
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.genome import GenomeRegistry  # noqa: E402
from agents.genome_lora import LoRAGenomeBackend  # noqa: E402
from agents.llm_policy import build_chat_prompt, scores_from_label_logprobs, select_label_tokens  # noqa: E402
from agents.render import render_prompt  # noqa: E402
from agents.runner import LineageRunner, load_config  # noqa: E402

# c134_r00 (working baseline since 2026-12-22) on held-out seeds 1000-1019, BC-teacher proxy, 2,000 steps:
# live_agent_steps in analysis/calibration_v2/round3_teacher/heldout_runs.csv (V2_CALIBRATION_MEMO.md, round 3).
# Previous baseline c044_r08 (CalibrationPolicy): mean 23,464.2, max 27,845.
MEMO_AGENT_STEPS_MEAN = 24529.7
MEMO_AGENT_STEPS_MAX = 27773


def prompt_sequence(config_path: str, pop: int, steps: int, section_order: str, seed: int = 0):
    cfg = load_config(config_path)
    cfg["seed"] = seed
    cfg["env"].update({"num_agents": pop, "births_enabled": False, "max_population": pop})
    cfg["policy"] = {"name": "homeostatic"}
    cfg.setdefault("harness", {}).setdefault("render", {})["section_order"] = section_order
    runner = LineageRunner(cfg, output_dir=Path(tempfile.mkdtemp()))
    runner.log_policy = False
    runner.start()
    seq = []
    for _ in range(steps):
        live = runner.env.live_slots()
        views = [runner.env.get_agent_view(s) for s in live]
        prompts = [render_prompt(v, runner.memory.entries(v["uid"]), runner.render_config) for v in views]
        seq.append((prompts, runner.env.get_action_masks()[live].astype(float), [v["uid"] for v in views]))
        if runner.step():
            runner.env.start_next_episode()
    return seq


def gpu_name():
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return None


def run_backend(name, args, tok, labels, extra_ids, seqs):
    import torch

    from agents.llm_policy import TransformersScorer, VLLMScorer

    rows = []
    if name == "transformers":
        scorer = TransformersScorer(args.model, labels.token_ids, extra_ids, device=args.device, dtype=args.hf_dtype,
                                    tokenizer=tok, max_batch=max(args.pops))
    else:
        scorer = VLLMScorer(args.model, labels.token_ids, extra_ids, max_loras=max(args.pops), max_lora_rank=args.rank,
                            max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
                            dtype=args.vllm_dtype, tokenizer=tok)
    for pop in args.pops:
        backend = LoRAGenomeBackend(args.model, lora_rank=args.rank, founder_sigma=args.founder_sigma,
                                    mutation_sigma=args.mutation_sigma, adapter_dir=tempfile.mkdtemp())
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(pop)
        gids = [reg.create_founder(rng) for _ in range(pop)]
        scorer.sync_adapters({g: str(backend.materialize(g, reg.get(g))) for g in gids})
        if name == "transformers" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        seq = seqs[pop]
        timed, cached, ptoks, masses = [], 0, 0, []
        for i, (prompts, masks, _) in enumerate(seq):
            ids = [tok.encode(build_chat_prompt(tok, p), add_special_tokens=False) for p in prompts]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = scorer.score(ids, gids[: len(ids)])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if i >= args.warmup:
                timed.append((dt, len(ids)))
                if res.cached_tokens is not None:
                    cached += int(res.cached_tokens.sum())
                ptoks += int(res.prompt_tokens.sum())
                masses.append(scores_from_label_logprobs(res.label_logprobs, masks)["label_mass"].mean())
        secs = sum(t for t, _ in timed)
        agent_steps = sum(n for _, n in timed)
        if torch.cuda.is_available():
            if name == "transformers":
                peak = torch.cuda.max_memory_allocated() / 2**30
                mem_kind = "max_memory_allocated"
            else:
                free, total = torch.cuda.mem_get_info()
                peak = (total - free) / 2**30
                mem_kind = "device total-free (includes preallocated KV cache)"
        else:
            peak, mem_kind = None, "no GPU"
        rows.append({
            "backend": name, "pop": pop, "timed_steps": len(timed), "agent_steps": agent_steps,
            "steps_per_sec": len(timed) / secs, "sec_per_agent_step": secs / agent_steps,
            "peak_gpu_mem_gib": peak, "gpu_mem_kind": mem_kind,
            "prefix_cache_hit_rate": (cached / ptoks) if name == "vllm" else None,
            "mean_prompt_tokens": ptoks / agent_steps, "mean_label_mass": float(np.mean(masses)),
        })
        print(json.dumps(rows[-1]), flush=True)
        scorer.sync_adapters({})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="both", choices=["transformers", "vllm", "both"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--config", default="configs/v2_2_llm_lora_smoke.yaml")
    ap.add_argument("--pops", default="4,8,16")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--founder-sigma", type=float, default=0.02)
    ap.add_argument("--mutation-sigma", type=float, default=0.002)
    ap.add_argument("--section-order", default="memory_first")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hf-dtype", default="bfloat16")
    ap.add_argument("--vllm-dtype", default="bfloat16")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--agent-steps-mean", type=float, default=MEMO_AGENT_STEPS_MEAN)
    ap.add_argument("--agent-steps-max", type=float, default=MEMO_AGENT_STEPS_MAX)
    ap.add_argument("--out", default="runs/llm_bench/bench.json")
    args = ap.parse_args(argv)
    args.pops = [int(x) for x in args.pops.split(",")]

    import peft
    import torch
    import transformers
    from transformers import AutoTokenizer

    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__,
                "cuda": torch.version.cuda, "gpu": gpu_name()}
    try:
        import vllm

        versions["vllm"] = vllm.__version__
    except ImportError:
        versions["vllm"] = None
    tok = AutoTokenizer.from_pretrained(args.model)
    labels_text = [row["label"] for row in __import__("envs.viability_world_v2", fromlist=["x"]).ViabilityWorldV2(
        **load_config(args.config)["env"]).action_table]
    labels = select_label_tokens(tok, labels_text, "auto_space")
    extra_ids = tok.encode(" ", add_special_tokens=False)
    seqs = {p: prompt_sequence(args.config, p, args.steps, args.section_order) for p in args.pops}
    backends = ["transformers", "vllm"] if args.backend == "both" else [args.backend]
    rows = []
    for b in backends:
        rows += run_backend(b, args, tok, labels, extra_ids, seqs)
    estimate = []
    for r in rows:
        estimate.append({
            "backend": r["backend"], "pop": r["pop"], "sec_per_agent_step": r["sec_per_agent_step"],
            "gpu_hours_per_run_at_mean_agent_steps": r["sec_per_agent_step"] * args.agent_steps_mean / 3600,
            "gpu_hours_per_run_at_max_agent_steps": r["sec_per_agent_step"] * args.agent_steps_max / 3600,
        })
    out = {"versions": versions, "args": vars(args), "rows": rows,
           "gpu_hour_extrapolation": {"note": "extrapolation from measured seconds per agent-step x live agent-steps "
                                              "per lineage run (docs/V2_CALIBRATION_MEMO.md); not a measured run time",
                                      "agent_steps_mean": args.agent_steps_mean, "agent_steps_max": args.agent_steps_max,
                                      "rows": estimate}}
    path = PROJECT_ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["gpu_hour_extrapolation"], indent=1))


if __name__ == "__main__":
    main()
