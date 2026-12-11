"""vLLM backend checks on CPU (vLLM's official CPU build), in float32.

This exercises the production code path (``VLLMScorer``: engine with LoRA and prefix
caching, ``logprob_token_ids`` with ``raw_logprobs``, add/remove LoRA) against the
``transformers`` reference without a GPU. It is not a GPU measurement: kernels, dtype
and speed differ on CUDA, so the GPU agreement test in ``tests/test_v2_llm_gpu.py``
still has to be run.

Writes ``analysis/llm_cpu_checks/vllm_cpu.json``:

* ``agreement``: max |p_vllm - p_ref| over legal actions, max |logprob diff| over label
  tokens, and the label-mass difference, both backends in float32, same prompts and
  adapters (founders, children and the base model).
* ``lifecycle``: a lineage run with forced turnover on the vLLM backend; after every step
  the registered adapters equal the genomes alive at the start of that step and the
  engine holds them; dead genomes' adapters are removed without restarting the engine.
* ``prefix_cache``: cached prompt tokens / prompt tokens over that run.

Usage (in an environment with ``vllm`` CPU build + ``transformers`` + ``peft``)::

    VLLM_CPU_KVCACHE_SPACE=2 python analysis/llm_vllm_cpu_check.py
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
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agents.genome import GenomeRegistry  # noqa: E402
from agents.genome_lora import LoRAGenomeBackend, load_hf_config  # noqa: E402
from agents.llm_policy import (  # noqa: E402
    ScoreResult, TransformersScorer, VLLMScorer, build_chat_prompt, scores_from_label_logprobs, select_label_tokens,
)
from agents.policy import LLMLogitPolicy  # noqa: E402
from agents.runner import LineageRunner, load_config  # noqa: E402
from llm_cpu_checks import sample_prompts  # noqa: E402


class ScriptedActionsLLMScored:
    """Lifecycle harness only: runs the LLM policy every step (so adapters are synced and scored exactly as in a
    real run) but returns CalibrationPolicy's action distribution. The base model almost never reproduces, so
    without this the lifecycle check sees no births (measured: 0 births in 9 steps)."""

    uses_genomes = True
    capture_hidden = False

    def __init__(self, llm):
        from agents.policy import CalibrationPolicy

        self.llm = llm
        self.scripted = CalibrationPolicy()
        self.env = None
        self.last_hidden = None

    def attach_genome_source(self, materialize, release):
        self.llm.attach_genome_source(materialize, release)

    @property
    def last_diagnostics(self):
        return self.llm.last_diagnostics

    def action_probs(self, prompts, masks, views=None, genome_ids=None):
        self.llm.action_probs(prompts, masks, genome_ids=genome_ids)
        views = [self.env.get_agent_view(slot) for slot in self.env.live_slots()]
        return self.scripted.action_probs(prompts, masks, views=views)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--lifecycle-steps", type=int, default=30)
    ap.add_argument("--max-population", type=int, default=6)
    ap.add_argument("--skip-agreement", action="store_true")
    ap.add_argument("--lifecycle-actions", choices=["scripted", "llm"], default="scripted",
                    help="scripted: every step is scored by vLLM (adapter sync, cache) but actions come from "
                         "CalibrationPolicy, so births and deaths happen; llm: actions from the LLM's probabilities")
    ap.add_argument("--reference-out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default="analysis/llm_cpu_checks/vllm_cpu.json")
    args = ap.parse_args(argv)

    import peft
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer

    t_start = time.perf_counter()
    res = {"versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
                        "peft": peft.__version__}, "device": "cpu", "dtype": "float32", "model": args.model}
    tok = AutoTokenizer.from_pretrained(args.model)
    labels = select_label_tokens(tok, "N E S W F G Z R 0 1 2 3".split(), "auto_space")
    extra = tok.encode(" ", add_special_tokens=False)
    model_cfg = load_hf_config(args.model)
    def make_vllm():
        return VLLMScorer(args.model, labels.token_ids, extra, max_loras=max(8, args.max_population), max_lora_rank=8,
                          max_model_len=4096, dtype="float32", tokenizer=tok, gpu_memory_utilization=0.9)

    def agreement_setup():
        prompts = sample_prompts(str(PROJECT_ROOT / "configs/v2_1_calibrated_baseline.yaml"), args.n_prompts)
        ids = [tok.encode(build_chat_prompt(tok, p), add_special_tokens=False) for p, _ in prompts]
        masks = np.stack([m for _, m in prompts]).astype(float)
        backend = LoRAGenomeBackend(args.model, model_config=model_cfg, adapter_dir=tempfile.mkdtemp())
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(0)
        f = [reg.create_founder(rng) for _ in range(3)]
        kids = [reg.create_child(f[0], rng), reg.create_child(f[1], rng)]
        gids = f + kids
        live = {g: str(backend.materialize(g, reg.get(g))) for g in gids}
        names = [None] + [gids[i % len(gids)] for i in range(len(ids) - 1)]
        return ids, masks, live, names

    if args.reference_out:
        # Child process: fp32 transformers reference only. The fp32 reference and the fp32 vLLM worker do not
        # fit together in 16 GB (the worker was OOM-killed twice, also after `del` + gc in the same process),
        # so the parent runs this in a subprocess whose memory is returned to the OS when it exits.
        ids, masks, live, names = agreement_setup()
        ref = TransformersScorer(args.model, labels.token_ids, extra, device="cpu", dtype="float32", tokenizer=tok,
                                 max_batch=1)  # batch 1: measured faster than 4 on CPU (llm_cpu_checks results.json)
        ref.sync_adapters(live)
        t0 = time.perf_counter()
        r = ref.score(ids, names)
        np.savez(args.reference_out, label_logprobs=r.label_logprobs, extra_logprobs=r.extra_logprobs,
                 seconds=time.perf_counter() - t0, names=np.asarray([n or "" for n in names]))
        return

    if not args.skip_agreement:
        import subprocess

        ref_path = Path(tempfile.mkdtemp()) / "ref.npz"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", args.model,
                        "--n-prompts", str(args.n_prompts), "--reference-out", str(ref_path)], check=True)
        refz = np.load(ref_path)
        ids, masks, live, names = agreement_setup()
        assert list(refz["names"]) == [n or "" for n in names]
        r = ScoreResult(label_logprobs=refz["label_logprobs"], extra_logprobs=refz["extra_logprobs"],
                        label_logits=None, hidden=None, prompt_tokens=np.array([len(x) for x in ids]),
                        seconds=float(refz["seconds"]))
        t_r = float(refz["seconds"])
        vl = make_vllm()
        vl.sync_adapters(live)
        t0 = time.perf_counter()
        v = vl.score(ids, names)
        t_v = time.perf_counter() - t0
        vl.sync_adapters({})
        pv = scores_from_label_logprobs(v.label_logprobs, masks)
        pr = scores_from_label_logprobs(r.label_logprobs, masks)
        res["agreement"] = {
            "n_prompts": len(ids), "adapters": names,
            "max_abs_prob_diff": float(np.abs(pv["probs"] - pr["probs"]).max()),
            "max_abs_label_logprob_diff": float(np.abs(v.label_logprobs - r.label_logprobs).max()),
            "max_abs_extra_logprob_diff": float(np.abs(v.extra_logprobs - r.extra_logprobs).max()),
            "max_abs_label_mass_diff": float(np.abs(pv["label_mass"] - pr["label_mass"]).max()),
            "mean_label_mass_vllm": float(pv["label_mass"].mean()), "mean_label_mass_ref": float(pr["label_mass"].mean()),
            "all_label_logprobs_finite": bool(np.isfinite(v.label_logprobs).all()),
            "cpu_seconds_vllm": t_v, "cpu_seconds_ref": t_r,
        }
        print(json.dumps(res["agreement"], indent=1), flush=True)

    if args.skip_agreement:
        vl = make_vllm()
    # lifecycle: forced turnover on the real runner
    cfg = load_config(str(PROJECT_ROOT / "configs/v2_2_llm_lora_smoke.yaml"))
    cfg["env"].update({"num_agents": 3, "max_population": args.max_population, "max_age": 12, "initial_energy": 0.85, "child_endowment": 0.6, "birth_cost": 0.05,
                       "food_density": 0.8, "food_gain": 0.6,
                       "birth_threshold": 0.9, "birth_cooldown": 2, "child_initial_cooldown": 2, "max_steps": 400})
    llm = LLMLogitPolicy(scorer=vl, tokenizer=tok, label_token_ids=labels.token_ids, label_texts=labels.texts,
                         extra_token_ids=extra)
    pol = llm if args.lifecycle_actions == "llm" else ScriptedActionsLLMScored(llm)
    checks = []
    cached = prompt_tokens = 0
    with tempfile.TemporaryDirectory() as tmp:
        runner = LineageRunner(cfg, policy=pol, output_dir=Path(tmp))
        if pol is not llm:
            pol.env = runner.env
        runner.start()
        a0, r0 = vl.adapters.added, vl.adapters.removed
        for _ in range(args.lifecycle_steps):
            live_before = {runner.env.lineage[runner.env.uid_of_slot(s)]["genome_id"] for s in runner.env.live_slots()}
            done = runner.step()
            reg_now = set(vl.adapters.registered)
            engine = vl.registered_engine_ids()
            checks.append({"eq_live": reg_now == live_before,
                           "in_engine": {vl.lora_int_id(g) for g in reg_now} <= engine, "n_engine": len(engine)})
            cached += int(llm.last_score.cached_tokens.sum())
            prompt_tokens += int(llm.last_score.prompt_tokens.sum())
            if done or not runner.env.live_slots():
                break
        on_disk = sorted(p.name for p in (Path(tmp) / "adapters").iterdir())
        res["lifecycle"] = {
            "actions": args.lifecycle_actions, "steps": len(checks), "births": len(runner.env.birth_log),
            "deaths": sum(1 for rr in runner.env.lineage.values() if rr["death_step"] is not None),
            "adapters_added": vl.adapters.added - a0, "adapters_removed": vl.adapters.removed - r0,
            "registered_always_equals_live": all(c["eq_live"] for c in checks),
            "registered_always_in_engine": all(c["in_engine"] for c in checks),
            "max_engine_adapters": max(c["n_engine"] for c in checks),
            "adapter_dirs_on_disk_at_end": len(on_disk), "registered_at_end": len(vl.adapters.registered),
        }
        vl.sync_adapters({})
        res["lifecycle"]["engine_adapters_after_release"] = len(vl.registered_engine_ids())
        res["prefix_cache"] = {"cached_tokens": cached, "prompt_tokens": prompt_tokens,
                               "hit_rate": cached / prompt_tokens if prompt_tokens else None,
                               "section_order": cfg["harness"]["render"].get("section_order")}
    res["wall_seconds"] = time.perf_counter() - t_start
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
