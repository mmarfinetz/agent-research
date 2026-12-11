"""CPU checks for the LLM policy (reference backend only; no GPU, no vLLM).

Runs on real Qwen2.5 weights through ``transformers`` + ``peft`` and writes
``analysis/llm_cpu_checks/results.json``. Every number in the "CPU checks" section of
``docs/V2_LLM_POLICY.md`` comes from this script.

Checks
------
1. ``adapter_roundtrip``: a materialised genome adapter, loaded by PEFT, holds exactly the
   tensors the seed chain produces.
2. ``mixed_batch``: one left-padded mixed-adapter batch gives the same label log-probs as
   scoring each prompt alone (padding / position-id correctness).
3. ``hidden_convention``: which module output the last ``hidden_states`` entry is.
4. ``label_modes``: label-token mass under the label-variant modes that are single-token.
5. ``sigma_sweep``: for several ``founder_sigma`` / ``mutation_sigma`` values, mean total
   variation distance between founders and the base model, between founders, and between
   parent and child, plus mean label mass.
6. ``capture``: hidden-state file size per agent-step.
7. ``timing``: CPU seconds per agent-step (this is CPU, not a GPU measurement).

Usage::

    python analysis/llm_cpu_checks.py --model Qwen/Qwen2.5-1.5B-Instruct --n-prompts 8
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

from agents.genome import GenomeRegistry  # noqa: E402
from agents.genome_lora import LoRAGenomeBackend, load_hf_config  # noqa: E402
from agents.llm_policy import (  # noqa: E402
    HiddenStateWriter, TransformersScorer, build_chat_prompt, scores_from_label_logprobs, select_label_tokens,
)
from agents.runner import LineageRunner, load_config  # noqa: E402


def sample_prompts(config_path: str, n: int, seed: int = 0, render_order: str = None):
    """Rendered prompts from a homeostatic run of the given config (diverse states)."""
    cfg = load_config(config_path)
    cfg["policy"] = {"name": "homeostatic"}
    if render_order:
        cfg.setdefault("harness", {}).setdefault("render", {})["section_order"] = render_order
    runner = LineageRunner(cfg, output_dir=Path(tempfile.mkdtemp()))
    runner.log_policy = False
    runner.start()
    out = []
    from agents.render import render_prompt

    step = 0
    while len(out) < n and step < 2000:
        if step % 37 == 0:
            for slot in runner.env.live_slots():
                v = runner.env.get_agent_view(slot)
                out.append((render_prompt(v, runner.memory.entries(v["uid"]), runner.render_config),
                            runner.env.get_action_masks()[slot].copy()))
                if len(out) >= n:
                    break
        if runner.step():
            runner.env.start_next_episode()
        step += 1
    return out


def tv(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p - q).sum(axis=-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--config", default="configs/v2_1_calibrated_baseline.yaml")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--n-founders", type=int, default=3)
    ap.add_argument("--founder-sigmas", default="0.005,0.01,0.02,0.04")
    ap.add_argument("--mutation-sigmas", default="0.001,0.002,0.005")
    ap.add_argument("--mutation-base-sigma", type=float, default=0.02)
    ap.add_argument("--capture-layers", default="7,14,21,28")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="analysis/llm_cpu_checks/results.json")
    args = ap.parse_args(argv)

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    results = {"model": args.model, "torch": torch.__version__, "torch_threads": torch.get_num_threads()}
    import peft
    import transformers

    results["transformers"] = transformers.__version__
    results["peft"] = peft.__version__
    workdir = Path(tempfile.mkdtemp(prefix="llm_cpu_checks_"))
    model_cfg = load_hf_config(args.model)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    labels = [r for r in "N E S W F G Z R 0 1 2 3".split()]
    lt = select_label_tokens(tok, labels, "auto_space")
    space_id = tok.encode(" ", add_special_tokens=False)
    results["label_tokens"] = dict(zip(lt.texts, lt.token_ids))
    capture_layers = [int(x) for x in args.capture_layers.split(",")]
    scorer = TransformersScorer(args.model, lt.token_ids, space_id, device="cpu", dtype="float32",
                                capture_layers=capture_layers, tokenizer=tok, max_batch=4)
    prompts = sample_prompts(args.config, args.n_prompts)
    texts = [build_chat_prompt(tok, p) for p, _ in prompts]
    ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    masks = np.stack([m for _, m in prompts]).astype(float)
    results["prompt_tokens"] = {"min": int(min(map(len, ids))), "max": int(max(map(len, ids))),
                                "mean": float(np.mean([len(x) for x in ids]))}

    def backend(fs, ms, sub):
        return LoRAGenomeBackend(args.model, model_config=model_cfg, founder_sigma=fs, mutation_sigma=ms,
                                 adapter_dir=str(workdir / sub))

    # 1. adapter round trip
    b = backend(0.02, 0.002, "rt")
    reg = GenomeRegistry(b)
    rng = np.random.RandomState(0)
    g0 = reg.create_founder(rng)
    g1 = reg.create_child(g0, rng)
    scorer.sync_adapters({g1: str(b.materialize(g1, reg.get(g1)))})
    expect = b.replay(reg.get(g1)["seed_chain"])
    max_err = 0.0
    for name, module in scorer.model.named_modules():
        if hasattr(module, "lora_A") and g1 in getattr(module, "lora_A", {}):
            key = "base_model.model." + name.replace("base_model.model.", "", 1)
            a = module.lora_A[g1].weight.detach().numpy()
            bb = module.lora_B[g1].weight.detach().numpy()
            max_err = max(max_err, float(np.abs(a - expect[key + ".lora_A.weight"]).max()),
                          float(np.abs(bb - expect[key + ".lora_B.weight"]).max()))
    results["adapter_roundtrip_max_abs_err"] = max_err
    scorer.sync_adapters({})

    # 2/3/6/7 with one founder set
    b = backend(0.02, 0.002, "main")
    reg = GenomeRegistry(b)
    rng = np.random.RandomState(1)
    gids = [reg.create_founder(rng) for _ in range(4)]
    scorer.sync_adapters({g: str(b.materialize(g, reg.get(g))) for g in gids})
    names = [gids[i % 4] for i in range(len(ids))]
    t0 = time.perf_counter()
    mixed = scorer.score(ids, names)
    t_batch = time.perf_counter() - t0
    singles = [scorer.score([ids[i]], [names[i]]) for i in range(len(ids))]
    single_lp = np.concatenate([s.label_logprobs for s in singles])
    results["mixed_batch_max_abs_logprob_diff"] = float(np.abs(mixed.label_logprobs - single_lp).max())
    pm = scores_from_label_logprobs(mixed.label_logprobs, masks)["probs"]
    ps = scores_from_label_logprobs(single_lp, masks)["probs"]
    results["mixed_batch_max_abs_prob_diff"] = float(np.abs(pm - ps).max())
    results["timing_cpu"] = {
        "batch_size": len(ids), "max_batch": scorer.max_batch, "batch_seconds": t_batch,
        "seconds_per_agent_step_batched": t_batch / len(ids),
        "seconds_per_agent_step_single": float(np.mean([s.seconds for s in singles])),
    }

    # hidden-state convention: last hidden_states entry vs final norm output
    with torch.no_grad():
        x = torch.tensor([ids[0]])
        out = scorer.model(input_ids=x, adapter_names=["__base__"], output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        inner = scorer.model.base_model.model.model
        normed_prev = inner.norm(hs[-2])
        lm_from_last = scorer.model.base_model.model.lm_head(hs[-1])
    results["hidden_convention"] = {
        "num_hidden_states": len(hs), "num_layers": int(model_cfg["num_hidden_layers"]),
        "last_equals_norm_of_previous_max_abs": float((hs[-1] - normed_prev).abs().max()),
        "lm_head_of_last_matches_logits_max_abs": float((lm_from_last[0, -1] - out.logits[0, -1]).abs().max()),
    }

    # capture storage
    writer = HiddenStateWriter(workdir / "act", "check", capture_layers)
    for step in range(3):
        writer.write(step, list(range(len(ids))), names, mixed.hidden)
    results["capture"] = {
        "layers": capture_layers, "hidden_size": int(model_cfg["hidden_size"]), "dtype": "float16",
        "bytes_per_agent_step": writer.bytes_per_agent_step(),
        "raw_bytes_per_agent_step": len(capture_layers) * int(model_cfg["hidden_size"]) * 2,
        "agent_steps": writer.agent_steps,
    }
    scorer.sync_adapters({})

    # 4. label modes (base model)
    base = scorer.score(ids, [None] * len(ids))
    modes = {}
    for mode in ("auto_space", "no_space"):
        lt_m = select_label_tokens(tok, labels, mode)
        sc = TransformersScorer.__new__(TransformersScorer)
        sc.__dict__.update(scorer.__dict__)
        sc.label_ids = lt_m.token_ids
        r = sc.score(ids, [None] * len(ids))
        d = scores_from_label_logprobs(r.label_logprobs, masks)
        modes[mode] = {"label_texts": lt_m.texts, "mean_label_mass": float(d["label_mass"].mean()),
                       "min_label_mass": float(d["label_mass"].min()),
                       "mean_space_prob": float(np.exp(r.extra_logprobs[:, 0]).mean()) if r.extra_logprobs.size else None,
                       "mean_entropy": float(d["entropy"].mean())}
    results["label_modes_base_model"] = modes
    base_d = scores_from_label_logprobs(base.label_logprobs, masks)
    base_p = base_d["probs"]
    results["base_model"] = {"mean_label_mass": float(base_d["label_mass"].mean()),
                             "mean_entropy": float(base_d["entropy"].mean()),
                             "mean_probs": base_p.mean(axis=0).round(4).tolist()}

    # 5. sigma sweep
    sweep = []
    for fs in [float(x) for x in args.founder_sigmas.split(",")]:
        b = backend(fs, 0.002, f"fs{fs}")
        reg = GenomeRegistry(b)
        rng = np.random.RandomState(2)
        fids = [reg.create_founder(rng) for _ in range(args.n_founders)]
        scorer.sync_adapters({g: str(b.materialize(g, reg.get(g))) for g in fids})
        probs, mass = [], []
        for g in fids:
            r = scorer.score(ids, [g] * len(ids))
            d = scores_from_label_logprobs(r.label_logprobs, masks)
            probs.append(d["probs"])
            mass.append(d["label_mass"])
        probs = np.stack(probs)
        pair = [float(tv(probs[i], probs[j]).mean()) for i in range(len(fids)) for j in range(i + 1, len(fids))]
        sweep.append({"founder_sigma": fs, "mean_tv_founder_vs_base": float(tv(probs, base_p[None]).mean()),
                      "mean_tv_between_founders": float(np.mean(pair)), "mean_label_mass": float(np.mean(mass)),
                      "min_label_mass": float(np.min(mass)), "adapter_l2_norm_mean": float(np.mean([reg.get(g)["norm"] for g in fids]))})
        scorer.sync_adapters({})
    results["founder_sigma_sweep"] = sweep

    msweep = []
    for ms in [float(x) for x in args.mutation_sigmas.split(",")]:
        b = backend(args.mutation_base_sigma, ms, f"ms{ms}")
        reg = GenomeRegistry(b)
        rng = np.random.RandomState(3)
        f = reg.create_founder(rng)
        kids = [reg.create_child(f, rng) for _ in range(args.n_founders)]
        live = {g: str(b.materialize(g, reg.get(g))) for g in [f] + kids}
        scorer.sync_adapters(live)
        pf = scores_from_label_logprobs(scorer.score(ids, [f] * len(ids)).label_logprobs, masks)["probs"]
        tvs = []
        for k in kids:
            pk = scores_from_label_logprobs(scorer.score(ids, [k] * len(ids)).label_logprobs, masks)["probs"]
            tvs.append(float(tv(pk, pf).mean()))
        msweep.append({"mutation_sigma": ms, "founder_sigma": args.mutation_base_sigma,
                       "mean_tv_child_vs_parent": float(np.mean(tvs)),
                       "dist_to_parent_mean": float(np.mean([reg.get(k)["dist_to_parent"] for k in kids])),
                       "expected_dist_sigma_sqrt_n": ms * np.sqrt(b.num_params)})
        scorer.sync_adapters({})
    results["mutation_sigma_sweep"] = msweep
    results["n_prompts"] = len(ids)
    results["wall_seconds"] = time.perf_counter() - t_start
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
