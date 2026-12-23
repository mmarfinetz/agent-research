"""Time one behaviour-cloning training step (LoRA r=8 on q,v) on CPU, to cost the BC warm start.

Uses real probe prompts (analysis/llm_probe/states.json) with the scripted action as the target label.
Measures, per dtype: forward-only seconds per example (no grad) and full training-step seconds per
example (forward + backward + AdamW on the LoRA parameters), at batch size 1. Writes
analysis/llm_probe/bc_step_timing.json. Not a training run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.llm_policy import build_chat_prompt, select_label_tokens  # noqa: E402

LABELS = "N E S W F G Z R 0 1 2 3".split()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtypes", default="bfloat16,float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=4, help="timed examples per measurement (after 1 warm-up)")
    ap.add_argument("--out", default="analysis/llm_probe/bc_step_timing.json")
    args = ap.parse_args(argv)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    states = json.loads((PROJECT_ROOT / "analysis/llm_probe/states.json").read_text())["states"]
    tok = AutoTokenizer.from_pretrained(args.model)
    lt = select_label_tokens(tok, LABELS, "auto_space")
    examples = []
    for s in states[: args.n + 1]:
        ids = tok.encode(build_chat_prompt(tok, s["prompt"]), add_special_tokens=False)
        legal = [i for i, m in enumerate(s["mask"]) if m > 0]
        examples.append((ids, lt.token_ids[legal[0]]))  # any legal label: timing does not depend on which
    res = {"model": args.model, "device": args.device,
           "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None, "torch": torch.__version__, "threads": torch.get_num_threads(),
           "prompt_tokens_mean": float(np.mean([len(e[0]) for e in examples[1:]])), "results": {}}
    for dt in args.dtypes.split(","):
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, dt)).to(args.device)
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
        model.gradient_checkpointing_disable() if hasattr(model, "gradient_checkpointing_disable") else None
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

        def sync():
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()

        def fwd(ids):
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device=args.device), use_cache=False, logits_to_keep=1)

        def train(ids, target):
            out = model(input_ids=torch.tensor([ids], device=args.device), use_cache=False, logits_to_keep=1)
            loss = torch.nn.functional.cross_entropy(out.logits[:, -1, :].float(),
                                                     torch.tensor([target], device=args.device))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return float(loss)

        model.eval()
        fwd(examples[0][0])
        sync()
        t0 = time.perf_counter()
        for ids, _ in examples[1:]:
            fwd(ids)
        sync()
        t_f = (time.perf_counter() - t0) / args.n
        model.train()
        train(*examples[0])
        sync()
        t0 = time.perf_counter()
        losses = [train(ids, tgt) for ids, tgt in examples[1:]]
        sync()
        t_t = (time.perf_counter() - t0) / args.n
        res["results"][dt] = {"forward_seconds_per_example": t_f, "train_step_seconds_per_example": t_t,
                              "train_over_forward": t_t / t_f, "trainable_params": n_train,
                              "losses": losses}
        print(json.dumps({dt: res["results"][dt]}), flush=True)
        del model, base, opt
    out = PROJECT_ROOT / args.out
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
