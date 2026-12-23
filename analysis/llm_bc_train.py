"""Behaviour-cloning warm start: train one shared LoRA adapter on scripted (prompt, action) data.

Intended to run on a GPU (``scripts/gpu_runbook.sh``, step ``bc_train``). Not run on CPU for real.

* Data: ``runs/bc_data/{train,val}.jsonl`` from ``analysis/llm_bc_data.py``.
* Input: the prompt in the model's chat template with the assistant turn opened by ``Action:``, exactly as
  ``LLMLogitPolicy`` scores it (``build_chat_prompt``).
* Target: the scripted action's label token (``select_label_tokens``, ``auto_space``); loss is cross-entropy
  over the **full vocabulary** at the last position (keeps label mass high).
* Adapter: LoRA rank 8, alpha 16, on q_proj and v_proj (the genome shape), so it can be used as
  ``LoRAGenomeBackend(founder_base=...)``. Saved in float32; the script checks it loads as a founder base.
* Optimiser: AdamW, lr 1e-4, effective batch 16 (micro-batches + gradient accumulation), 1 epoch, bf16 base.

Evaluation on the validation set before and after training: mean cross-entropy, accuracy of the argmax over
legal labels, mean label mass, and accuracy by action category. Writes ``<out>/bc_metrics.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABELS = "N E S W F G Z R 0 1 2 3".split()


def load_examples(path: Path, limit: int = 0) -> List[dict]:
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def encode(examples: Sequence[dict], tok, label_ids: Sequence[int]) -> List[Tuple[List[int], int, np.ndarray, str]]:
    from agents.llm_policy import build_chat_prompt

    return [(tok.encode(build_chat_prompt(tok, e["prompt"]), add_special_tokens=False), int(label_ids[e["action"]]),
             np.asarray(e["mask"], dtype=float), e.get("category", "")) for e in examples]


def batch_tensors(rows, pad_id: int, device):
    import torch

    width = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r[0]):] = torch.tensor(r[0], dtype=torch.long)
        att[i, width - len(r[0]):] = 1
    pos = (att.cumsum(dim=1) - 1).clamp(min=0)
    tgt = torch.tensor([r[1] for r in rows], dtype=torch.long)
    return ids.to(device), att.to(device), pos.to(device), tgt.to(device)


def last_logits(model, ids, att, pos):
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False, logits_to_keep=1)
    return out.logits[:, -1, :].float()


def evaluate(model, rows, label_ids: Sequence[int], pad_id: int, device, micro: int) -> Dict[str, object]:
    import torch

    model.eval()
    ce, correct, mass, n = 0.0, 0, 0.0, 0
    by_cat: Dict[str, List[int]] = {}
    lab = torch.tensor(list(label_ids), device=device)
    with torch.no_grad():
        for s in range(0, len(rows), micro):
            chunk = rows[s:s + micro]
            ids, att, pos, tgt = batch_tensors(chunk, pad_id, device)
            logits = last_logits(model, ids, att, pos)
            logp = torch.log_softmax(logits, dim=-1)
            ce += float(-logp.gather(1, tgt[:, None]).sum())
            lp_lab = logp[:, lab].double().cpu().numpy()
            mass += float(np.exp(lp_lab).sum())
            for i, r in enumerate(chunk):
                legal = np.where(r[2] > 0)[0]
                pred = int(legal[np.argmax(lp_lab[i, legal])])
                ok = int(label_ids[pred] == r[1])
                correct += ok
                by_cat.setdefault(r[3], [0, 0])
                by_cat[r[3]][0] += ok
                by_cat[r[3]][1] += 1
            n += len(chunk)
    model.train()
    return {"n": n, "cross_entropy": ce / n, "legal_argmax_accuracy": correct / n, "mean_label_mass": mass / n,
            "accuracy_by_category": {k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(by_cat.items())}}


def train_loop(model, rows, pad_id: int, device, lr: float, batch: int, micro: int, epochs: int, seed: int,
               max_steps: int = 0, log_every: int = 50, log=print) -> List[Dict[str, float]]:
    """AdamW on the trainable (LoRA) parameters; cross-entropy on the target token at the last position."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    accum = max(1, batch // micro)
    rng = np.random.RandomState(seed)
    history, step = [], 0
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(rows))
        n_batches = math.ceil(len(order) / batch)
        for b in range(n_batches):
            idx = order[b * batch:(b + 1) * batch]
            total = 0.0
            for s in range(0, len(idx), micro):
                chunk = [rows[i] for i in idx[s:s + micro]]
                ids, att, pos, tgt = batch_tensors(chunk, pad_id, device)
                loss = torch.nn.functional.cross_entropy(last_logits(model, ids, att, pos), tgt, reduction="sum")
                (loss / len(idx)).backward()
                total += float(loss)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": epoch, "n": int(len(idx)), "loss": total / len(idx)})
            if log_every and step % log_every == 0:
                log(json.dumps(history[-1]))
            if max_steps and step >= max_steps:
                return history
    return history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="runs/bc_data")
    ap.add_argument("--out", default="runs/llm_gpu/bc_adapter")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--allow-cpu", action="store_true", help="refuse to train on CPU unless set")
    args = ap.parse_args(argv)
    if args.device == "cpu" and not args.allow_cpu:
        raise SystemExit("BC training is meant for a GPU; pass --allow-cpu to override")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from agents.genome_lora import LoRAGenomeBackend, load_hf_config
    from agents.llm_policy import select_label_tokens

    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    data = Path(args.data) if Path(args.data).is_absolute() else PROJECT_ROOT / args.data
    out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    lt = select_label_tokens(tok, LABELS, "auto_space")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    train_rows = encode(load_examples(data / "train.jsonl", args.limit_train), tok, lt.token_ids)
    val_rows = encode(load_examples(data / "val.jsonl", args.limit_val), tok, lt.token_ids)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                                            bias="none", task_type="CAUSAL_LM"))
    metrics = {"model": args.model, "device": args.device, "dtype": args.dtype, "lr": args.lr, "batch": args.batch,
               "micro": args.micro, "epochs": args.epochs, "seed": args.seed, "n_train": len(train_rows),
               "n_val": len(val_rows), "label_tokens": dict(zip(lt.texts, lt.token_ids)),
               "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
               "torch": torch.__version__}
    metrics["val_before"] = evaluate(model, val_rows, lt.token_ids, pad_id, args.device, args.micro)
    print(json.dumps({"val_before": metrics["val_before"]}), flush=True)
    t_train = time.perf_counter()
    history = train_loop(model, train_rows, pad_id, args.device, args.lr, args.batch, args.micro, args.epochs,
                         args.seed, args.max_steps)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    metrics["train_seconds"] = time.perf_counter() - t_train
    metrics["train_steps"] = len(history)
    metrics["examples_seen"] = int(sum(h["n"] for h in history))
    metrics["seconds_per_example"] = metrics["train_seconds"] / max(1, metrics["examples_seen"])
    metrics["loss_first_50"] = float(np.mean([h["loss"] for h in history[:50]])) if history else None
    metrics["loss_last_50"] = float(np.mean([h["loss"] for h in history[-50:]])) if history else None
    metrics["val_after"] = evaluate(model, val_rows, lt.token_ids, pad_id, args.device, args.micro)
    print(json.dumps({"val_after": metrics["val_after"]}), flush=True)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
    model.save_pretrained(str(out))
    # The adapter must load as the genome founder base (same keys, shapes, rank, alpha, modules).
    backend = LoRAGenomeBackend(args.model, model_config=load_hf_config(args.model), founder_sigma=0.0,
                                founder_base=str(out))
    metrics["adapter_sha256"] = backend.founder_base_sha256
    metrics["adapter_l2_norm"] = float(np.sqrt(sum(float((t.astype(np.float64) ** 2).sum())
                                                   for t in backend.replay([0]).values())))
    metrics["wall_seconds"] = time.perf_counter() - t0
    (out / "bc_metrics.json").write_text(json.dumps({**metrics, "history": history}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("val_before", "val_after")}, indent=1))


if __name__ == "__main__":
    main()
