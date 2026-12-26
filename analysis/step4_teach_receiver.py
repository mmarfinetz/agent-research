"""Step 4 pilot (GPU): can the starting agent be taught to act on a parent's message?

    python analysis/step4_teach_receiver.py --init runs/llm_gpu/bc_adapter --out runs/llm_gpu/bc_adapter_msg

Continues the 1-epoch behaviour-cloning adapter on a mix built from the same ``runs/bc_data`` examples:

* follow: a hungry agent with no food underfoot gets a note or a map mark about food at some offset; the target is the
  first step toward it. The food named need not exist: only the reading of the message is taught.
* ignore: the agent has food underfoot, or was not moving; a message is added and the original action stays the target.
* plain: the original example, no message, so behaviour without a message should not drift.

Symbols are not taught: they stay meaningless. The gate's own sentences ("there is food 2 cells north of you.",
"go north.") never appear in training, so ``step4_gate0bc.py`` tests new wording.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from step4_gate0bc import LEGEND, MAP, with_note  # noqa: E402

TEMPLATES = (  # {w} is e.g. "2 north, 1 east"; {s} is e.g. "2 steps north and 1 step east"
    "food: {w}.",
    "I saw food {s} from here.",
    "walk {s} to reach food.",
    "food grows {s} from where you are.",
    "you can eat if you walk {s}.",
)
NEUTRAL = ("be well.", "I made you today.", "the world is small.", "eat when you can.")
CATEGORIES = ("note", "mark", "ignore", "plain")


def grid_of(prompt: str) -> List[List[str]]:
    return [r.split(" ") for r in prompt.split(MAP + "\n")[1].split("\n")[:5]]


def reach(prompt: str) -> Dict[str, int]:
    """How far the world is known to extend from the agent: 0-2 cells if an edge is in view, otherwise up to 4."""
    g = grid_of(prompt)
    out = {}
    for name, dx, dy in (("north", -1, 0), ("south", 1, 0), ("west", 0, -1), ("east", 0, 1)):
        k = 0
        while k < 2 and g[2 + dx * (k + 1)][2 + dy * (k + 1)] != "#":
            k += 1
        out[name] = 4 if k == 2 else k
    return out


def first_step(dx: int, dy: int) -> int:
    """The scripted teacher's rule: larger distance first, north/south on a tie. 0-3 = N, E, S, W."""
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 0
    return 1 if dy > 0 else 3


def words(dx: int, dy: int) -> Dict[str, str]:
    parts = [(abs(dx), "south" if dx > 0 else "north")] if dx else []
    parts += [(abs(dy), "east" if dy > 0 else "west")] if dy else []
    return {"w": ", ".join(f"{n} {d}" for n, d in parts),
            "s": " and ".join(f"{n} step{'s' if n > 1 else ''} {d}" for n, d in parts)}


def draw_offset(prompt: str, rng: np.random.RandomState, limit: int = 4) -> Optional[Tuple[int, int]]:
    """A random offset inside the known world; the first step's direction is drawn first, so all four are equally common
    where they are possible."""
    far = reach(prompt)
    sides = [s for s in ("north", "east", "south", "west") if far[s] > 0]
    if not sides:
        return None
    side = sides[rng.randint(len(sides))]
    main = 1 + rng.randint(min(far[side], limit))
    across = ("west", "east") if side in ("north", "south") else ("north", "south")
    # strictly smaller across (or equal when the main axis is north/south, which wins ties)
    top = main if side in ("north", "south") else main - 1
    lo, hi = -min(far[across[0]], top, limit), min(far[across[1]], top, limit)
    other = int(rng.randint(lo, hi + 1))
    sign = -1 if side in ("north", "west") else 1
    return (sign * main, other) if side in ("north", "south") else (other, sign * main)


def with_mark_at(prompt: str, dx: int, dy: int) -> Optional[str]:
    """Draw ``*`` at an offset inside the 5x5 map. None if that cell is not empty."""
    before, rest = prompt.split(MAP + "\n")
    lines = rest.split("\n")
    row = lines[2 + dx].split(" ")
    if row[2 + dy] != ".":
        return None
    row[2 + dy] = "*"
    lines[2 + dx] = " ".join(row)
    return before + MAP + "\n" + "\n".join(lines).replace(LEGEND, LEGEND + ", * a mark your parent left for you")


def build(examples: Sequence[dict], n: int, seed: int, shares=(0.35, 0.15, 0.15, 0.35)) -> List[dict]:
    """``n`` rows: prompt, mask, action, category. Each source example is used at most once."""
    rng = np.random.RandomState(seed)
    want = {c: int(round(n * s)) for c, s in zip(CATEGORIES, shares)}
    out: List[dict] = []
    for i in rng.permutation(len(examples)):
        e = examples[i]
        hungry_mover = not e["food_own"] and e["action"] in (0, 1, 2, 3)
        row = None
        if hungry_mover and (want["mark"] or want["note"]):
            offset = draw_offset(e["prompt"], rng)
            if offset and want["mark"] and max(map(abs, offset)) <= 2 and rng.rand() < 0.6:
                p = with_mark_at(e["prompt"], *offset)
                if p:
                    row = ("mark", p, first_step(*offset))
            if row is None and offset and want["note"]:
                text = TEMPLATES[rng.randint(len(TEMPLATES))].format(**words(*offset))
                row = ("note", with_note(e["prompt"], text), first_step(*offset))
        elif not hungry_mover and want["ignore"] and rng.rand() < 0.5:
            offset = draw_offset(e["prompt"], rng)
            text = (TEMPLATES[rng.randint(len(TEMPLATES))].format(**words(*offset)) if offset and rng.rand() < 0.7
                    else NEUTRAL[rng.randint(len(NEUTRAL))])
            row = ("ignore", with_note(e["prompt"], text), e["action"])
        if row is None and want["plain"]:
            row = ("plain", e["prompt"], e["action"])
        if row and want[row[0]]:
            if e["mask"][row[2]] <= 0:
                raise ValueError("target action is not legal")
            want[row[0]] -= 1
            out.append({"prompt": row[1], "mask": e["mask"], "action": int(row[2]), "category": row[0]})
        if not any(want.values()):
            break
    return [out[i] for i in rng.permutation(len(out))]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--init", default="runs/llm_gpu/bc_adapter")
    ap.add_argument("--data", default="runs/bc_data")
    ap.add_argument("--out", default="runs/llm_gpu/bc_adapter_msg")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from agents.genome_lora import LoRAGenomeBackend, load_hf_config
    from agents.llm_policy import select_label_tokens
    from llm_bc_train import LABELS, encode, evaluate, load_examples, train_loop

    t0 = time.time()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = build(load_examples(data / "train.jsonl"), args.n_train, args.seed)
    val = build(load_examples(data / "val.jsonl"), args.n_val, args.seed + 1)
    count = lambda rows: {c: sum(r["category"] == c for r in rows) for c in CATEGORIES}  # noqa: E731
    print("train", count(train), "| val", count(val), flush=True)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = select_label_tokens(tok, LABELS, "auto_space").token_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device)
    model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
    val_rows = encode(val, tok, ids)
    before = evaluate(model, val_rows, ids, pad, args.device, args.micro)
    print("before", json.dumps(before["accuracy_by_category"]), flush=True)
    t1 = time.time()
    history = train_loop(model, encode(train, tok, ids), pad, args.device, args.lr, args.batch, args.micro, 1, args.seed)
    seconds = time.time() - t1
    after = evaluate(model, val_rows, ids, pad, args.device, args.micro)
    print("after ", json.dumps(after["accuracy_by_category"]), flush=True)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
    model.save_pretrained(str(out))
    sha = LoRAGenomeBackend(args.model, model_config=load_hf_config(args.model), founder_sigma=0.0,
                            founder_base=str(out)).founder_base_sha256  # must load as a founder base
    (out / "teach_metrics.json").write_text(json.dumps({
        **vars(args), "train_counts": count(train), "val_counts": count(val), "before": before, "after": after,
        "train_seconds": seconds, "wall_seconds": time.time() - t0, "adapter_sha256": sha, "history": history}, indent=1))
    print(f"trained {len(train)} examples in {seconds:.0f} s; saved to {out}", flush=True)


if __name__ == "__main__":
    main()
