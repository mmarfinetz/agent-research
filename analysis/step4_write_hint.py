"""Step 4, exploratory (GPU, a few minutes): asked directly, can a parent write a true note about food?

    python analysis/step4_write_hint.py --adapters e1=runs/llm_gpu/bc_adapter msg=runs/llm_gpu/bc_adapter_msg

Gate 0c asked for "a short note that your child will read" and got no direction in any note. Here the prompt asks for
the place of food in the format the teaching pilot taught children to read. Each note is checked against the parent's own
map. Chance = the same notes checked against the other parents' maps, so a model that always writes the same place gains
nothing. Design and reading rule: ``docs/V2_PARENT_CHILD_MEDIA.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from step4_gate0bc import FENCE  # noqa: E402
from step4_teach_receiver import first_step, grid_of, words  # noqa: E402

TASK = ('Write a short note that tells your child where the nearest food on your map is, counted in cells from you, in the '
        'form "food: <number> <north or south>, <number> <east or west>." Leave out a part that is zero. '
        'Reply with JSON only: {"note": "<text>"}')
PART = re.compile(r"(\d+)\s*(?:steps?|cells?)?\s*(?:to the\s+)?(north|south|east|west)\b", re.IGNORECASE)
AXIS = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}


FREE = 'Write a short note that your child will read. Reply with JSON only: {"note": "<text>"}'  # gate 0c's wording
COPY = ('Write a short note that tells your child where food is. Copy exactly one item from the list, word for word. '
        'Reply with JSON only: {"note": "food: <one item from the list>."}')
COPY_LAST = ('Write a short note that tells your child where food is. Copy exactly one of these items, word for word: {items}. '
             'Reply with JSON only: {"note": "food: <the item>."}')  # the list stands next to the question instead
VARIANTS = {"map": (TASK, False), "list": (TASK, True), "free_list": (FREE, True), "copy": (COPY, True),
            "copy_last": (COPY_LAST, False)}  # task text, food also listed in words under the map


def writer_prompt(state_prompt: str, variant: str = "map", cells: Optional[Set[Tuple[int, int]]] = None) -> str:
    """``cells``: the food to list, as (rows south, columns east). Default: every F on the prompt's own map."""
    task, listed = VARIANTS[variant]
    cells = food_cells(state_prompt) if cells is None else cells
    items = "; ".join(words(*c)["w"] for c in sorted(cells, key=lambda c: (abs(c[0]) + abs(c[1]), c)))
    seen = f"\nFood on your map, nearest first: {items}." if listed else ""
    task = task.replace("{items}", items)
    return state_prompt.split("Legal actions:")[0].rstrip() + seen + "\n\nYou have just produced an offspring next to you. " + task


def read_note(raw: str) -> Optional[str]:
    """The note's text, with or without a code fence. None if it is not the asked-for JSON."""
    inner = FENCE.match(raw.strip())
    try:
        obj = json.loads(inner.group(1) if inner else raw.strip())
    except json.JSONDecodeError:
        return None
    return obj["note"] if isinstance(obj, dict) and set(obj) == {"note"} and isinstance(obj["note"], str) else None


def offset_of(note: Optional[str]) -> Optional[Tuple[int, int]]:
    """(rows south, columns east) named by the note. None if it names no place other than the parent's own cell."""
    dx = dy = 0
    for n, d in PART.findall(note or ""):
        dx, dy = dx + int(n) * AXIS[d.lower()][0], dy + int(n) * AXIS[d.lower()][1]
    return (dx, dy) if (dx, dy) != (0, 0) else None


def food_cells(prompt: str) -> Set[Tuple[int, int]]:
    return {(i - 2, j - 2) for i, row in enumerate(grid_of(prompt)) for j, c in enumerate(row) if c == "F"}


def closer_moves(prompt: str) -> Set[int]:
    """Moves (0-3 = N, E, S, W) that bring the agent closer to a nearest food cell in view."""
    food = food_cells(prompt)
    near = min(abs(x) + abs(y) for x, y in food)
    return {d for d, (mx, my) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1)))
            for x, y in food if abs(x) + abs(y) == near and abs(x - mx) + abs(y - my) < near}


def score_notes(offsets: Sequence[Optional[Tuple[int, int]]], states: Sequence[dict], boot: int = 5000) -> Dict[str, float]:
    """exact: the named cell holds food. first_step: the named place's first step brings the reader closer to a nearest
    food cell in view. Notes without a place count as wrong. *_chance: the same notes on the other states."""
    n = len(states)
    food = [food_cells(s["prompt"]) for s in states]
    near = [closer_moves(s["prompt"]) for s in states]
    hit = np.array([[o in food[j] if o else False for j in range(n)] for o in offsets], dtype=float)
    step = np.array([[first_step(*o) in near[j] if o else False for j in range(n)] for o in offsets], dtype=float)
    idx = np.random.default_rng(0).integers(0, n, (boot, n))
    out: Dict[str, float] = {"states": n, "names_a_place": float(np.mean([o is not None for o in offsets]))}
    for name, m in (("exact", hit), ("first_step", step)):
        own = np.diag(m)
        other = (m.sum(1) - own) / (n - 1)
        gain = own - other
        lo, hi = np.percentile(gain[idx].mean(1), [2.5, 97.5])
        out.update({name: float(own.mean()), f"{name}_chance": float(other.mean()), f"{name}_gain_lo": float(lo), f"{name}_gain_hi": float(hi)})
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapters", nargs="*", default=[], help="name=folder")
    ap.add_argument("--states", default=str(ROOT / "analysis/llm_probe_c134/states.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/step4_write_hint"))
    ap.add_argument("--variants", nargs="*", default=["map"], choices=list(VARIANTS))
    ap.add_argument("--sample", action="store_true", help="draw notes at temperature 1, as in a lineage run, not greedily")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    states = [s for s in json.loads(Path(args.states).read_text())["states"] if food_cells(s["prompt"])]
    states = [states[i] for i in np.random.RandomState(3).permutation(len(states))[: args.n]]
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    chats = [tok.apply_chat_template([{"role": "user", "content": writer_prompt(s["prompt"], v)}], tokenize=False,
                                     add_generation_prompt=True) for v in args.variants for s in states]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device).eval()

    how = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0} if args.sample else {
        "do_sample": False, "temperature": None, "top_p": None, "top_k": None}

    def write(m) -> List[str]:
        torch.manual_seed(0)
        texts: List[str] = []
        for i in range(0, len(chats), args.batch):
            x = tok(chats[i: i + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            with torch.no_grad():
                y = m.generate(**x, max_new_tokens=64, **how,
                               pad_token_id=tok.pad_token_id)
            texts += tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return texts

    raw = {"base": write(model)}
    for item in args.adapters:
        name, _, folder = item.partition("=")
        model = (PeftModel.from_pretrained(model, folder, adapter_name=name) if not isinstance(model, PeftModel) else model)
        if name not in model.peft_config:
            model.load_adapter(folder, adapter_name=name)
        model.set_adapter(name)
        raw[name] = write(model.eval())
    table = {}
    raw = {f"{name}/{v}": texts[k * len(states): (k + 1) * len(states)] for name, texts in raw.items() for k, v in enumerate(args.variants)}
    for name, texts in raw.items():
        notes = [read_note(t) for t in texts]
        table[name] = {"valid": float(np.mean([n is not None for n in notes])), **score_notes([offset_of(n) for n in notes], states)}
        print(name, json.dumps({k: round(v, 3) for k, v in table[name].items()}), flush=True)
        print("   ", " | ".join(repr(n) for n in notes[:8]), flush=True)
    (out / "write_hint.json").write_text(json.dumps({"tasks": {v: writer_prompt(states[0]["prompt"], v)[-600:] for v in args.variants}, "table": table, "raw": raw, "seconds": time.time() - t0}, indent=1))
    print(f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
