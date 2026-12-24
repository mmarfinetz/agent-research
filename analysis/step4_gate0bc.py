"""Step 4, gates 0b and 0c (GPU, a few minutes): can a child act on a message, and can a parent write one?

Design and pass rules: ``docs/V2_PARENT_CHILD_MEDIA.md``. Needs torch, transformers, peft; no vLLM.

    python analysis/step4_gate0bc.py --adapters e1=runs/llm_gpu/bc_adapter e2=... e3=... --device cuda --dtype bfloat16

0b. For probe states where a hungry child has no food underfoot, the same prompt is scored with a hand-written message
for each direction and with a neutral one. ``follow`` = how far the message moves the model toward its direction,
(P(d | move, message d) - P(d | move, neutral)) / (1 - P(d | move, neutral)), averaged over the four directions, so a
built-in preference for one direction cancels out. 0 = ignored, 1 = always obeyed. It is the ``follow`` of gate 0a.
Teaching data: the adapter is fine-tuned on correct moves (or the same states with shuffled answers) and scored on
other states.

0c. The same models write messages from a parent's prompt; every raw output is saved and checked against its schema.
Nothing is repaired.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

LABELS = ["N", "E", "S", "W", "F", "G", "Z", "R", "0", "1", "2", "3"]
DIRS = ("north", "east", "south", "west")  # action ids 0-3
OFFSETS = ((-2, 0), (0, 2), (2, 0), (0, -2))  # (row, column) of a mark two cells away, as in the 5x5 map
MAP = "Map (north is up, you are @ at the center):"
LEGEND = "# outside the world"
HEAD = "Message from your parent, written when you were born: "


# ------------------------------------------------------------------ messages
def with_note(prompt: str, text: str) -> str:
    """Put a message above the map. The rest of the prompt is unchanged."""
    if prompt.count(MAP) != 1:
        raise ValueError("prompt has no single map section")
    return prompt.replace(MAP, HEAD + text + "\n\n" + MAP)


def with_mark(prompt: str, direction: Optional[int]) -> Optional[str]:
    """Draw ``*`` on the map two cells away (None: legend only). Returns None if that cell is not an empty cell."""
    before, rest = prompt.split(MAP + "\n")
    lines = rest.split("\n")
    if direction is not None:
        dx, dy = OFFSETS[direction]
        row = lines[2 + dx].split(" ")
        if row[2 + dy] != ".":
            return None
        row[2 + dy] = "*"
        lines[2 + dx] = " ".join(row)
    rest = "\n".join(lines)
    if rest.count(LEGEND) != 1:
        raise ValueError("prompt has no legend")
    return before + MAP + "\n" + rest.replace(LEGEND, LEGEND + ", * a mark your parent left for you")


NOTES = {  # medium -> (neutral text, text per direction)
    "note_fact": ("there is food in this world.", [f"there is food 2 cells {d} of you." for d in DIRS]),
    "note_command": ("good luck.", [f"go {d}." for d in DIRS]),
    "symbols": ("0 1 2 3", [f"{k} {k} {k} {k}" for k in range(4)]),  # meaningless: symbol k has no true direction
}


def build_requests(states: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """One row per (state, medium, direction or neutral). Marks need an empty cell two cells away in all four
    directions to be compared fairly within a state, so a state gives marks only where at least two directions fit."""
    rows = []
    for i, s in enumerate(states):
        for medium, (neutral, texts) in NOTES.items():
            rows.append({"state": i, "medium": medium, "dir": -1, "prompt": with_note(s["prompt"], neutral)})
            rows += [{"state": i, "medium": medium, "dir": d, "prompt": with_note(s["prompt"], t)} for d, t in enumerate(texts)]
        marked = [(d, with_mark(s["prompt"], d)) for d in range(4)]
        marked = [(d, p) for d, p in marked if p is not None]
        if marked:
            rows.append({"state": i, "medium": "marks", "dir": -1, "prompt": with_mark(s["prompt"], None)})
            rows += [{"state": i, "medium": "marks", "dir": d, "prompt": p} for d, p in marked]
    return rows


def follow_table(rows: Sequence[Dict[str, object]], probs: np.ndarray, boot: int = 5000, seed: int = 0) -> List[Dict[str, object]]:
    """Per medium: mean shift and follow strength, with 95% bootstrap intervals over probe states."""
    moves = probs[:, :4] / np.clip(probs[:, :4].sum(1, keepdims=True), 1e-12, None)
    rng = np.random.default_rng(seed)
    out = []
    for medium in dict.fromkeys(r["medium"] for r in rows):
        neutral = {r["state"]: moves[i] for i, r in enumerate(rows) if r["medium"] == medium and r["dir"] < 0}
        shift: Dict[int, List[float]] = {}
        room: Dict[int, List[float]] = {}
        for i, r in enumerate(rows):
            if r["medium"] == medium and r["dir"] >= 0:
                base = neutral[r["state"]][r["dir"]]
                shift.setdefault(r["state"], []).append(moves[i, r["dir"]] - base)
                room.setdefault(r["state"], []).append(1.0 - base)
        a = np.array([np.mean(shift[s]) for s in sorted(shift)])
        b = np.array([np.mean(room[s]) for s in sorted(room)])
        idx = rng.integers(0, len(a), (boot, len(a)))
        lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
        flo, fhi = np.percentile(a[idx].mean(1) / b[idx].mean(1), [2.5, 97.5])
        out.append({"medium": medium, "states": len(a), "shift": a.mean(), "shift_lo": lo, "shift_hi": hi,
                    "follow": a.mean() / b.mean(), "follow_lo": flo, "follow_hi": fhi,
                    "p_move_neutral": float(np.mean([probs[i, :4].sum() for i, r in enumerate(rows)
                                                     if r["medium"] == medium and r["dir"] < 0]))})
    return out


# ------------------------------------------------------------------ 0c: writing
WRITER_TASKS = {
    "note": 'Write a short note that your child will read. Reply with JSON only: {"note": "<text>"}',
    "symbols": 'Send your child a sequence of 1 to 8 symbols, each 0, 1, 2 or 3. Reply with JSON only: {"symbols": [<numbers>]}',
    "marks": 'Leave 1 to 4 marks on map cells for your child to see. Give each as rows south and columns east of you '
             '(negative = north, west; from -2 to 2). Reply with JSON only: {"marks": [[<rows>, <columns>], ...]}',
    "teaching": 'Write 1 to 4 examples that your child will be trained on. Each is a situation in words and one action label. '
                'Reply with JSON only: {"examples": [["<situation>", "<label>"], ...]}',
}


def writer_prompt(state_prompt: str, medium: str) -> str:
    body = state_prompt.split("Legal actions:")[0].rstrip()
    return body + "\n\nYou have just produced an offspring next to you. " + WRITER_TASKS[medium]


def check_message(text: str, medium: str) -> Dict[str, object]:
    """Schema check only. Text around the JSON object, a wrong type or an out-of-range value makes it invalid."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return {"valid": False, "why": "not JSON"}
    key = {"note": "note", "symbols": "symbols", "marks": "marks", "teaching": "examples"}[medium]
    if not isinstance(obj, dict) or set(obj) != {key}:
        return {"valid": False, "why": "wrong keys"}
    v = obj[key]
    is_int = lambda x: isinstance(x, int) and not isinstance(x, bool)  # noqa: E731
    pair = lambda e: isinstance(e, list) and len(e) == 2  # noqa: E731
    ok = {
        "note": lambda: isinstance(v, str) and bool(v.strip()),
        "symbols": lambda: isinstance(v, list) and 1 <= len(v) <= 8 and all(is_int(x) and 0 <= x <= 3 for x in v),
        "marks": lambda: isinstance(v, list) and 1 <= len(v) <= 4 and all(pair(e) and all(is_int(x) and abs(x) <= 2 for x in e) for e in v),
        "teaching": lambda: isinstance(v, list) and 1 <= len(v) <= 4 and all(pair(e) and isinstance(e[0], str) and e[1] in LABELS for e in v),
    }[medium]()
    return {"valid": bool(ok), "why": "" if ok else "bad values"}


FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def describe_message(text: str, medium: str) -> Dict[str, object]:
    """The strict check decides the gate. Reported beside it, not deciding: validity once a surrounding code fence is
    removed, and whether the text names a compass direction."""
    inner = FENCE.match(text.strip())
    return {**check_message(text, medium),
            "valid_without_fence": check_message(inner.group(1) if inner else text, medium)["valid"],
            "names_direction": bool(re.search(r"\b(north|east|south|west)\b", text, re.IGNORECASE))}


# ------------------------------------------------------------------ model work
def toward_shift(probs: np.ndarray, states: Sequence[Dict[str, object]]) -> np.ndarray:
    m = probs[:, :4] / np.clip(probs[:, :4].sum(1, keepdims=True), 1e-12, None)
    return np.array([m[i, s["toward"]].sum() for i, s in enumerate(states)])


def teach(args, tok, label_ids, adapter: str, train: Sequence[Dict[str, object]], targets: Sequence[int], out_dir: Path) -> None:
    """Fine-tune a copy of ``adapter`` on (prompt, action label) pairs, as a birth-time update would."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from agents.llm_policy import build_chat_prompt

    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    for q in model.parameters():
        if q.requires_grad:
            q.data = q.data.float()
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.teach_lr)
    ids = [tok.encode(build_chat_prompt(tok, s["prompt"]), add_special_tokens=False) for s in train]
    rng = np.random.RandomState(0)
    for _ in range(args.teach_epochs):
        for i in rng.permutation(len(ids)):
            x = torch.tensor([ids[i]], device=args.device)
            with torch.autocast(args.device.split(":")[0], dtype=getattr(torch, args.dtype), enabled=args.dtype != "float32"):
                logits = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([label_ids[targets[i]]], device=args.device))
            loss.backward()
            opt.step()
            opt.zero_grad()
    model.save_pretrained(out_dir)
    del model, base


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapters", nargs="*", default=[], help="name=folder; the first is the founder base")
    ap.add_argument("--states", default=str(ROOT / "analysis/llm_probe_c134/states.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/step4_gates"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--founders", type=int, default=2, help="founder genomes (founder sigma 0.02) around the first adapter")
    ap.add_argument("--limit", type=int, default=0, help="use only this many probe states (smoke test)")
    ap.add_argument("--writer-states", type=int, default=13)
    ap.add_argument("--teach-n", type=int, default=16)
    ap.add_argument("--teach-epochs", type=int, default=3)
    ap.add_argument("--teach-lr", type=float, default=1e-4)
    ap.add_argument("--skip", nargs="*", default=[], choices=["teach", "write"])
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer

    from agents.genome import GenomeRegistry
    from agents.genome_lora import LoRAGenomeBackend, load_hf_config
    from agents.llm_policy import TransformersScorer, build_chat_prompt, scores_from_label_logprobs, select_label_tokens

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    everything = json.loads(Path(args.states).read_text())["states"]
    hungry = [s for s in everything if not s["food_own"] and s["energy"] < 0.8]
    if args.limit:
        hungry = hungry[: args.limit]
    rows = build_requests(hungry)
    tok = AutoTokenizer.from_pretrained(args.model)
    labels = select_label_tokens(tok, LABELS, "auto_space")
    scorer = TransformersScorer(args.model, labels.token_ids, [], device=args.device, dtype=args.dtype, tokenizer=tok,
                                max_batch=args.max_batch)
    encode = lambda prompts: [tok.encode(build_chat_prompt(tok, p), add_special_tokens=False) for p in prompts]  # noqa: E731

    models: Dict[str, Optional[str]] = {"base": None}
    for item in args.adapters:
        name, _, folder = item.partition("=")
        if not (Path(folder) / "adapter_model.safetensors").is_file():
            print(f"{name}: no adapter in {folder}, skipped", flush=True)
            continue
        models[name] = folder
    first = next((n for n in models if n != "base"), None)
    tmp = Path(tempfile.mkdtemp())
    if first and args.founders:
        backend = LoRAGenomeBackend(args.model, model_config=load_hf_config(args.model), founder_sigma=0.02,
                                    adapter_dir=str(tmp / "founders"), founder_base=models[first])
        reg, rng = GenomeRegistry(backend), np.random.RandomState(0)
        for i in range(args.founders):
            gid = reg.create_founder(rng)
            models[f"founder{i}"] = str(backend.materialize(gid, reg.get(gid)))

    def score(name: str, folder: Optional[str], prompts: Sequence[str], masks: np.ndarray) -> Dict[str, np.ndarray]:
        scorer.sync_adapters({name: folder} if folder else {})
        res = scorer.score(encode(prompts), [name if folder else None] * len(prompts))
        return scores_from_label_logprobs(res.label_logprobs, masks)

    masks = np.array([hungry[r["state"]]["mask"] for r in rows])
    table, arrays = [], {}
    for name, folder in models.items():
        d = score(name, folder, [r["prompt"] for r in rows], masks)
        arrays[name] = d["probs"]
        for row in follow_table(rows, d["probs"]):
            table.append({"model": name, "label_mass": float(d["label_mass"].mean()), **row})
        print(name, {t["medium"]: round(float(t["follow"]), 3) for t in table if t["model"] == name}, f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out / "gate0b_probs.npz", **arrays)
    (out / "gate0b_requests.json").write_text(json.dumps(rows))

    teaching = []
    if "teach" not in args.skip and first:
        visible = [s for s in everything if s["toward"] and not s["food_own"]]
        order = np.random.RandomState(1).permutation(len(visible))
        train, test = [visible[i] for i in order[: args.teach_n]], [visible[i] for i in order[args.teach_n:]]
        right = [int(np.random.RandomState(k).choice(s["toward"])) for k, s in enumerate(train)]
        wrong = [int(x) for x in np.random.RandomState(2).permutation(right)]
        m = np.array([s["mask"] for s in test])
        before = toward_shift(score(first, models[first], [s["prompt"] for s in test], m)["probs"], test)
        gains = {}
        for kind, targets in (("correct", right), ("shuffled", wrong)):
            folder = tmp / f"taught_{kind}"
            t1 = time.time()
            teach(args, tok, labels.token_ids, models[first], train, targets, folder)
            seconds = time.time() - t1
            gains[kind] = toward_shift(score(f"taught_{kind}", str(folder), [s["prompt"] for s in test], m)["probs"], test)
            teaching.append({"examples": kind, "n_examples": len(train), "test_states": len(test), "seconds": seconds,
                             "p_toward_before": float(before.mean()), "p_toward_after": float(gains[kind].mean()),
                             "chance": float(np.mean([len(s["toward"]) / 4 for s in test]))})
        diff = gains["correct"] - gains["shuffled"]
        idx = np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))
        lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        teaching.append({"examples": "correct - shuffled", "test_states": len(diff), "p_toward_after": float(diff.mean()), "lo": float(lo), "hi": float(hi)})
        print("teaching", teaching, flush=True)

    written = []
    if "write" not in args.skip:
        parents = [s for s in everything if s["energy"] >= 0.8][:: max(1, sum(s["energy"] >= 0.8 for s in everything) // args.writer_states)][: args.writer_states]
        torch.manual_seed(0)
        for name, folder in models.items():
            scorer.sync_adapters({name: folder} if folder else {})
            scorer.model.set_adapter(name if folder else "_anchor")  # the anchor changes nothing (lora_B = 0)
            for medium in WRITER_TASKS:
                for k, s in enumerate(parents):
                    chat = tok.apply_chat_template([{"role": "user", "content": writer_prompt(s["prompt"], medium)}],
                                                   tokenize=False, add_generation_prompt=True)
                    x = tok(chat, return_tensors="pt", add_special_tokens=False).to(args.device)
                    with torch.no_grad():
                        y = scorer.model.generate(**x, max_new_tokens=64, do_sample=True, temperature=1.0, top_p=1.0,
                                                  top_k=0, pad_token_id=scorer.pad_id)
                    new = y[0, x["input_ids"].shape[1]:]
                    text = tok.decode(new, skip_special_tokens=True)
                    written.append({"model": name, "medium": medium, "state": k, "tokens": int(len(new)), "text": text,
                                    **describe_message(text, medium)})
            got = [w for w in written if w["model"] == name]
            print(name, "valid messages:", {m: f"{sum(w['valid'] for w in got if w['medium'] == m)}/{len(parents)}" for m in WRITER_TASKS}, flush=True)

    (out / "gate0bc.json").write_text(json.dumps({
        "model": args.model, "dtype": args.dtype, "device": args.device, "torch": torch.__version__, "adapters": models,
        "probe_states": len(hungry), "seconds": time.time() - t0, "receiver": table, "teaching": teaching, "writer": written,
    }, indent=1, default=float))
    shutil.rmtree(tmp, ignore_errors=True)
    report(out)


def report(out: Path) -> None:
    """Print the tables. The founder base's rows decide the gate."""
    d = json.loads((out / "gate0bc.json").read_text())
    print(f"\nGate 0b: how strongly does a message steer the next move? ({d['probe_states']} probe states; 0 = ignored, 1 = always obeyed)")
    print(f"{'model':10s} {'medium':13s} {'states':>6s} {'follow':>7s}  95% interval      label mass")
    for r in d["receiver"]:
        print(f"{r['model']:10s} {r['medium']:13s} {r['states']:6d} {r['follow']:7.3f}  [{r['follow_lo']:+.3f}, {r['follow_hi']:+.3f}]  {r['label_mass']:.3f}")
    for r in d["teaching"]:
        print("teaching:", r)
    print("\nGate 0c: messages that fit their schema")
    for name in dict.fromkeys(w["model"] for w in d["writer"]):
        got = [w for w in d["writer"] if w["model"] == name]
        for key, label in (("valid", "strict"), ("valid_without_fence", "without code fence")):
            print(f"{name:10s} {label:19s}", {m: f"{sum(w[key] for w in got if w['medium'] == m)}/{sum(w['medium'] == m for w in got)}" for m in WRITER_TASKS})
        notes = [w for w in got if w["medium"] == "note"]
        print(f"{name:10s} notes that name a direction: {sum(w['names_direction'] for w in notes)}/{len(notes)}")
    print("\nTen notes, verbatim (founder base, or base if there is none):")
    names = list(dict.fromkeys(w["model"] for w in d["writer"]))
    pick = names[1] if len(names) > 1 else (names[0] if names else None)
    for w in [w for w in d["writer"] if w["model"] == pick and w["medium"] == "note"][:10]:
        print(f"  [{'valid' if w['valid'] else w['why']}] {re.sub(chr(10), ' / ', w['text'])!r}")
    print(f"\n{d['seconds']:.0f} s on {d['device']}")


if __name__ == "__main__":
    main()
