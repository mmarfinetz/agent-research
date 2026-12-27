"""Step 4, Phase A (GPU): one lineage run in which parents write a note to each child.

    python analysis/step4_phase_a.py --seed 4000 --out runs/step4_phase_a/seed4000

Design: ``docs/V2_PARENT_CHILD_MEDIA.md``. A thin layer over ``agents.runner.LineageRunner``; nothing in ``agents/`` or
``envs/`` changes, and with notes off the run is identical (tested).

* After each birth the parent is shown the food in its own 5x5 view, listed in words, and writes one note with its own
  genome. The note's place is fixed on the grid as an offset from the parent's cell.
* The child's arm is drawn at birth: ``none``, ``own`` (its parent's note) or ``shuffled`` (the note of the latest other
  parent in the last 50 steps whose place, read from this parent's cell, lies inside the world).
* At every step the child's prompt carries the directions from where it stands now, and no note while it stands on the
  place. Notes end with the episode, because the food moves.

Writes the runner's usual logs plus ``notes.csv`` (one row per birth) and ``notes_shown.csv`` (one row per agent-step
with a note).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agents.render import render_prompt  # noqa: E402
from agents.runner import LineageRunner, finish_process, load_config  # noqa: E402
from step4_gate0bc import with_note  # noqa: E402
from step4_teach_receiver import words  # noqa: E402
from step4_write_hint import offset_of, read_note, writer_prompt  # noqa: E402

ARMS = ("none", "own", "shuffled")
BASE_CONFIG = ROOT / "configs/v2_2_llm_lora_bc_smoke.yaml"
NOTE_DEFAULTS = {"arms": list(ARMS), "donor_window": 50, "variant": "copy", "temperature": 0.0, "max_tokens": 48}
NOTE_COLUMNS = ["episode", "global_step", "parent_uid", "child_uid", "arm", "parent_row", "parent_col", "listed", "raw",
                "offset", "place_row", "place_col", "has_note", "listed_ok", "food_there", "has_donor", "donor_child_uid",
                "given_row", "given_col"]
SHOWN_COLUMNS = ["global_step", "uid", "rows", "cols"]
Cell = Tuple[int, int]
Writer = Callable[[List[str], List[Optional[str]], List[int]], List[str]]


def llm_writer(policy, temperature: float, max_tokens: int) -> Writer:
    """Generate each note with the parent's own adapter, on the engine that also scores its actions."""
    scorer, tok = policy.scorer, policy.tokenizer

    def write(prompts: List[str], genomes: List[Optional[str]], seeds: List[int]) -> List[str]:
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        ids = [tok.encode(c, add_special_tokens=False) for c in chats]
        if hasattr(scorer, "llm"):  # vLLM
            from vllm import SamplingParams

            params = [SamplingParams(max_tokens=max_tokens, temperature=temperature, seed=s) for s in seeds]
            out = scorer.llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=False,
                                      lora_request=[None if g is None else scorer.requests[g] for g in genomes])
            return [o.outputs[0].text for o in out]
        torch, texts = scorer.torch, []
        for x, g, s in zip(ids, genomes, seeds):
            torch.manual_seed(s)
            scorer.model.set_adapter("_anchor" if g is None else g)
            how = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            t = torch.tensor([x], device=scorer.device)
            with torch.no_grad():
                y = scorer.model.generate(input_ids=t, attention_mask=torch.ones_like(t), max_new_tokens=max_tokens,
                                          pad_token_id=scorer.pad_id, **how)
            texts.append(tok.decode(y[0, len(x):], skip_special_tokens=True))
        return texts

    return write


class _Annotated:
    """The runner's policy, with each live agent's note put into its prompt first."""

    def __init__(self, policy, annotate) -> None:
        self._policy, self._annotate = policy, annotate

    def __getattr__(self, name):
        return getattr(self._policy, name)

    def action_probs(self, prompts, masks, **kw):
        return self._policy.action_probs(self._annotate(prompts), masks, **kw)


class NoteRunner(LineageRunner):
    def __init__(self, config: Dict[str, object], policy=None, output_dir: Optional[Path] = None,
                 writer: Optional[Writer] = None) -> None:
        super().__init__(config, policy=policy, output_dir=output_dir)
        cfg = {**NOTE_DEFAULTS, **dict(self.config.get("harness", {}).get("parent_note", {}))}
        if not set(cfg["arms"]) <= set(ARMS):
            raise ValueError(f"unknown arm in {cfg['arms']}")
        self.note_cfg = cfg
        self.writer = writer if writer is not None else llm_writer(self.policy, float(cfg["temperature"]), int(cfg["max_tokens"]))
        self.policy = _Annotated(self.policy, self._annotate)
        self.note_rng = np.random.RandomState([self.seed, 21])  # its own stream: world, actions and genomes are untouched
        self.place: Dict[int, Cell] = {}
        self.recent: List[Dict[str, object]] = []
        self.note_rows: List[Dict[str, object]] = []
        self.shown_rows: List[Dict[str, object]] = []
        self._note_episode: Optional[int] = None

    # ------------------------------------------------------------ reading
    def _annotate(self, prompts: Sequence[str]) -> List[str]:
        out = list(prompts)
        for i, slot in enumerate(self.env.live_slots()):
            agent = self.env.agents[slot]
            if agent.uid not in self.place:
                continue
            dx, dy = (int(a) - int(b) for a, b in zip(self.place[agent.uid], agent.position))
            if (dx, dy) == (0, 0):
                continue
            out[i] = with_note(out[i], f"food: {words(dx, dy)['w']}.")
            self.shown_rows.append({"global_step": self.env.global_step, "uid": agent.uid, "rows": dx, "cols": dy})
        return out

    # ------------------------------------------------------------ writing
    def step(self) -> bool:
        episode = int(self.env._episode_id)
        if episode != self._note_episode:
            self.place, self.recent, self._note_episode = {}, [], episode
        n = len(self.env.birth_log)
        done = super().step()
        births = self.env.birth_log[n:]
        if births:
            self._on_births(births, over=done)
        return done

    def _on_births(self, births: Sequence[Dict[str, object]], over: bool) -> None:
        env, size = self.env, self.env.grid_size
        slots = {env.agents[s].uid: s for s in env.live_slots()}
        rows, asked = [], []
        for event in births:
            parent, child = int(event["parent_uid"]), int(event["child_uid"])
            arm = str(self.note_cfg["arms"][self.note_rng.randint(len(self.note_cfg["arms"]))])
            seed = int(self.note_rng.randint(2 ** 31 - 1))
            row = {"episode": event["episode"], "global_step": event["global_step"], "parent_uid": parent, "child_uid": child,
                   "arm": arm, "raw": "", "has_note": 0, "listed_ok": 0, "food_there": 0, "has_donor": 0}
            if parent in slots and not over:  # at the end of an episode there is nothing left to tell
                view = env.get_agent_view(slots[parent])
                r = int(view["obs_radius"])
                cells = {(i - r, j - r) for i, line in enumerate(view["food"]) for j, f in enumerate(line) if f} - {(0, 0)}
                row.update(parent_row=int(env.agents[slots[parent]].position[0]), parent_col=int(env.agents[slots[parent]].position[1]),
                           listed="; ".join(f"{a:+d},{b:+d}" for a, b in sorted(cells)), _cells=cells)
                if cells:
                    prompt = render_prompt(view, self.memory.entries(parent), self.render_config)
                    asked.append((row, writer_prompt(prompt, str(self.note_cfg["variant"]), cells),
                                  env.lineage[parent]["genome_id"], seed))
            rows.append(row)
        if asked:
            texts = self.writer([a[1] for a in asked], [a[2] for a in asked], [a[3] for a in asked])
            for (row, *_), text in zip(asked, texts):
                row["raw"] = text
                off = offset_of(read_note(text))
                if off is None:
                    continue
                row["offset"] = f"{off[0]:+d},{off[1]:+d}"
                x, y = row["parent_row"] + off[0], row["parent_col"] + off[1]
                if 0 <= x < size and 0 <= y < size:  # a place outside the world is no note, in every arm
                    row.update(has_note=1, place_row=x, place_col=y, listed_ok=int(off in row["_cells"]),
                               food_there=int(bool(env.food_active[x, y])), _offset=off)
        for row in rows:  # donors first, then this birth joins the pool, so twins of one step can serve each other in order
            if "parent_row" in row:
                here = (row["parent_row"], row["parent_col"])
                fits = []
                for d in self.recent:
                    x, y = here[0] + d["offset"][0], here[1] + d["offset"][1]
                    if (d["parent"] != row["parent_uid"] and row["global_step"] - d["step"] <= int(self.note_cfg["donor_window"])
                            and 0 <= x < size and 0 <= y < size):
                        fits.append((d, (x, y)))
                given = None
                if fits:
                    row.update(has_donor=1, donor_child_uid=fits[-1][0]["child"])
                if row["arm"] == "own" and row["has_note"]:
                    given = (row["place_row"], row["place_col"])
                elif row["arm"] == "shuffled" and fits:
                    given = fits[-1][1]
                if given is not None:
                    self.place[row["child_uid"]] = given
                    row.update(given_row=given[0], given_col=given[1])
            if row["has_note"]:
                self.recent.append({"parent": row["parent_uid"], "child": row["child_uid"], "step": row["global_step"], "offset": row["_offset"]})
            self.note_rows.append({k: row.get(k, "") for k in NOTE_COLUMNS})

    # ------------------------------------------------------------- output
    def write_logs(self, output_dir: Path) -> Dict[str, Path]:
        paths = super().write_logs(output_dir)
        for name, columns, rows in (("notes.csv", NOTE_COLUMNS, self.note_rows), ("notes_shown.csv", SHOWN_COLUMNS, self.shown_rows)):
            paths[name] = Path(output_dir) / name
            with paths[name].open("w", newline="", encoding="utf-8") as handle:
                w = csv.DictWriter(handle, fieldnames=columns)
                w.writeheader()
                w.writerows(rows)
        return paths


def build_config(seed: int, out: str, founder_base: str, steps: int = 2000, note: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """The Phase 3 configuration with four changes: taught founders, no copied memory, notes on, and a new seed."""
    c = deepcopy(load_config(str(BASE_CONFIG)))
    c["_comment"] = "Step 4 Phase A (notes). See docs/V2_PARENT_CHILD_MEDIA.md."
    c["seed"], c["output_dir"] = int(seed), str(out)
    c["run"] = {"episodes": max(1, steps // int(c["env"]["max_steps"]))}
    c["harness"]["memory_inheritance"] = "none"
    c["harness"]["genome"]["founder_base"] = str(founder_base)
    c["harness"]["parent_note"] = {**NOTE_DEFAULTS, **(note or {})}
    return c


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--founder-base", default="runs/llm_gpu/bc_adapter_msg")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--gpu-mem", type=float, default=None, help="share of GPU memory for this run's engine, to run several side by side")
    ap.add_argument("--variant", default=NOTE_DEFAULTS["variant"])
    ap.add_argument("--temperature", type=float, default=NOTE_DEFAULTS["temperature"])
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "run_summary.json").exists():
        print(f"skip {out} (done)")
        return
    out.mkdir(parents=True, exist_ok=True)
    config = build_config(args.seed, str(out), args.founder_base, args.steps, {"variant": args.variant, "temperature": args.temperature})
    if args.gpu_mem is not None:
        config["policy"]["kwargs"]["backend_kwargs"]["gpu_memory_utilization"] = args.gpu_mem
    (out / "config.json").write_text(json.dumps(config, indent=2))
    runner = NoteRunner(config, output_dir=out)
    try:
        t0 = time.perf_counter()
        summary = runner.run()
        rows = runner.note_rows
        summary.update(wall_seconds=time.perf_counter() - t0, agent_steps=len(runner.step_rows), notes=sum(r["has_note"] for r in rows),
                       notes_true=sum(r["food_there"] for r in rows if r["has_note"]))
        runner.write_logs(out)
        (out / "run_summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({"output_dir": str(out), **summary}), flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        finish_process()
