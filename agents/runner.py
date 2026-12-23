"""Lineage-run driver: ViabilityWorldV2 + genome registry + memory + policy.

Usage::

    python -m agents.runner --config configs/v2_0_symbol_births_memory_smoke.yaml

Writes ``steps.csv``, ``messages.csv``, ``births.csv``, ``lineage.csv`` (schemas in
``docs/SPEC_v2_messages_births_memory.md``), ``policy.csv`` (per agent-step action
probabilities and entropy, plus LLM format diagnostics when the policy provides them),
``genomes.json`` and ``run_summary.json`` (counts only) to ``output_dir``. With the LoRA
genome backend it also writes ``genomes.csv`` (parent, generation, seed chain and L2
distances; see ``docs/V2_LLM_POLICY.md``) and keeps adapters under ``adapters/``; with
hidden-state capture on, activations go under ``activations/``.
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import multiprocessing
import time
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.genome import GenomeRegistry, VectorGenomeBackend  # noqa: E402
from agents.memory import MemoryBank  # noqa: E402
from agents.policy import Policy, build_policy  # noqa: E402
from agents.render import heard_strings, own_cell_has_food, render_prompt, summarize_view  # noqa: E402
from envs.viability_world_v2 import ViabilityWorldV2  # noqa: E402

STEPS_COLUMNS = [
    "episode", "step", "global_step", "uid", "slot", "genome_id", "action", "action_label", "action_name",
    "legal_labels", "energy_before", "energy_after", "reward", "row_before", "col_before", "row_after",
    "col_after", "died", "birth_failure_reason", "heard",
]
MESSAGES_COLUMNS = [
    "episode", "step", "global_step", "sender_uid", "symbol", "sender_row", "sender_col", "recipient_uids",
    "sender_died_this_step",
]
BIRTHS_COLUMNS = [
    "episode", "step", "global_step", "parent_uid", "child_uid", "slot", "child_row", "child_col",
    "parent_genome_id", "child_genome_id",
]
BIRTH_FAILURE_COLUMNS = ["episode", "step", "global_step", "uid", "slot", "reason", "order"]
POLICY_COLUMNS = [
    "episode", "step", "global_step", "uid", "genome_id", "action", "probs", "entropy",
    "label_mass", "legal_mass", "label_logprobs", "extra_logprobs",
]
LINEAGE_COLUMNS = [
    "uid", "parent_uid", "generation", "birth_step", "birth_episode", "death_step", "death_episode",
    "death_cause", "slot", "genome_id",
]


def load_config(path: str) -> Dict[str, object]:
    raw = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        import yaml  # optional; configs in this repo are JSON-compatible YAML

        return yaml.safe_load(raw)


def _blank(value: object) -> object:
    return "" if value is None else value


class LineageRunner:
    def __init__(self, config: Dict[str, object], policy: Optional[Policy] = None,
                 output_dir: Optional[Path] = None) -> None:
        self.config = deepcopy(config)
        self.seed = int(self.config.get("seed", 0))
        self.env = ViabilityWorldV2(seed=self.seed, **self.config.get("env", {}))
        self.output_dir = Path(output_dir) if output_dir is not None else resolve_output_dir(self.config.get("output_dir"))
        harness = dict(self.config.get("harness", {}))
        genome_cfg = dict(harness.get("genome", {}))
        backend_name = str(genome_cfg.pop("backend", "vector"))
        if backend_name == "lora":
            from agents.genome_lora import LoRAGenomeBackend

            genome_cfg.setdefault("adapter_dir", str(self.output_dir / "adapters"))
            genome_backend = LoRAGenomeBackend(**genome_cfg)
        elif backend_name == "vector":
            genome_backend = VectorGenomeBackend(**genome_cfg)
        else:
            raise ValueError(f"Unknown genome backend {backend_name!r}")
        self.registry = GenomeRegistry(backend=genome_backend)
        self.policy_rows: List[Dict[str, object]] = []
        self.log_policy = bool(harness.get("log_policy", True))
        self.memory = MemoryBank(
            memory_length=int(harness.get("memory_length", 8)),
            inheritance=str(harness.get("memory_inheritance", "none")),
        )
        self.render_config = dict(harness.get("render", {}))
        if policy is None:
            spec = dict(self.config.get("policy", {"name": "homeostatic"}))
            if spec.get("name") == "llm_logit":
                spec.setdefault("kwargs", {}).setdefault(
                    "action_labels", [row["label"] for row in self.env.action_table]
                )
            policy = build_policy(spec)
        self.policy = policy
        if getattr(policy, "uses_genomes", False):
            backend = self.registry.backend
            if not hasattr(backend, "materialize"):
                raise ValueError("This policy needs a genome backend with adapters (harness.genome.backend: lora)")
            policy.attach_genome_source(
                lambda gid: backend.materialize(gid, self.registry.get(gid)), backend.release
            )
        self.hidden_writer = None
        capture = dict(harness.get("hidden_capture", {}))
        if capture.get("enabled") and getattr(policy, "capture_hidden", False):
            from agents.llm_policy import HiddenStateWriter

            self.hidden_writer = HiddenStateWriter(
                Path(capture.get("dir", self.output_dir / "activations")), str(capture.get("run_id", f"seed{self.seed}")),
                capture.get("layers", []), str(capture.get("dtype", "float16")),
            )
        self.action_rng = np.random.RandomState([self.seed, 1])
        self.genome_rng = np.random.RandomState([self.seed, 2])
        self.step_rows: List[Dict[str, object]] = []
        self.extinct = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.env.reset(seed=self.seed)
        for slot in self.env.live_slots():
            uid = self.env.uid_of_slot(slot)
            self.env.set_genome_id(uid, self.registry.create_founder(self.genome_rng))
            self.memory.add_founder(uid)

    def step(self) -> bool:
        """Advance one environment step. Returns ``done`` for the episode."""
        env = self.env
        live = env.live_slots()
        if not live:
            self.extinct = True
            return True
        views = [env.get_agent_view(slot) for slot in live]
        prompts = [render_prompt(v, self.memory.entries(v["uid"]), self.render_config) for v in views]
        masks = env.get_action_masks()[live]
        if getattr(self.policy, "uses_genomes", False):
            # Genome ids name each agent's heritable adapter; the policy still sees no views.
            genome_ids = [env.lineage[v["uid"]]["genome_id"] for v in views]
            probs = self.policy.action_probs(prompts, masks, genome_ids=genome_ids)
        else:
            probs = self.policy.action_probs(prompts, masks, views=views)
        diag = getattr(self.policy, "last_diagnostics", None)
        if self.hidden_writer is not None and getattr(self.policy, "last_hidden", None) is not None:
            self.hidden_writer.write(
                env.global_step, [v["uid"] for v in views],
                [env.lineage[v["uid"]]["genome_id"] for v in views], self.policy.last_hidden,
            )
        actions = np.full(env.num_agents, 6, dtype=int)
        for i, slot in enumerate(live):
            action = int(self.action_rng.choice(env.action_space_n, p=probs[i]))
            if masks[i, action] <= 0:
                raise RuntimeError(f"Policy chose illegal action {action} for slot {slot}")
            actions[slot] = action
        if self.log_policy:
            self._log_policy(views, live, actions, probs, diag)
        _, rewards, done, info = env.step(actions)

        failures = {f["uid"]: f["reason"] for f in info["birth_failures"]}
        for i, slot in enumerate(live):
            view = views[i]
            uid = view["uid"]
            action = int(actions[slot])
            label = env.action_labels[action]
            self.memory.record(
                uid,
                {
                    "episode": view["episode"],
                    "step": view["step"],
                    "view": summarize_view(view),
                    "food_here": own_cell_has_food(view),
                    "action": label,
                    "energy_before": view["energy"],
                    "energy_after": float(info["energies"][slot]),
                    "heard": heard_strings(view),
                },
            )
            pos_before, pos_after = info["positions_before"][slot], info["positions"][slot]
            self.step_rows.append(
                {
                    "episode": info["episode_id"],
                    "step": view["step"],
                    "global_step": info["global_step"] - 1,
                    "uid": uid,
                    "slot": slot,
                    "genome_id": env.lineage[uid]["genome_id"],
                    "action": action,
                    "action_label": label,
                    "action_name": env.action_names[action],
                    "legal_labels": "".join(
                        env.action_labels[a] for a in range(env.action_space_n) if masks[i, a] > 0
                    ),
                    "energy_before": view["energy"],
                    "energy_after": float(info["energies"][slot]),
                    "reward": float(rewards[slot]),
                    "row_before": pos_before[0],
                    "col_before": pos_before[1],
                    "row_after": pos_after[0],
                    "col_after": pos_after[1],
                    "died": int(info["died_this_step"][slot]),
                    "birth_failure_reason": failures.get(uid, ""),
                    "heard": " ".join(heard_strings(view)),
                }
            )
        # Births are resolved after the parent's memory entry for this step is recorded.
        for event in info["births"]:
            parent_gid = env.lineage[event["parent_uid"]]["genome_id"]
            child_gid = self.registry.create_child(parent_gid, self.genome_rng)
            env.set_genome_id(event["child_uid"], child_gid)
            self.memory.on_birth(event["parent_uid"], event["child_uid"])
        return bool(done) or not env.live_slots()

    def _log_policy(self, views, live, actions, probs, diag) -> None:
        env = self.env
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(probs > 0, probs * np.log(probs), 0.0)
        entropy = -plogp.sum(axis=1)
        fmt = lambda arr: ";".join(f"{float(x):.6g}" for x in arr)  # noqa: E731
        for i, slot in enumerate(live):
            view = views[i]
            row = {
                "episode": view["episode"], "step": view["step"], "global_step": env.global_step,
                "uid": view["uid"], "genome_id": _blank(env.lineage[view["uid"]]["genome_id"]),
                "action": int(actions[slot]), "probs": fmt(probs[i]), "entropy": float(entropy[i]),
                "label_mass": "", "legal_mass": "", "label_logprobs": "", "extra_logprobs": "",
            }
            if diag is not None:
                row["label_mass"] = float(diag["label_mass"][i])
                row["legal_mass"] = float(diag["legal_mass"][i])
                row["label_logprobs"] = fmt(diag["label_logprobs"][i])
                row["extra_logprobs"] = fmt(diag["extra_logprobs"][i])
            self.policy_rows.append(row)

    def run(self, episodes: Optional[int] = None) -> Dict[str, object]:
        episodes = int(episodes if episodes is not None else self.config.get("run", {}).get("episodes", 1))
        self.start()
        completed = 0
        for episode in range(episodes):
            if episode > 0:
                if not self.env.live_slots():
                    break
                self.env.start_next_episode()
            done = False
            while not done:
                done = self.step()
            completed += 1
            if not self.env.live_slots():
                self.extinct = True
                break
        return self.summary(completed)

    def summary(self, episodes_completed: int) -> Dict[str, object]:
        env = self.env
        return {
            "seed": self.seed,
            "episodes_completed": episodes_completed,
            "global_steps": env.global_step,
            "extinct": bool(self.extinct),
            "agents_ever": len(env.lineage),
            "births": len(env.birth_log),
            "birth_failures": len(env.birth_failure_log),
            "messages": len(env.message_log),
            "alive_at_end": len(env.live_slots()),
            "max_generation": max(int(r["generation"]) for r in env.lineage.values()) if env.lineage else 0,
        }

    def close(self) -> None:
        """Release the policy's resources (a vLLM engine process). Logs can still be written afterwards."""
        close = getattr(self.policy, "close", None)
        if close is not None:
            close()

    # ---------------------------------------------------------- counterfactuals
    def clone_state(self) -> Dict[str, object]:
        return {
            "env": self.env.clone_state(),
            "memory": self.memory.to_dict(),
            "registry": self.registry.to_dict(),
            "action_rng": deepcopy(self.action_rng.get_state()),
            "genome_rng": deepcopy(self.genome_rng.get_state()),
            "step_rows": deepcopy(self.step_rows),
            "policy_rows": deepcopy(self.policy_rows),
            "extinct": self.extinct,
        }

    def restore_state(self, state: Dict[str, object]) -> None:
        self.env.restore_state(state["env"])
        self.memory = MemoryBank.from_dict(state["memory"])
        self.registry.load_dict(state["registry"])
        self.action_rng.set_state(state["action_rng"])
        self.genome_rng.set_state(state["genome_rng"])
        self.step_rows = deepcopy(state["step_rows"])
        self.policy_rows = deepcopy(state.get("policy_rows", []))
        self.extinct = bool(state["extinct"])

    # ------------------------------------------------------------------ output
    def write_logs(self, output_dir: Path) -> Dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        env = self.env
        messages = [
            {
                "episode": m["episode"], "step": m["step"], "global_step": m["global_step"],
                "sender_uid": m["sender_uid"], "symbol": m["symbol"],
                "sender_row": m["sender_position"][0], "sender_col": m["sender_position"][1],
                "recipient_uids": ";".join(str(u) for u in m["recipient_uids"]),
                "sender_died_this_step": int(m["sender_died_this_step"]),
            }
            for m in env.message_log
        ]
        births = [
            {
                "episode": b["episode"], "step": b["step"], "global_step": b["global_step"],
                "parent_uid": b["parent_uid"], "child_uid": b["child_uid"], "slot": b["slot"],
                "child_row": b["position"][0], "child_col": b["position"][1],
                "parent_genome_id": _blank(env.lineage[b["parent_uid"]]["genome_id"]),
                "child_genome_id": _blank(env.lineage[b["child_uid"]]["genome_id"]),
            }
            for b in env.birth_log
        ]
        lineage = [
            {key: _blank(record[key]) for key in LINEAGE_COLUMNS}
            for _, record in sorted(env.lineage.items())
        ]
        paths = {}
        for name, columns, rows in (
            ("steps.csv", STEPS_COLUMNS, self.step_rows),
            ("messages.csv", MESSAGES_COLUMNS, messages),
            ("births.csv", BIRTHS_COLUMNS, births),
            ("lineage.csv", LINEAGE_COLUMNS, lineage),
            ("policy.csv", POLICY_COLUMNS, self.policy_rows),
            ("birth_failures.csv", BIRTH_FAILURE_COLUMNS,
             [{k: _blank(f.get(k)) for k in BIRTH_FAILURE_COLUMNS} for f in env.birth_failure_log]),
        ):
            path = output_dir / name
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            paths[name] = path
        (output_dir / "genomes.json").write_text(json.dumps(self.registry.to_dict(), indent=1), encoding="utf-8")
        if hasattr(self.registry.backend, "materialize"):
            from agents.genome_lora import GENOME_LOG_COLUMNS, genome_log_rows

            path = output_dir / "genomes.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=GENOME_LOG_COLUMNS)
                writer.writeheader()
                for row in genome_log_rows(self.registry):
                    writer.writerow(row)
            paths["genomes.csv"] = path
        return paths


def resolve_output_dir(value: Optional[str]) -> Path:
    path = Path(value or "runs/v2/default")
    return path if path.is_absolute() else PROJECT_ROOT / path


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Run a Viability World II lineage run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output_dir = resolve_output_dir(args.output_dir or config.get("output_dir"))
    runner = LineageRunner(config, output_dir=output_dir)
    try:
        t0 = time.perf_counter()
        summary = runner.run(episodes=args.episodes)
        wall = time.perf_counter() - t0
        agent_steps = len(runner.step_rows)
        summary.update({"wall_seconds": wall, "agent_steps": agent_steps,
                        "seconds_per_agent_step": wall / agent_steps if agent_steps else None})
        runner.write_logs(output_dir)
        (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps({"output_dir": str(output_dir), **summary}), flush=True)
        return summary
    finally:
        runner.close()  # also after an error; see VLLMScorer.close


def finish_process(seconds: float = 120.0) -> None:
    """Call when all work is done, so that nothing left over can keep this process from exiting.

    A safety net behind ``VLLMScorer.close``. Stops child processes that are still running: besides blocking the
    exit, they would hold the output pipe open and keep the runbook's ``tee`` waiting. Then, if Python has not
    exited after ``seconds``, prints every thread's stack and exits with status 1, which the runbook accepts if the
    results are complete.
    """
    from agents.llm_policy import stop_processes

    left = stop_processes(multiprocessing.active_children())
    if left:
        print(f"WARNING: stopped {len(left)} child process(es) still running at the end", file=sys.stderr, flush=True)
    faulthandler.dump_traceback_later(seconds, exit=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        finish_process()
