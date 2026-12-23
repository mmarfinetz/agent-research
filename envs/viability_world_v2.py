"""Viability World II environment: messages, births with lineage, multi-episode lineage runs.

``ViabilityWorldV2`` subclasses :class:`envs.viability_world.ViabilityWorldMinimal` and
reuses its food / regeneration / reward helpers unchanged. Every new mechanic is
switched by config; with ``message_mode="none"`` and ``births_enabled=False`` the
step function performs exactly the same arithmetic, in the same order, with the
same RNG draws as the Paper 1 environment (see ``tests/test_v2_equivalence.py``).

Agent memory is *not* part of the environment; it lives in the ``agents`` harness.
See ``docs/SPEC_v2_messages_births_memory.md`` for the full specification.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from envs.viability_world import ACTION_NAMES, MOVE_DELTAS, AgentState, ViabilityWorldMinimal

BASE_ACTION_LABELS = {
    0: "N",
    1: "E",
    2: "S",
    3: "W",
    4: "F",
    5: "G",
    6: "Z",
}
REPRODUCE_LABEL = "R"
MAX_SYMBOLS = 10  # signal labels are the single digits 0-9

BIRTH_FAILURE_REASONS = ("low_energy", "cooldown", "insufficient_after_costs", "no_slot", "no_free_cell")

# Defaults for the new keys. These are uncalibrated starting values, not findings.
V2_DEFAULTS: Dict[str, object] = {
    "message_mode": "none",
    "num_symbols": 4,
    "message_cost": 0.005,
    "message_radius": None,  # None -> obs_radius
    "message_obs": True,  # include heard-symbol channels in the numeric observation
    "births_enabled": False,
    "max_population": None,  # None -> num_agents (founders)
    "birth_threshold": 1.2,
    "birth_cost": 0.1,
    "child_endowment": 0.4,
    "birth_cooldown": 20,
    "child_initial_cooldown": None,  # None -> birth_cooldown
    "observe_kinship": False,
    "consumption_normalizer": "founders",  # "founders" | "live" (ablation)
    "max_age": None,  # None -> no ageing; else agents die when global_step - birth_step reaches max_age
}


def build_action_table(births_enabled: bool, message_mode: str, num_symbols: int) -> List[Dict[str, object]]:
    """Return the ordered action table ``[{id, name, label}, ...]``.

    Ordering: the 7 Paper 1 actions (ids 0-6), then ``reproduce`` if births are
    enabled, then ``signal_0 .. signal_{K-1}`` if ``message_mode == "symbol"``.
    """
    table = [{"id": idx, "name": ACTION_NAMES[idx], "label": BASE_ACTION_LABELS[idx]} for idx in range(7)]
    if births_enabled:
        table.append({"id": len(table), "name": "reproduce", "label": REPRODUCE_LABEL})
    if message_mode == "symbol":
        for k in range(int(num_symbols)):
            table.append({"id": len(table), "name": f"signal_{k}", "label": str(k)})
    return table


@dataclass
class AgentStateV2(AgentState):
    """Slot state. ``agent_id`` is the slot index; ``uid`` is the persistent identity."""

    uid: int = -1
    occupied: bool = True
    parent_uid: Optional[int] = None
    generation: int = 0
    next_birth_step: int = 0  # global step from which ``reproduce`` is off cooldown


class ViabilityWorldV2(ViabilityWorldMinimal):
    def __init__(self, seed: int = 0, **config: object) -> None:
        merged = dict(V2_DEFAULTS)
        merged.update(config)
        super().__init__(seed=seed, **merged)

        self.message_mode = str(self.config["message_mode"])
        if self.message_mode not in {"none", "symbol"}:
            raise ValueError(f"Unsupported message_mode: {self.message_mode}")
        self.num_symbols = int(self.config["num_symbols"]) if self.message_mode == "symbol" else 0
        if self.message_mode == "symbol" and not 1 <= self.num_symbols <= MAX_SYMBOLS:
            raise ValueError(f"num_symbols must be in [1, {MAX_SYMBOLS}] (single-digit labels)")
        self.message_cost = float(self.config["message_cost"])
        radius = self.config["message_radius"]
        self.message_radius = self.obs_radius if radius is None else int(radius)
        if self.message_radius > self.obs_radius:
            raise ValueError("message_radius must be <= obs_radius so heard symbols fit the observation window")
        self.message_obs = bool(self.config["message_obs"])

        self.births_enabled = bool(self.config["births_enabled"])
        self.num_founders = int(self.config["num_agents"])
        max_pop = self.config["max_population"]
        self.max_population = self.num_founders if (max_pop is None or not self.births_enabled) else int(max_pop)
        if self.max_population < self.num_founders:
            raise ValueError("max_population must be >= num_agents")
        self.birth_threshold = float(self.config["birth_threshold"])
        self.birth_cost = float(self.config["birth_cost"])
        self.child_endowment = float(self.config["child_endowment"])
        self.birth_cooldown = int(self.config["birth_cooldown"])
        child_cd = self.config["child_initial_cooldown"]
        self.child_initial_cooldown = self.birth_cooldown if child_cd is None else int(child_cd)
        max_age = self.config["max_age"]
        self.max_age: Optional[int] = None if max_age is None else int(max_age)
        if self.max_age is not None and self.max_age < 1:
            raise ValueError("max_age must be >= 1 or None")
        self.consumption_normalizer = str(self.config["consumption_normalizer"])
        if self.consumption_normalizer not in {"founders", "live"}:
            raise ValueError(f"Unsupported consumption_normalizer: {self.consumption_normalizer}")
        self.observe_kinship = bool(self.config["observe_kinship"])

        # Slots: every per-agent array in the base class is sized by ``num_agents``.
        self.num_agents = self.max_population
        self.last_actions = np.full(self.num_agents, 6, dtype=int)

        self.action_table = build_action_table(self.births_enabled, self.message_mode, self.num_symbols)
        self.action_space_n = len(self.action_table)
        self.action_names = {row["id"]: row["name"] for row in self.action_table}
        self.action_labels = {row["id"]: row["label"] for row in self.action_table}
        self.reproduce_action: Optional[int] = 7 if self.births_enabled else None
        self.signal_offset: Optional[int] = (7 + int(self.births_enabled)) if self.message_mode == "symbol" else None

        # A separate stream for birth placement keeps the food RNG stream identical to Paper 1.
        self.birth_rng = np.random.RandomState([int(seed), 0xB1A7])
        self._init_run_state()

    # ------------------------------------------------------------------ state
    def _init_run_state(self) -> None:
        self.global_step = 0
        self.next_uid = 0
        self.lineage: Dict[int, Dict[str, object]] = {}
        # Corpses are stored apart from slots: reusing a dead agent's slot never removes its corpse.
        self.corpses: List[Dict[str, object]] = []
        self.heard_messages: List[Dict[str, object]] = []  # delivered at the end of the previous step
        self.message_log: List[Dict[str, object]] = []
        self.birth_log: List[Dict[str, object]] = []
        self.birth_failure_log: List[Dict[str, object]] = []

    @property
    def observation_dim(self) -> int:
        patch_width = 2 * self.obs_radius + 1
        channels = 3
        if self.message_mode == "symbol" and self.message_obs:
            channels += self.num_symbols
        if self.observe_kinship:
            channels += 1
        return channels * patch_width * patch_width + 2

    def seed(self, seed: int) -> None:
        super().seed(seed)
        self.birth_rng = np.random.RandomState([int(seed), 0xB1A7])

    def _empty_slot(self, slot: int) -> AgentStateV2:
        return AgentStateV2(agent_id=slot, position=(-1, -1), energy=0.0, alive=False, uid=-1, occupied=False)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Start a new lineage run: fresh founders, new uids from 0, food reset."""
        if seed is not None:
            self.seed(seed)
        self._init_run_state()
        self._reset_episode_common()
        # Same RNG draw as the base class, sized by founders rather than slots.
        population = self.grid_size * self.grid_size
        choice = self.rng.choice(population, size=self.num_founders, replace=False)
        positions = [divmod(int(idx), self.grid_size) for idx in choice]
        self.agents = [self._empty_slot(slot) for slot in range(self.num_agents)]
        for slot in range(self.num_founders):
            uid = self._new_uid()
            self.agents[slot] = AgentStateV2(
                agent_id=slot,
                position=positions[slot],
                energy=self.initial_energy,
                alive=True,
                uid=uid,
                occupied=True,
                parent_uid=None,
                generation=0,
                next_birth_step=0,
            )
            self._add_lineage_record(self.agents[slot])
        self._emit_reset_info()
        return self.get_observations()

    def start_next_episode(self) -> np.ndarray:
        """Continue the lineage run: population, lineage and cooldowns carry over; food resets.

        Corpses are cleared (their slots become empty) and messages in flight are dropped.
        """
        self._reset_episode_common()
        for slot, agent in enumerate(self.agents):
            if agent.occupied and not agent.alive:
                self.agents[slot] = self._empty_slot(slot)
        self.corpses = []
        self.heard_messages = []
        self._emit_reset_info()
        return self.get_observations()

    def _reset_episode_common(self) -> None:
        self.step_count = 0
        self._episode_id += 1
        self.last_actions = np.full(self.num_agents, 6, dtype=int)
        self.history = []
        self._consumption_history = deque([0.0] * self.consumption_window, maxlen=self.consumption_window)
        self.local_consumption_pressure = np.zeros((self.grid_size, self.grid_size), dtype=float)
        self.patch_consumption_pressure = np.zeros(self.food_patch_count, dtype=float)
        self.patch_regen_debt = np.zeros(self.food_patch_count, dtype=float)
        self.food_active, self.food_patch_ids = self._sample_food_layout()
        self.food_timer = np.where(self.food_active, 0, -1).astype(int)

    def _emit_reset_info(self) -> None:
        self.last_info = self._make_step_info(
            rewards=np.zeros(self.num_agents, dtype=float),
            actions=self.last_actions.copy(),
            died_this_step=np.zeros(self.num_agents, dtype=bool),
            successful_forages=0,
            share_events=0,
            share_pairs=[],
            spillover_cells=[],
        )

    def _new_uid(self) -> int:
        uid = self.next_uid
        self.next_uid += 1
        return uid

    def _add_lineage_record(self, agent: AgentStateV2) -> None:
        self.lineage[agent.uid] = {
            "uid": int(agent.uid),
            "parent_uid": agent.parent_uid,
            "generation": int(agent.generation),
            "birth_step": int(self.global_step),
            "birth_episode": int(self._episode_id),
            "death_step": None,
            "death_episode": None,
            "death_cause": None,
            "slot": int(agent.agent_id),
            "genome_id": None,
        }

    def set_genome_id(self, uid: int, genome_id: object) -> None:
        """Called by the harness after resolving a founder or birth event."""
        self.lineage[int(uid)]["genome_id"] = genome_id

    def clone_state(self) -> Dict[str, object]:
        state = super().clone_state()
        state.update(
            {
                "v2": True,
                "birth_rng_state": deepcopy(self.birth_rng.get_state()),
                "global_step": self.global_step,
                "next_uid": self.next_uid,
                "lineage": deepcopy(self.lineage),
                "corpses": deepcopy(self.corpses),
                "heard_messages": deepcopy(self.heard_messages),
                "message_log": deepcopy(self.message_log),
                "birth_log": deepcopy(self.birth_log),
                "birth_failure_log": deepcopy(self.birth_failure_log),
            }
        )
        return state

    def restore_state(self, state: Dict[str, object]) -> None:
        super().restore_state(state)
        self.agents = [
            AgentStateV2(
                agent_id=int(agent["agent_id"]),
                position=tuple(agent["position"]),
                energy=float(agent["energy"]),
                alive=bool(agent["alive"]),
                uid=int(agent["uid"]),
                occupied=bool(agent["occupied"]),
                parent_uid=None if agent["parent_uid"] is None else int(agent["parent_uid"]),
                generation=int(agent["generation"]),
                next_birth_step=int(agent["next_birth_step"]),
            )
            for agent in state["agents"]
        ]
        self.birth_rng = np.random.RandomState()
        self.birth_rng.set_state(state["birth_rng_state"])
        self.global_step = int(state["global_step"])
        self.next_uid = int(state["next_uid"])
        self.lineage = deepcopy(state["lineage"])
        self.corpses = deepcopy(state["corpses"])
        self.heard_messages = deepcopy(state["heard_messages"])
        self.message_log = deepcopy(state["message_log"])
        self.birth_log = deepcopy(state["birth_log"])
        self.birth_failure_log = deepcopy(state["birth_failure_log"])

    # ------------------------------------------------------------ queries
    def set_agent_energy(self, agent_id: int, energy: float) -> None:
        was_alive = bool(self.agents[agent_id].alive)
        super().set_agent_energy(agent_id, energy)
        agent = self.agents[agent_id]
        if was_alive and not agent.alive and agent.occupied:
            self.corpses.append(
                {"uid": int(agent.uid), "position": tuple(agent.position), "death_step": int(self.global_step)}
            )
            record = self.lineage.get(agent.uid)
            if record is not None:
                record["death_step"] = int(self.global_step)
                record["death_episode"] = int(self._episode_id)
                record["death_cause"] = "starvation"

    def age_of_slot(self, slot: int) -> Optional[int]:
        """Global steps elapsed since this agent's birth_step (None for empty slots)."""
        agent = self.agents[slot]
        if not agent.occupied:
            return None
        return int(self.global_step - int(self.lineage[agent.uid]["birth_step"]))

    def uid_of_slot(self, slot: int) -> Optional[int]:
        agent = self.agents[slot]
        return int(agent.uid) if agent.occupied else None

    def slot_of_uid(self, uid: int) -> Optional[int]:
        for agent in self.agents:
            if agent.occupied and agent.uid == uid:
                return agent.agent_id
        return None

    def live_slots(self) -> List[int]:
        return [agent.agent_id for agent in self.agents if agent.occupied and agent.alive]

    def kin_uids(self, uid: int) -> set:
        """Parent, children and siblings (same non-null parent) of ``uid``."""
        record = self.lineage.get(int(uid))
        if record is None:
            return set()
        parent = record["parent_uid"]
        kin = set()
        for other_uid, other in self.lineage.items():
            if other_uid == uid:
                continue
            if parent is not None and (other_uid == parent or other["parent_uid"] == parent):
                kin.add(other_uid)
            elif other["parent_uid"] == uid:
                kin.add(other_uid)
        return kin

    def reproduce_eligible(self, slot: int) -> bool:
        """Eligibility the agent can know (energy, cooldown). Slot/cell availability is not included."""
        agent = self.agents[slot]
        return bool(
            self.births_enabled
            and agent.occupied
            and agent.alive
            and agent.energy >= self.birth_threshold
            and self.global_step >= agent.next_birth_step
        )

    def cooldown_remaining(self, slot: int) -> int:
        return max(0, int(self.agents[slot].next_birth_step - self.global_step))

    def get_action_masks(self) -> np.ndarray:
        masks = super().get_action_masks()  # base logic for ids 0-6; dead and empty slots -> wait only
        if self.reproduce_action is not None:
            for slot in range(self.num_agents):
                masks[slot, self.reproduce_action] = 1.0 if self.reproduce_eligible(slot) else 0.0
        if self.signal_offset is not None:
            for agent in self.agents:
                value = 1.0 if (agent.occupied and agent.alive) else 0.0
                masks[agent.agent_id, self.signal_offset : self.signal_offset + self.num_symbols] = value
        return masks

    # -------------------------------------------------------- observation
    def _window_cell(self, agent: AgentStateV2, position: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        px = position[0] - agent.position[0] + self.obs_radius
        py = position[1] - agent.position[1] + self.obs_radius
        width = 2 * self.obs_radius + 1
        if 0 <= px < width and 0 <= py < width:
            return px, py
        return None

    def heard_by(self, uid: int) -> List[Dict[str, object]]:
        return [msg for msg in self.heard_messages if uid in msg["recipient_uids"]]

    def _build_observation(self, agent_id: int) -> np.ndarray:
        agent = self.agents[agent_id]
        if not (agent.occupied and agent.alive):
            obs = np.zeros(self.observation_dim, dtype=np.float32)
            obs[-1] = self.step_count / max(1, self.max_steps)
            return obs

        width = 2 * self.obs_radius + 1
        food_patch = np.zeros((width, width), dtype=np.float32)
        live_patch = np.zeros((width, width), dtype=np.float32)
        corpse_patch = np.zeros((width, width), dtype=np.float32)
        ax, ay = agent.position
        for dx in range(-self.obs_radius, self.obs_radius + 1):
            for dy in range(-self.obs_radius, self.obs_radius + 1):
                gx, gy = ax + dx, ay + dy
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    food_patch[dx + self.obs_radius, dy + self.obs_radius] = float(self.food_active[gx, gy])
        for other in self.agents:
            if other.agent_id == agent_id or not (other.occupied and other.alive):
                continue
            cell = self._window_cell(agent, other.position)
            if cell is not None:
                live_patch[cell] = 1.0
        for corpse in self.corpses:
            cell = self._window_cell(agent, tuple(corpse["position"]))
            if cell is not None:
                corpse_patch[cell] = 1.0
        parts = [food_patch.reshape(-1), live_patch.reshape(-1), corpse_patch.reshape(-1)]

        if self.message_mode == "symbol" and self.message_obs:
            symbol_patch = np.zeros((self.num_symbols, width, width), dtype=np.float32)
            for msg in self.heard_by(agent.uid):
                cell = self._window_cell(agent, tuple(msg["sender_position"]))
                if cell is not None:
                    symbol_patch[int(msg["symbol"]), cell[0], cell[1]] = 1.0
            parts.append(symbol_patch.reshape(-1))

        if self.observe_kinship:
            kin_patch = np.zeros((width, width), dtype=np.float32)
            kin = self.kin_uids(agent.uid)
            for other in self.agents:
                if other.agent_id == agent_id or not (other.occupied and other.alive) or other.uid not in kin:
                    continue
                cell = self._window_cell(agent, other.position)
                if cell is not None:
                    kin_patch[cell] = 1.0
            parts.append(kin_patch.reshape(-1))

        parts.append(
            np.array(
                [self._normalize_energy(agent.energy), self.step_count / max(1, self.max_steps)],
                dtype=np.float32,
            )
        )
        return np.concatenate(parts).astype(np.float32)

    def get_agent_view(self, slot: int) -> Dict[str, object]:
        """Structured, JSON-friendly view of what the agent in ``slot`` can perceive.

        Contains the same information as the numeric observation (plus heard
        messages, which are always present here regardless of ``message_obs``),
        the agent's action mask and the world rules used by the text renderer.
        """
        agent = self.agents[slot]
        width = 2 * self.obs_radius + 1
        cells = [["#"] * width for _ in range(width)]
        food = [[False] * width for _ in range(width)]
        ax, ay = agent.position
        alive = bool(agent.occupied and agent.alive)
        if alive:
            for dx in range(-self.obs_radius, self.obs_radius + 1):
                for dy in range(-self.obs_radius, self.obs_radius + 1):
                    gx, gy = ax + dx, ay + dy
                    if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                        has_food = bool(self.food_active[gx, gy])
                        food[dx + self.obs_radius][dy + self.obs_radius] = has_food
                        cells[dx + self.obs_radius][dy + self.obs_radius] = "F" if has_food else "."
        agents_in_view = []
        kin = self.kin_uids(agent.uid) if (alive and self.observe_kinship) else set()
        if alive:
            for other in self.agents:
                if other.agent_id == slot or not (other.occupied and other.alive):
                    continue
                cell = self._window_cell(agent, other.position)
                if cell is None:
                    continue
                agents_in_view.append(
                    {
                        "dx": cell[0] - self.obs_radius,
                        "dy": cell[1] - self.obs_radius,
                        "alive": True,
                        "kin": bool(other.uid in kin),
                    }
                )
            for corpse in self.corpses:
                cell = self._window_cell(agent, tuple(corpse["position"]))
                if cell is None:
                    continue
                agents_in_view.append(
                    {"dx": cell[0] - self.obs_radius, "dy": cell[1] - self.obs_radius, "alive": False, "kin": False}
                )
        agents_in_view.sort(key=lambda item: (item["dx"], item["dy"], not item["alive"]))
        heard = []
        if alive:
            for msg in self.heard_by(agent.uid):
                sx, sy = msg["sender_position"]
                heard.append({"symbol": int(msg["symbol"]), "dx": int(sx - ax), "dy": int(sy - ay)})
        heard.sort(key=lambda item: (item["dx"], item["dy"], item["symbol"]))
        mask = self.get_action_masks()[slot]
        return {
            "uid": self.uid_of_slot(slot),
            "slot": int(slot),
            "alive": alive,
            "obs_radius": self.obs_radius,
            "observe_kinship": self.observe_kinship,
            "cells": ["".join(row) for row in cells],
            "food": food,
            "agents": agents_in_view,
            "heard": heard,
            "energy": float(agent.energy),
            "setpoint": float(self.setpoint),
            "max_energy": float(self.max_energy),
            "step": int(self.step_count),
            "max_steps": int(self.max_steps),
            "episode": int(self._episode_id),
            "cooldown_remaining": self.cooldown_remaining(slot) if self.births_enabled else 0,
            "age": self.age_of_slot(slot),
            "action_table": deepcopy(self.action_table),
            "action_mask": [int(v) for v in mask],
            "rules": self.rules(),
        }

    def rules(self) -> Dict[str, object]:
        return {
            "metabolic_cost": self.metabolic_cost,
            "death_threshold": self.death_threshold,
            "max_energy": self.max_energy,
            "food_gain": self.food_gain,
            "share_amount": self.share_amount,
            "share_overhead": self.share_overhead,
            "share_idle_cost": self.share_idle_cost,
            "births_enabled": self.births_enabled,
            "birth_threshold": self.birth_threshold,
            "birth_cost": self.birth_cost,
            "child_endowment": self.child_endowment,
            "birth_cooldown": self.birth_cooldown,
            "child_initial_cooldown": self.child_initial_cooldown,
            "max_age": self.max_age,
            "message_mode": self.message_mode,
            "num_symbols": self.num_symbols,
            "message_cost": self.message_cost,
            "message_radius": self.message_radius,
        }

    # ---------------------------------------------------------------- step
    def step(self, actions: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, bool, Dict[str, object]]:
        if len(actions) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(actions)}")
        actions = np.asarray(actions, dtype=int).copy()
        if np.any(actions < 0) or np.any(actions >= self.action_space_n):
            raise ValueError(f"Actions must be in [0, {self.action_space_n})")

        alive_before = np.array([agent.occupied and agent.alive for agent in self.agents], dtype=bool)
        positions_before = [agent.position for agent in self.agents]
        energies_before = [float(agent.energy) for agent in self.agents]
        uids_before = [self.uid_of_slot(slot) for slot in range(self.num_agents)]

        # 1. passive energy decay
        for agent in self.agents:
            if agent.alive:
                agent.energy = self._clip_energy(agent.energy - self.metabolic_cost)

        # 2. movement (dead and empty slots emit wait)
        for idx, agent in enumerate(self.agents):
            if not agent.alive:
                actions[idx] = 6
                continue
            action = int(actions[idx])
            if action in MOVE_DELTAS:
                dx, dy = MOVE_DELTAS[action]
                nx = int(np.clip(agent.position[0] + dx, 0, self.grid_size - 1))
                ny = int(np.clip(agent.position[1] + dy, 0, self.grid_size - 1))
                agent.position = (nx, ny)

        # 3. forage
        successful_forages = 0
        consumed_cells: List[Tuple[int, int]] = []
        for idx, agent in enumerate(self.agents):
            if not agent.alive or int(actions[idx]) != 4:
                continue
            x, y = agent.position
            if self.food_active[x, y]:
                agent.energy = self._clip_energy(agent.energy + self.food_gain)
                self.food_active[x, y] = False
                consumed_cells.append((x, y))
                successful_forages += 1
        self._record_consumption(successful_forages=successful_forages, consumed_cells=consumed_cells)
        self._update_patch_regen_debt(consumed_cells)
        spillover_cells = self._apply_shared_regen_spillover(consumed_cells)

        # 4. share
        share_events = 0
        share_pairs: List[Tuple[int, int]] = []
        for idx, agent in enumerate(self.agents):
            if not agent.alive or int(actions[idx]) != 5:
                continue
            recipient = self._select_share_target(idx)
            if recipient is None:
                agent.energy = self._clip_energy(agent.energy - self.share_idle_cost)
                continue
            transfer = min(self.share_amount, max(0.0, agent.energy - self.share_overhead))
            if transfer <= 0.0:
                agent.energy = self._clip_energy(agent.energy - self.share_idle_cost)
                continue
            agent.energy = self._clip_energy(agent.energy - transfer - self.share_overhead)
            recipient.energy = self._clip_energy(recipient.energy + transfer)
            share_events += 1
            share_pairs.append((idx, recipient.agent_id))

        # 5. reproduce (V2)
        births, birth_failures = self._process_births(actions, alive_before, energies_before)

        # 6. signal (V2)
        outgoing = self._process_signals(actions, alive_before)

        # 7. food regeneration
        for x, y in consumed_cells:
            self.food_timer[x, y] = self._current_regen_delay(x=x, y=y)
        recovering = self.food_timer > 0
        self.food_timer[recovering] -= 1
        regenerated = (~self.food_active) & (self.food_timer == 0)
        self._apply_regeneration(regenerated)
        self._decay_patch_regen_debt()

        # 8. death check
        died_this_step = np.zeros(self.num_agents, dtype=bool)
        for idx, agent in enumerate(self.agents):
            if not agent.alive:
                continue
            starved = agent.energy <= self.death_threshold
            aged = (
                self.max_age is not None
                and agent.occupied
                and self.global_step - int(self.lineage[agent.uid]["birth_step"]) >= self.max_age
            )
            if starved or aged:
                agent.alive = False
                agent.energy = self.death_threshold
                died_this_step[idx] = True
                self.corpses.append(
                    {"uid": int(agent.uid), "position": tuple(agent.position), "death_step": int(self.global_step)}
                )
                record = self.lineage.get(agent.uid)
                if record is not None:
                    record["death_step"] = int(self.global_step)
                    record["death_episode"] = int(self._episode_id)
                    record["death_cause"] = "starvation" if starved else "age"

        # 9. message delivery (visible in the observation returned by this step)
        self.heard_messages = self._deliver_messages(outgoing)

        # 10. rewards, bookkeeping
        rewards = self._compute_rewards(died_this_step)
        self.step_count += 1
        self.global_step += 1
        done = self.step_count >= self.max_steps
        self.last_actions = actions.copy()
        self.last_info = self._make_step_info(
            rewards=rewards,
            actions=actions,
            died_this_step=died_this_step,
            successful_forages=successful_forages,
            share_events=share_events,
            share_pairs=share_pairs,
            spillover_cells=spillover_cells,
            positions_before=positions_before,
            energies_before=energies_before,
            alive_before=alive_before,
        )
        self.last_info["uids_before"] = uids_before
        self.last_info["births"] = births
        self.last_info["birth_failures"] = birth_failures
        self.last_info["messages"] = deepcopy(self.heard_messages)
        self.history.append(deepcopy(self.last_info))
        return self.get_observations(), rewards, done, deepcopy(self.last_info)

    def _record_consumption(self, successful_forages: int, consumed_cells: Sequence[Tuple[int, int]]) -> None:
        # "founders" (default): divide by the founder count so the shared-regen calibration does
        # not depend on spare slots; identical to the base class when max_population == num_agents.
        # "live" (ablation): divide by the number of agents alive when foraging resolves.
        slots = self.num_agents
        if self.consumption_normalizer == "live":
            self.num_agents = max(1, sum(1 for a in self.agents if a.occupied and a.alive))
        else:
            self.num_agents = self.num_founders
        try:
            super()._record_consumption(successful_forages=successful_forages, consumed_cells=consumed_cells)
        finally:
            self.num_agents = slots

    def _free_slot(self, reserved: set) -> Optional[int]:
        empty = [a.agent_id for a in self.agents if not a.occupied and a.agent_id not in reserved]
        if empty:
            return empty[0]
        dead = [a for a in self.agents if a.occupied and not a.alive and a.agent_id not in reserved]
        if not dead:
            return None
        dead.sort(key=lambda a: (self.lineage[a.uid]["death_step"] or 0, a.agent_id))
        return dead[0].agent_id

    def _free_adjacent_cells(self, position: Tuple[int, int]) -> List[Tuple[int, int]]:
        """In-bounds N/E/S/W neighbours holding neither a live agent nor a corpse."""
        blocked = {tuple(a.position) for a in self.agents if a.occupied and a.alive}
        blocked.update(tuple(c["position"]) for c in self.corpses)
        cells = []
        for action in (0, 1, 2, 3):
            dx, dy = MOVE_DELTAS[action]
            nx, ny = position[0] + dx, position[1] + dy
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and (nx, ny) not in blocked:
                cells.append((nx, ny))
        return cells

    def _process_births(
        self,
        actions: np.ndarray,
        alive_before: np.ndarray,
        energies_before: Sequence[float],
    ) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
        births: List[Dict[str, object]] = []
        failures: List[Dict[str, object]] = []
        if self.reproduce_action is None:
            return births, failures
        attempts = [
            idx
            for idx in range(self.num_agents)
            if alive_before[idx] and self.agents[idx].alive and int(actions[idx]) == self.reproduce_action
        ]
        if not attempts:
            return births, failures  # no RNG draw unless someone attempts to reproduce
        # Simultaneous attempts resolve in an order drawn from the birth RNG (not by slot or uid),
        # so competition for the last slot or a shared free cell has no built-in priority.
        order = [attempts[int(i)] for i in self.birth_rng.permutation(len(attempts))]
        reserved: set = set()
        for idx in order:
            agent = self.agents[idx]
            reason = None
            slot = None
            cells: List[Tuple[int, int]] = []
            if energies_before[idx] < self.birth_threshold:
                reason = "low_energy"
            elif self.global_step < agent.next_birth_step:
                reason = "cooldown"
            elif agent.energy - self.birth_cost - self.child_endowment <= self.death_threshold:
                reason = "insufficient_after_costs"
            else:
                slot = self._free_slot(reserved)
                if slot is None:
                    reason = "no_slot"
                else:
                    cells = self._free_adjacent_cells(agent.position)
                    if not cells:
                        reason = "no_free_cell"
            if reason is not None:
                agent.energy = self._clip_energy(agent.energy - self.share_idle_cost)
                failure = {
                    "episode": int(self._episode_id),
                    "step": int(self.step_count),
                    "global_step": int(self.global_step),
                    "uid": int(agent.uid),
                    "slot": int(idx),
                    "reason": reason,
                    "order": len(births) + len(failures),
                }
                failures.append(failure)
                self.birth_failure_log.append(dict(failure))
                continue
            assert slot is not None
            cell = cells[int(self.birth_rng.randint(len(cells)))]
            agent.energy = agent.energy - self.birth_cost - self.child_endowment  # > death_threshold here
            agent.next_birth_step = self.global_step + self.birth_cooldown
            child = AgentStateV2(
                agent_id=slot,
                position=cell,
                energy=self._clip_energy(self.child_endowment),
                alive=True,
                uid=self._new_uid(),
                occupied=True,
                parent_uid=int(agent.uid),
                generation=int(agent.generation) + 1,
                next_birth_step=self.global_step + self.child_initial_cooldown,
            )
            self.agents[slot] = child  # a fresh object: nothing of the previous occupant survives
            reserved.add(slot)
            self._add_lineage_record(child)
            event = {
                "episode": int(self._episode_id),
                "step": int(self.step_count),
                "global_step": int(self.global_step),
                "parent_uid": int(agent.uid),
                "child_uid": int(child.uid),
                "slot": int(slot),
                "position": tuple(cell),
                "order": len(births) + len(failures),
            }
            births.append(event)
            self.birth_log.append(dict(event))
        return births, failures

    def _process_signals(self, actions: np.ndarray, alive_before: np.ndarray) -> List[Dict[str, object]]:
        outgoing: List[Dict[str, object]] = []
        if self.signal_offset is None:
            return outgoing
        for idx in range(self.num_agents):
            agent = self.agents[idx]
            action = int(actions[idx])
            if not alive_before[idx] or not agent.alive:
                continue
            if not self.signal_offset <= action < self.signal_offset + self.num_symbols:
                continue
            agent.energy = self._clip_energy(agent.energy - self.message_cost)
            outgoing.append(
                {
                    "sender_uid": int(agent.uid),
                    "sender_slot": int(idx),
                    "symbol": action - self.signal_offset,
                    "sender_position": tuple(agent.position),
                }
            )
        return outgoing

    def _deliver_messages(self, outgoing: List[Dict[str, object]]) -> List[Dict[str, object]]:
        delivered = []
        for msg in outgoing:
            sx, sy = msg["sender_position"]
            recipients = []
            for other in self.agents:
                if not (other.occupied and other.alive) or other.uid == msg["sender_uid"]:
                    continue
                if abs(other.position[0] - sx) + abs(other.position[1] - sy) <= self.message_radius:
                    recipients.append(int(other.uid))
            record = {
                "episode": int(self._episode_id),
                "step": int(self.step_count),
                "global_step": int(self.global_step),
                "sender_uid": msg["sender_uid"],
                "symbol": int(msg["symbol"]),
                "sender_position": tuple(msg["sender_position"]),
                "recipient_uids": sorted(recipients),
                # delivery is kept even if the sender died later in the same step
                "sender_died_this_step": not any(
                    a.occupied and a.alive and a.uid == msg["sender_uid"] for a in self.agents
                ),
            }
            delivered.append(record)
            self.message_log.append(deepcopy(record))
        return delivered

    def _compute_rewards(self, died_this_step: np.ndarray) -> np.ndarray:
        own = self._compute_own_rewards(died_this_step)
        occupied = np.array([agent.occupied for agent in self.agents], dtype=bool)
        own[~occupied] = 0.0
        if self.condition != "hardcoded":
            return own
        rewards = own.copy()
        for idx in range(self.num_agents):
            if not occupied[idx]:
                continue
            partners = [own[j] for j in range(self.num_agents) if j != idx and occupied[j]]
            if partners:
                rewards[idx] += self.alpha * float(np.mean(partners))
        return rewards

    def _make_step_info(self, rewards, actions, *args, **kwargs) -> Dict[str, object]:
        actions = np.asarray(actions, dtype=int)
        # The base helper only knows names for ids 0-6; patch names afterwards.
        info = super()._make_step_info(rewards, np.where(actions > 6, 6, actions), *args, **kwargs)
        info["actions"] = [int(a) for a in actions]
        info["action_names"] = [self.action_names[int(a)] for a in actions]
        info["uids"] = [self.uid_of_slot(slot) for slot in range(self.num_agents)]
        info["occupied"] = [bool(agent.occupied) for agent in self.agents]
        info["global_step"] = int(self.global_step)
        # Aggregates use occupied slots only (live agents and not-yet-reused dead agents, as in Paper 1).
        occupied_energy = [float(agent.energy) for agent in self.agents if agent.occupied]
        info["mean_energy"] = float(np.mean(occupied_energy)) if occupied_energy else 0.0
        info.setdefault("uids_before", info["uids"])
        info.setdefault("births", [])
        info.setdefault("birth_failures", [])
        info.setdefault("messages", [])
        return info

    def pairwise_records(self, seed: int) -> List[Dict[str, object]]:
        """Coupling inputs: as the base class, restricted to occupied slots and keyed by uid too."""
        rows = super().pairwise_records(seed)
        occupied = {agent.agent_id for agent in self.agents if agent.occupied}
        kept = [row for row in rows if row["agent_i"] in occupied and row["agent_j"] in occupied]
        for row in kept:
            row["uid_i"] = self.uid_of_slot(row["agent_i"])
            row["uid_j"] = self.uid_of_slot(row["agent_j"])
        return kept
