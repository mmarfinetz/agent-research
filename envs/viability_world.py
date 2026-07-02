from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ACTION_NAMES = {
    0: "move_N",
    1: "move_E",
    2: "move_S",
    3: "move_W",
    4: "forage",
    5: "share",
    6: "wait",
}

MOVE_DELTAS = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}


@dataclass
class AgentState:
    agent_id: int
    position: Tuple[int, int]
    energy: float
    alive: bool = True


class ViabilityWorldMinimal:
    """Deterministic minimal energy-world environment for the v0.1 sprint."""

    action_space_n = 7

    def __init__(self, seed: int = 0, **config: float) -> None:
        self.config = {
            "condition": "independent",
            "grid_size": 12,
            "num_agents": 4,
            "max_steps": 500,
            "obs_radius": 2,
            "food_density": 0.18,
            "food_patch_count": 0,
            "food_patch_radius": 1,
            "food_patch_boost": 1.0,
            "food_patch_background_scale": 1.0,
            "initial_energy": 0.85,
            "max_energy": 1.5,
            "setpoint": 0.8,
            "death_threshold": 0.0,
            "metabolic_cost": 0.03,
            "food_gain": 0.33,
            "regen_base": 8,
            "shared_regen_gamma": 1.5,
            "shared_regen_scope": "global",
            "shared_regen_local_radius": 2,
            "shared_regen_spillover_count": 0,
            "shared_regen_spillover_radius": 0,
            "shared_regen_spillover_threshold": 0.0,
            "shared_regen_patch_debt_increment": 0.0,
            "shared_regen_patch_debt_decay": 0.0,
            "shared_regen_patch_debt_delay_scale": 0.0,
            "shared_regen_patch_capacity_scale": 0.0,
            "shared_regen_patch_min_capacity_fraction": 0.0,
            "consumption_window": 25,
            "share_amount": 0.12,
            "share_overhead": 0.01,
            "share_idle_cost": 0.0025,
            "death_cost": 1.0,
            "alpha": 0.5,
        }
        self.config.update(config)
        self.condition = str(self.config["condition"])
        if self.condition not in {"independent", "shared_regen", "hardcoded"}:
            raise ValueError(f"Unsupported condition: {self.condition}")

        self.grid_size = int(self.config["grid_size"])
        self.num_agents = int(self.config["num_agents"])
        self.max_steps = int(self.config["max_steps"])
        self.obs_radius = int(self.config["obs_radius"])
        self.food_density = float(self.config["food_density"])
        self.food_patch_count = int(self.config["food_patch_count"])
        self.food_patch_radius = int(self.config["food_patch_radius"])
        self.food_patch_boost = float(self.config["food_patch_boost"])
        self.food_patch_background_scale = float(self.config["food_patch_background_scale"])
        self.initial_energy = float(self.config["initial_energy"])
        self.max_energy = float(self.config["max_energy"])
        self.setpoint = float(self.config["setpoint"])
        self.death_threshold = float(self.config["death_threshold"])
        self.metabolic_cost = float(self.config["metabolic_cost"])
        self.food_gain = float(self.config["food_gain"])
        self.regen_base = float(self.config["regen_base"])
        self.shared_regen_gamma = float(self.config["shared_regen_gamma"])
        self.shared_regen_scope = str(self.config["shared_regen_scope"])
        if self.shared_regen_scope not in {"global", "local", "patch"}:
            raise ValueError(f"Unsupported shared_regen_scope: {self.shared_regen_scope}")
        self.shared_regen_local_radius = int(self.config["shared_regen_local_radius"])
        self.shared_regen_spillover_count = int(self.config["shared_regen_spillover_count"])
        self.shared_regen_spillover_radius = int(self.config["shared_regen_spillover_radius"])
        self.shared_regen_spillover_threshold = float(self.config["shared_regen_spillover_threshold"])
        self.shared_regen_patch_debt_increment = float(self.config["shared_regen_patch_debt_increment"])
        self.shared_regen_patch_debt_decay = float(self.config["shared_regen_patch_debt_decay"])
        self.shared_regen_patch_debt_delay_scale = float(self.config["shared_regen_patch_debt_delay_scale"])
        self.shared_regen_patch_capacity_scale = float(self.config["shared_regen_patch_capacity_scale"])
        self.shared_regen_patch_min_capacity_fraction = float(self.config["shared_regen_patch_min_capacity_fraction"])
        self.consumption_window = int(self.config["consumption_window"])
        self.share_amount = float(self.config["share_amount"])
        self.share_overhead = float(self.config["share_overhead"])
        self.share_idle_cost = float(self.config["share_idle_cost"])
        self.death_cost = float(self.config["death_cost"])
        self.alpha = float(self.config["alpha"])

        self.rng = np.random.RandomState(seed)
        self.seed_value = seed
        self.agents: List[AgentState] = []
        self.food_active = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        self.food_patch_ids = np.full((self.grid_size, self.grid_size), -1, dtype=int)
        self.food_timer = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.step_count = 0
        self.last_actions = np.full(self.num_agents, 6, dtype=int)
        self.last_info: Dict[str, object] = {}
        self.history: List[Dict[str, object]] = []
        self._consumption_history: Deque[float] = deque(maxlen=self.consumption_window)
        self.local_consumption_pressure = np.zeros((self.grid_size, self.grid_size), dtype=float)
        self.patch_consumption_pressure = np.zeros(self.food_patch_count, dtype=float)
        self.patch_regen_debt = np.zeros(self.food_patch_count, dtype=float)
        self._episode_id = 0

    @property
    def observation_dim(self) -> int:
        patch_width = 2 * self.obs_radius + 1
        return 3 * patch_width * patch_width + 2

    def seed(self, seed: int) -> None:
        self.seed_value = seed
        self.rng = np.random.RandomState(seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed(seed)
        self.step_count = 0
        self._episode_id += 1
        self.last_actions = np.full(self.num_agents, 6, dtype=int)
        self.history = []
        self._consumption_history = deque([0.0] * self.consumption_window, maxlen=self.consumption_window)
        self.local_consumption_pressure = np.zeros((self.grid_size, self.grid_size), dtype=float)
        self.patch_consumption_pressure = np.zeros(self.food_patch_count, dtype=float)
        self.patch_regen_debt = np.zeros(self.food_patch_count, dtype=float)
        self.food_active, self.food_patch_ids = self._sample_food_layout()
        # `-1` marks barren cells; only consumed food sites regrow.
        self.food_timer = np.where(self.food_active, 0, -1).astype(int)
        positions = self._sample_positions()
        self.agents = [
            AgentState(agent_id=i, position=positions[i], energy=self.initial_energy, alive=True)
            for i in range(self.num_agents)
        ]
        self.last_info = self._make_step_info(
            rewards=np.zeros(self.num_agents, dtype=float),
            actions=self.last_actions.copy(),
            died_this_step=np.zeros(self.num_agents, dtype=bool),
            successful_forages=0,
            share_events=0,
            share_pairs=[],
            spillover_cells=[],
        )
        return self.get_observations()

    def _sample_positions(self) -> List[Tuple[int, int]]:
        population = self.grid_size * self.grid_size
        choice = self.rng.choice(population, size=self.num_agents, replace=False)
        return [divmod(int(idx), self.grid_size) for idx in choice]

    def _sample_food_layout(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.food_patch_count <= 0:
            food_active = self.rng.rand(self.grid_size, self.grid_size) < self.food_density
            return food_active, np.full((self.grid_size, self.grid_size), -1, dtype=int)
        probabilities = np.full(
            (self.grid_size, self.grid_size),
            np.clip(self.food_density * self.food_patch_background_scale, 0.0, 1.0),
            dtype=np.float64,
        )
        patch_ids = np.full((self.grid_size, self.grid_size), -1, dtype=int)
        population = self.grid_size * self.grid_size
        center_indices = self.rng.choice(population, size=min(self.food_patch_count, population), replace=False)
        for patch_id, center_index in enumerate(center_indices):
            cx, cy = divmod(int(center_index), self.grid_size)
            for x in range(max(0, cx - self.food_patch_radius), min(self.grid_size, cx + self.food_patch_radius + 1)):
                for y in range(max(0, cy - self.food_patch_radius), min(self.grid_size, cy + self.food_patch_radius + 1)):
                    distance = abs(x - cx) + abs(y - cy)
                    if distance <= self.food_patch_radius:
                        probabilities[x, y] = np.clip(self.food_density * self.food_patch_boost, 0.0, 1.0)
                        patch_ids[x, y] = patch_id
        return self.rng.rand(self.grid_size, self.grid_size) < probabilities, patch_ids

    def get_observations(self) -> np.ndarray:
        return np.vstack([self._build_observation(agent.agent_id) for agent in self.agents])

    def _build_observation(self, agent_id: int) -> np.ndarray:
        agent = self.agents[agent_id]
        if not agent.alive:
            obs = np.zeros(self.observation_dim, dtype=np.float32)
            obs[-2] = 0.0
            obs[-1] = self.step_count / max(1, self.max_steps)
            return obs

        patch_width = 2 * self.obs_radius + 1
        food_patch = np.zeros((patch_width, patch_width), dtype=np.float32)
        live_patch = np.zeros((patch_width, patch_width), dtype=np.float32)
        corpse_patch = np.zeros((patch_width, patch_width), dtype=np.float32)

        ax, ay = agent.position
        live_counts = np.zeros_like(self.food_active, dtype=np.float32)
        corpse_counts = np.zeros_like(self.food_active, dtype=np.float32)
        for other in self.agents:
            if other.agent_id == agent_id:
                continue
            x, y = other.position
            if other.alive:
                live_counts[x, y] += 1.0
            else:
                corpse_counts[x, y] += 1.0

        for dx in range(-self.obs_radius, self.obs_radius + 1):
            for dy in range(-self.obs_radius, self.obs_radius + 1):
                gx = ax + dx
                gy = ay + dy
                px = dx + self.obs_radius
                py = dy + self.obs_radius
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    food_patch[px, py] = float(self.food_active[gx, gy])
                    live_patch[px, py] = min(1.0, live_counts[gx, gy])
                    corpse_patch[px, py] = min(1.0, corpse_counts[gx, gy])

        features = np.concatenate(
            [
                food_patch.reshape(-1),
                live_patch.reshape(-1),
                corpse_patch.reshape(-1),
                np.array(
                    [
                        self._normalize_energy(agent.energy),
                        self.step_count / max(1, self.max_steps),
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        return features.astype(np.float32)

    def _normalize_energy(self, energy: float) -> float:
        denom = max(1e-8, self.max_energy - self.death_threshold)
        return float((energy - self.death_threshold) / denom)

    def get_visible_mask(self, agent_id: int) -> np.ndarray:
        origin = self.agents[agent_id].position
        visible = np.zeros(self.num_agents, dtype=bool)
        for other in self.agents:
            distance = abs(origin[0] - other.position[0]) + abs(origin[1] - other.position[1])
            visible[other.agent_id] = distance <= self.obs_radius
        return visible

    def get_share_feasible_mask(self) -> np.ndarray:
        feasible = np.zeros(self.num_agents, dtype=bool)
        for agent in self.agents:
            if not agent.alive:
                continue
            recipient = self._select_share_target(agent.agent_id)
            if recipient is None:
                continue
            feasible[agent.agent_id] = max(0.0, agent.energy - self.share_overhead) > 0.0
        return feasible

    def get_action_masks(self) -> np.ndarray:
        masks = np.ones((self.num_agents, self.action_space_n), dtype=np.float64)
        share_feasible = self.get_share_feasible_mask()
        for agent in self.agents:
            if not agent.alive:
                masks[agent.agent_id, :] = 0.0
                masks[agent.agent_id, 6] = 1.0
                continue
            if not share_feasible[agent.agent_id]:
                masks[agent.agent_id, 5] = 0.0
        return masks

    def clone_state(self) -> Dict[str, object]:
        return {
            "seed_value": self.seed_value,
            "rng_state": deepcopy(self.rng.get_state()),
            "agents": [asdict(agent) for agent in self.agents],
            "food_active": self.food_active.copy(),
            "food_patch_ids": self.food_patch_ids.copy(),
            "food_timer": self.food_timer.copy(),
            "step_count": self.step_count,
            "last_actions": self.last_actions.copy(),
            "last_info": deepcopy(self.last_info),
            "history": deepcopy(self.history),
            "episode_id": self._episode_id,
            "consumption_history": list(self._consumption_history),
            "local_consumption_pressure": self.local_consumption_pressure.copy(),
            "patch_consumption_pressure": self.patch_consumption_pressure.copy(),
            "patch_regen_debt": self.patch_regen_debt.copy(),
        }

    def restore_state(self, state: Dict[str, object]) -> None:
        self.seed_value = int(state["seed_value"])
        self.rng = np.random.RandomState()
        self.rng.set_state(state["rng_state"])
        self.agents = [
            AgentState(
                agent_id=int(agent["agent_id"]),
                position=tuple(agent["position"]),
                energy=float(agent["energy"]),
                alive=bool(agent["alive"]),
            )
            for agent in state["agents"]
        ]
        self.food_active = np.array(state["food_active"], copy=True)
        self.food_patch_ids = np.array(
            state.get("food_patch_ids", np.full((self.grid_size, self.grid_size), -1, dtype=int)),
            copy=True,
            dtype=int,
        )
        self.food_timer = np.array(state["food_timer"], copy=True)
        self.step_count = int(state["step_count"])
        self.last_actions = np.array(state["last_actions"], copy=True)
        self.last_info = deepcopy(state["last_info"])
        self.history = deepcopy(state["history"])
        self._episode_id = int(state["episode_id"])
        self._consumption_history = deque(
            [float(value) for value in state["consumption_history"]],
            maxlen=self.consumption_window,
        )
        self.local_consumption_pressure = np.array(
            state.get("local_consumption_pressure", np.zeros((self.grid_size, self.grid_size), dtype=float)),
            copy=True,
            dtype=float,
        )
        self.patch_consumption_pressure = np.array(
            state.get("patch_consumption_pressure", np.zeros(self.food_patch_count, dtype=float)),
            copy=True,
            dtype=float,
        )
        self.patch_regen_debt = np.array(
            state.get("patch_regen_debt", np.zeros(self.food_patch_count, dtype=float)),
            copy=True,
            dtype=float,
        )

    def set_agent_energy(self, agent_id: int, energy: float) -> None:
        self.agents[agent_id].energy = float(np.clip(energy, self.death_threshold, self.max_energy))
        self.agents[agent_id].alive = self.agents[agent_id].energy > self.death_threshold

    def step(self, actions: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, bool, Dict[str, object]]:
        if len(actions) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(actions)}")

        actions = np.asarray(actions, dtype=int).copy()
        alive_before = np.array([agent.alive for agent in self.agents], dtype=bool)
        positions_before = [agent.position for agent in self.agents]
        energies_before = [float(agent.energy) for agent in self.agents]
        food_active_before = self.food_active.copy()

        for agent in self.agents:
            if agent.alive:
                agent.energy = self._clip_energy(agent.energy - self.metabolic_cost)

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

        successful_forages = 0
        consumed_cells: List[Tuple[int, int]] = []
        for idx, agent in enumerate(self.agents):
            if not agent.alive:
                continue
            if int(actions[idx]) != 4:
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

        share_events = 0
        share_pairs: List[Tuple[int, int]] = []
        for idx, agent in enumerate(self.agents):
            if not agent.alive:
                continue
            if int(actions[idx]) != 5:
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

        for x, y in consumed_cells:
            self.food_timer[x, y] = self._current_regen_delay(x=x, y=y)

        recovering = self.food_timer > 0
        self.food_timer[recovering] -= 1
        regenerated = (~self.food_active) & (self.food_timer == 0)
        self._apply_regeneration(regenerated)
        self._decay_patch_regen_debt()

        died_this_step = np.zeros(self.num_agents, dtype=bool)
        for idx, agent in enumerate(self.agents):
            if agent.alive and agent.energy <= self.death_threshold:
                agent.alive = False
                agent.energy = self.death_threshold
                died_this_step[idx] = True

        rewards = self._compute_rewards(died_this_step)
        self.step_count += 1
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
            food_active_before=food_active_before,
        )
        self.history.append(deepcopy(self.last_info))
        return self.get_observations(), rewards, done, deepcopy(self.last_info)

    def _record_consumption(self, successful_forages: int, consumed_cells: Sequence[Tuple[int, int]]) -> None:
        self._consumption_history.append(successful_forages / max(1, self.num_agents))
        decay = max(0.0, 1.0 - (1.0 / max(1, self.consumption_window)))
        self.local_consumption_pressure *= decay
        self.patch_consumption_pressure *= decay
        increment = 1.0 / max(1, self.consumption_window)
        for x, y in consumed_cells:
            patch_id = int(self.food_patch_ids[x, y])
            if 0 <= patch_id < len(self.patch_consumption_pressure):
                self.patch_consumption_pressure[patch_id] += increment
            for xx in range(max(0, x - self.shared_regen_local_radius), min(self.grid_size, x + self.shared_regen_local_radius + 1)):
                for yy in range(max(0, y - self.shared_regen_local_radius), min(self.grid_size, y + self.shared_regen_local_radius + 1)):
                    distance = abs(xx - x) + abs(yy - y)
                    if distance <= self.shared_regen_local_radius:
                        self.local_consumption_pressure[xx, yy] += increment

    def _update_patch_regen_debt(self, consumed_cells: Sequence[Tuple[int, int]]) -> None:
        if (
            self.condition != "shared_regen"
            or self.shared_regen_patch_debt_increment <= 0.0
            or len(self.patch_regen_debt) == 0
        ):
            return
        for x, y in consumed_cells:
            patch_id = int(self.food_patch_ids[x, y])
            if 0 <= patch_id < len(self.patch_regen_debt):
                self.patch_regen_debt[patch_id] += self.shared_regen_patch_debt_increment

    def _decay_patch_regen_debt(self) -> None:
        if self.condition != "shared_regen" or self.shared_regen_patch_debt_decay <= 0.0:
            return
        self.patch_regen_debt = np.maximum(0.0, self.patch_regen_debt - self.shared_regen_patch_debt_decay)

    def _apply_shared_regen_spillover(self, consumed_cells: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if (
            self.condition != "shared_regen"
            or self.shared_regen_spillover_count <= 0
            or not consumed_cells
        ):
            return []
        spillover_cells: List[Tuple[int, int]] = []
        blocked = set(tuple(cell) for cell in consumed_cells)
        for x, y in consumed_cells:
            if self._spillover_pressure(x=x, y=y) < self.shared_regen_spillover_threshold:
                continue
            candidates = self._spillover_candidates(x=x, y=y, blocked=blocked)
            for sx, sy in candidates[: self.shared_regen_spillover_count]:
                if not self.food_active[sx, sy]:
                    continue
                self.food_active[sx, sy] = False
                self.food_timer[sx, sy] = self._current_regen_delay(x=sx, y=sy)
                spillover_cells.append((sx, sy))
                blocked.add((sx, sy))
        return spillover_cells

    def _spillover_candidates(
        self,
        x: int,
        y: int,
        blocked: set[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        patch_id = int(self.food_patch_ids[x, y])
        candidates: List[Tuple[int, int, int]] = []
        if patch_id >= 0:
            patch_cells = np.argwhere((self.food_patch_ids == patch_id) & self.food_active)
            for xx, yy in patch_cells:
                cell = (int(xx), int(yy))
                if cell in blocked:
                    continue
                distance = abs(cell[0] - x) + abs(cell[1] - y)
                candidates.append((distance, cell[0], cell[1]))
        elif self.shared_regen_spillover_radius > 0:
            for xx in range(max(0, x - self.shared_regen_spillover_radius), min(self.grid_size, x + self.shared_regen_spillover_radius + 1)):
                for yy in range(max(0, y - self.shared_regen_spillover_radius), min(self.grid_size, y + self.shared_regen_spillover_radius + 1)):
                    cell = (xx, yy)
                    if cell in blocked or not self.food_active[xx, yy]:
                        continue
                    distance = abs(xx - x) + abs(yy - y)
                    if distance == 0 or distance > self.shared_regen_spillover_radius:
                        continue
                    candidates.append((distance, xx, yy))
        candidates.sort()
        return [(xx, yy) for _, xx, yy in candidates]

    def _spillover_pressure(self, x: int, y: int) -> float:
        local_pressure = float(self.local_consumption_pressure[x, y])
        patch_id = int(self.food_patch_ids[x, y])
        if 0 <= patch_id < len(self.patch_consumption_pressure):
            return max(local_pressure, float(self.patch_consumption_pressure[patch_id]))
        return local_pressure

    def _current_regen_delay(self, x: Optional[int] = None, y: Optional[int] = None) -> int:
        if self.condition != "shared_regen":
            return int(np.ceil(self.regen_base))
        if self.shared_regen_scope == "local":
            if x is None or y is None:
                consumption_pressure = float(np.mean(self.local_consumption_pressure))
            else:
                consumption_pressure = float(self.local_consumption_pressure[x, y])
        elif self.shared_regen_scope == "patch":
            if x is None or y is None:
                consumption_pressure = float(np.mean(self.patch_consumption_pressure)) if len(self.patch_consumption_pressure) > 0 else 0.0
            else:
                patch_id = int(self.food_patch_ids[x, y])
                if 0 <= patch_id < len(self.patch_consumption_pressure):
                    consumption_pressure = float(self.patch_consumption_pressure[patch_id])
                else:
                    consumption_pressure = self.get_consumption_rate_window()
        else:
            consumption_pressure = self.get_consumption_rate_window()
        patch_debt = 0.0
        if x is not None and y is not None:
            patch_id = int(self.food_patch_ids[x, y])
            if 0 <= patch_id < len(self.patch_regen_debt):
                patch_debt = float(self.patch_regen_debt[patch_id])
        elif len(self.patch_regen_debt) > 0:
            patch_debt = float(np.mean(self.patch_regen_debt))
        delay_multiplier = 1.0 + self.shared_regen_gamma * consumption_pressure
        delay_multiplier += self.shared_regen_patch_debt_delay_scale * patch_debt
        delay = self.regen_base * delay_multiplier
        return int(max(1, np.ceil(delay)))

    def _apply_regeneration(self, regenerated: np.ndarray) -> None:
        if not np.any(regenerated):
            return
        if (
            self.condition != "shared_regen"
            or self.shared_regen_patch_capacity_scale <= 0.0
            or len(self.patch_regen_debt) == 0
        ):
            self.food_active[regenerated] = True
            return

        # Allow unpatched cells to recover normally; cap only applies to explicit food patches.
        unpatched = regenerated & (self.food_patch_ids < 0)
        self.food_active[unpatched] = True

        for patch_id in range(len(self.patch_regen_debt)):
            patch_mask = self.food_patch_ids == patch_id
            patch_size = int(np.sum(patch_mask))
            if patch_size <= 0:
                continue
            active_count = int(np.sum(self.food_active & patch_mask))
            capacity = self._patch_active_capacity(patch_id=patch_id, patch_size=patch_size)
            available_slots = max(0, capacity - active_count)
            if available_slots <= 0:
                continue
            candidates = np.argwhere(regenerated & patch_mask)
            if len(candidates) == 0:
                continue
            ordered = sorted((int(x), int(y)) for x, y in candidates)
            for x, y in ordered[:available_slots]:
                self.food_active[x, y] = True

    def _patch_active_capacity(self, patch_id: int, patch_size: int) -> int:
        debt = float(self.patch_regen_debt[patch_id]) if 0 <= patch_id < len(self.patch_regen_debt) else 0.0
        active_fraction = 1.0 - (self.shared_regen_patch_capacity_scale * debt)
        active_fraction = max(self.shared_regen_patch_min_capacity_fraction, active_fraction)
        active_fraction = float(np.clip(active_fraction, 0.0, 1.0))
        if active_fraction <= 0.0:
            return 0
        return int(np.ceil(active_fraction * patch_size))

    def get_consumption_rate_window(self) -> float:
        if not self._consumption_history:
            return 0.0
        return float(np.mean(self._consumption_history))

    def _select_share_target(self, donor_id: int) -> Optional[AgentState]:
        donor = self.agents[donor_id]
        adjacent: List[AgentState] = []
        for other in self.agents:
            if other.agent_id == donor_id or not other.alive:
                continue
            distance = abs(donor.position[0] - other.position[0]) + abs(donor.position[1] - other.position[1])
            if distance == 1:
                adjacent.append(other)
        if not adjacent:
            return None
        adjacent.sort(key=lambda agent: (agent.energy, agent.agent_id))
        return adjacent[0]

    def _clip_energy(self, energy: float) -> float:
        return float(np.clip(energy, self.death_threshold, self.max_energy))

    def _compute_own_rewards(self, died_this_step: np.ndarray) -> np.ndarray:
        rewards = np.zeros(self.num_agents, dtype=float)
        for idx, agent in enumerate(self.agents):
            rewards[idx] = -((agent.energy - self.setpoint) ** 2)
            if died_this_step[idx]:
                rewards[idx] -= self.death_cost
        return rewards

    def _compute_rewards(self, died_this_step: np.ndarray) -> np.ndarray:
        own_rewards = self._compute_own_rewards(died_this_step)
        if self.condition != "hardcoded":
            return own_rewards

        rewards = own_rewards.copy()
        for idx in range(self.num_agents):
            partner_rewards = np.delete(own_rewards, idx)
            rewards[idx] += self.alpha * float(np.mean(partner_rewards))
        return rewards

    def _make_step_info(
        self,
        rewards: np.ndarray,
        actions: np.ndarray,
        died_this_step: np.ndarray,
        successful_forages: int,
        share_events: int,
        share_pairs: Iterable[Tuple[int, int]],
        spillover_cells: Optional[Sequence[Tuple[int, int]]] = None,
        positions_before: Optional[Sequence[Tuple[int, int]]] = None,
        energies_before: Optional[Sequence[float]] = None,
        alive_before: Optional[np.ndarray] = None,
        food_active_before: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        return {
            "episode_id": self._episode_id,
            "timestep": self.step_count,
            "condition": self.condition,
            "actions": [int(action) for action in actions],
            "action_names": [ACTION_NAMES[int(action)] for action in actions],
            "rewards": [float(value) for value in rewards],
            "energies": [float(agent.energy) for agent in self.agents],
            "positions": [tuple(agent.position) for agent in self.agents],
            "alive": [bool(agent.alive) for agent in self.agents],
            "died_this_step": [bool(flag) for flag in died_this_step],
            "deaths_this_step": int(np.sum(died_this_step)),
            "successful_forages": int(successful_forages),
            "spillover_depletions": int(len(spillover_cells or [])),
            "spillover_cells": [tuple(map(int, cell)) for cell in (spillover_cells or [])],
            "share_events": int(share_events),
            "share_pairs": [tuple(map(int, pair)) for pair in share_pairs],
            "active_food_fraction": float(np.mean(self.food_active)),
            "consumption_rate_window": self.get_consumption_rate_window(),
            "mean_local_consumption_pressure": float(np.mean(self.local_consumption_pressure)),
            "mean_patch_consumption_pressure": float(np.mean(self.patch_consumption_pressure)) if len(self.patch_consumption_pressure) > 0 else 0.0,
            "mean_patch_regen_debt": float(np.mean(self.patch_regen_debt)) if len(self.patch_regen_debt) > 0 else 0.0,
            "max_patch_regen_debt": float(np.max(self.patch_regen_debt)) if len(self.patch_regen_debt) > 0 else 0.0,
            "mean_energy": float(np.mean([agent.energy for agent in self.agents])),
            "positions_before": list(positions_before or [agent.position for agent in self.agents]),
            "energies_before": [float(value) for value in (energies_before or [agent.energy for agent in self.agents])],
            "alive_before": [bool(flag) for flag in (alive_before if alive_before is not None else np.ones(self.num_agents))],
            "food_active_before": (food_active_before if food_active_before is not None else self.food_active).copy(),
        }

    def pairwise_records(self, seed: int) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        if not self.history:
            return rows
        last_log = self.history[-1]
        for agent_i in self.agents:
            for agent_j in self.agents:
                if agent_i.agent_id == agent_j.agent_id:
                    continue
                distance = abs(agent_i.position[0] - agent_j.position[0]) + abs(agent_i.position[1] - agent_j.position[1])
                rows.append(
                    {
                        "episode_id": int(last_log["episode_id"]),
                        "timestep": int(last_log["timestep"]),
                        "condition": self.condition,
                        "seed": int(seed),
                        "agent_i": int(agent_i.agent_id),
                        "agent_j": int(agent_j.agent_id),
                        "energy_i": float(agent_i.energy),
                        "energy_j": float(agent_j.energy),
                        "action_i": int(last_log["actions"][agent_i.agent_id]),
                        "position_i": tuple(agent_i.position),
                        "position_j": tuple(agent_j.position),
                        "alive_i": bool(agent_i.alive),
                        "alive_j": bool(agent_j.alive),
                        "food_pressure": float(1.0 - np.mean(self.food_active)),
                        "visible_ij": int(distance <= self.obs_radius),
                        "distance_ij": int(distance),
                    }
                )
        return rows
