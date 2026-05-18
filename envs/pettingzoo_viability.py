from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from envs.viability_world import ACTION_NAMES, ViabilityWorldMinimal


@dataclass(frozen=True)
class DiscreteSpace:
    n: int

    def sample(self, rng: Optional[np.random.RandomState] = None) -> int:
        generator = rng if rng is not None else np.random
        return int(generator.randint(self.n))

    def contains(self, value: object) -> bool:
        try:
            item = int(value)  # type: ignore[arg-type]
        except Exception:
            return False
        return 0 <= item < self.n


@dataclass(frozen=True)
class BoxSpace:
    low: float
    high: float
    shape: Tuple[int, ...]
    dtype: object = np.float32

    def sample(self, rng: Optional[np.random.RandomState] = None) -> np.ndarray:
        generator = rng if rng is not None else np.random
        return generator.uniform(self.low, self.high, size=self.shape).astype(self.dtype)

    def contains(self, value: object) -> bool:
        array = np.asarray(value)
        return array.shape == self.shape and bool(np.all(array >= self.low) and np.all(array <= self.high))


class ParallelViabilityWorldEnv:
    """PettingZoo-style parallel wrapper around :class:`ViabilityWorldMinimal`.

    The project intentionally avoids a hard dependency on PettingZoo/Gymnasium.
    This class follows the ParallelEnv surface closely enough for downstream
    adapters: `reset` returns observation and info dictionaries, and `step`
    consumes an action dictionary keyed by agent name.
    """

    metadata = {"name": "viability_world_v0", "render_modes": []}

    def __init__(self, seed: int = 0, **env_config: object) -> None:
        self.env = ViabilityWorldMinimal(seed=seed, **env_config)
        self.possible_agents = [f"agent_{idx}" for idx in range(self.env.num_agents)]
        self.agents = list(self.possible_agents)
        self._name_to_id = {name: idx for idx, name in enumerate(self.possible_agents)}
        self._id_to_name = {idx: name for name, idx in self._name_to_id.items()}
        self.observation_spaces = {
            name: BoxSpace(low=0.0, high=1.0, shape=(self.env.observation_dim,), dtype=np.float32)
            for name in self.possible_agents
        }
        self.action_spaces = {name: DiscreteSpace(self.env.action_space_n) for name in self.possible_agents}
        self._last_observations: Optional[np.ndarray] = None
        self._terminations = {name: False for name in self.possible_agents}
        self._truncations = {name: False for name in self.possible_agents}

    @property
    def unwrapped(self) -> ViabilityWorldMinimal:
        return self.env

    def observation_space(self, agent: str) -> BoxSpace:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> DiscreteSpace:
        return self.action_spaces[agent]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, object]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, object]]]:
        del options
        self._last_observations = self.env.reset(seed=seed)
        self.agents = list(self.possible_agents)
        self._terminations = {name: False for name in self.possible_agents}
        self._truncations = {name: False for name in self.possible_agents}
        return self._observation_dict(self._last_observations), self._info_dict()

    def step(
        self,
        actions: Mapping[str, int],
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, object]],
    ]:
        if self._last_observations is None:
            raise RuntimeError("Call reset before step.")

        full_actions = np.full(self.env.num_agents, 6, dtype=int)
        for agent, action in actions.items():
            if agent not in self._name_to_id:
                raise KeyError(f"Unknown agent: {agent}")
            if not self.action_spaces[agent].contains(action):
                raise ValueError(f"Invalid action {action!r} for {agent}")
            full_actions[self._name_to_id[agent]] = int(action)

        observations, rewards, done, info = self.env.step(full_actions)
        self._last_observations = observations
        terminations = {
            self._id_to_name[idx]: not bool(self.env.agents[idx].alive)
            for idx in range(self.env.num_agents)
        }
        truncations = {name: bool(done) for name in self.possible_agents}
        self._terminations = terminations
        self._truncations = truncations
        if done or all(terminations.values()):
            self.agents = []
        else:
            self.agents = [
                name for name in self.possible_agents
                if not terminations[name] and not truncations[name]
            ]
        reward_dict = {self._id_to_name[idx]: float(rewards[idx]) for idx in range(self.env.num_agents)}
        info_dict = self._info_dict(step_info=info)
        return self._observation_dict(observations), reward_dict, terminations, truncations, info_dict

    def observe(self, agent: str) -> np.ndarray:
        if self._last_observations is None:
            raise RuntimeError("Call reset before observe.")
        return self._last_observations[self._name_to_id[agent]].copy()

    def state(self) -> np.ndarray:
        if self._last_observations is None:
            raise RuntimeError("Call reset before state.")
        return self._last_observations.reshape(-1).copy()

    def agent_iter(self, max_iter: Optional[int] = None) -> Iterable[str]:
        count = 0
        while self.agents and (max_iter is None or count < max_iter):
            for agent in list(self.agents):
                if max_iter is not None and count >= max_iter:
                    break
                yield agent
                count += 1

    def close(self) -> None:
        self.agents = []
        self._last_observations = None

    def _observation_dict(self, observations: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            self._id_to_name[idx]: observations[idx].astype(np.float32, copy=True)
            for idx in range(self.env.num_agents)
        }

    def _info_dict(self, step_info: Optional[Dict[str, object]] = None) -> Dict[str, Dict[str, object]]:
        base = step_info or self.env.last_info
        return {
            name: {
                "agent_id": self._name_to_id[name],
                "alive": bool(self.env.agents[self._name_to_id[name]].alive) if self.env.agents else True,
                "action_names": ACTION_NAMES,
                "last_step": base,
            }
            for name in self.possible_agents
        }


def parallel_env(seed: int = 0, **env_config: object) -> ParallelViabilityWorldEnv:
    return ParallelViabilityWorldEnv(seed=seed, **env_config)
