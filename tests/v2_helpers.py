"""Shared helpers for the Viability World II tests (not a test module)."""

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from envs.viability_world_v2 import ViabilityWorldV2


def make_env(seed=0, **overrides):
    config = {
        "condition": "independent",
        "grid_size": 7,
        "num_agents": 3,
        "max_steps": 50,
        "obs_radius": 2,
        "food_density": 0.0,
        "initial_energy": 0.8,
        "max_energy": 1.5,
        "metabolic_cost": 0.0,
        "share_idle_cost": 0.0025,
    }
    config.update(overrides)
    env = ViabilityWorldV2(seed=seed, **config)
    env.reset(seed=seed)
    return env


def place(env, positions, energies=None):
    """Put occupied slots at the given positions (and energies) in slot order."""
    for slot, pos in enumerate(positions):
        env.agents[slot].position = tuple(pos)
        if energies is not None:
            env.agents[slot].energy = float(energies[slot])


def waits(env, **overrides):
    actions = np.full(env.num_agents, 6, dtype=int)
    for slot, action in overrides.items():
        actions[int(slot)] = action
    return actions


def symbol_channel(env, obs_row, symbol):
    width = 2 * env.obs_radius + 1
    area = width * width
    start = 3 * area + symbol * area
    return obs_row[start : start + area].reshape(width, width)
