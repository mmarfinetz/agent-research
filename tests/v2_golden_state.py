"""Fixed state used by the renderer golden-string test."""

from v2_helpers import make_env, place, waits


def golden_env():
    env = make_env(seed=1, message_mode="symbol", num_symbols=2, births_enabled=True, max_population=5,
                   num_agents=4, grid_size=6, max_steps=40, metabolic_cost=0.03)
    env.food_active[:, :] = False
    env.food_timer[:, :] = -1
    for cell in [(1, 1), (0, 3), (2, 2)]:
        env.food_active[cell] = True
    place(env, [(1, 2), (1, 3), (2, 1), (3, 3)], energies=[0.9, 0.7, 0.5, 0.6])
    env.set_agent_energy(3, 0.0)  # corpse at (3, 3)
    env.step(waits(env, **{"1": env.signal_offset + 1}))
    return env


GOLDEN_MEMORY = [
    {"episode": 1, "step": 0, "view": "#####/#.F../..@A./.A.../...X.", "food_here": False, "action": "Z",
     "energy_before": 0.9, "energy_after": 0.87, "heard": []},
]
