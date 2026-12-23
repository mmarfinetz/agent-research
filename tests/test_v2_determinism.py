import unittest
from copy import deepcopy

import numpy as np

from v2_helpers import make_env

CONFIG = dict(births_enabled=True, message_mode="symbol", num_symbols=3, observe_kinship=True,
              num_agents=3, max_population=6, grid_size=6, max_steps=30, food_density=0.3,
              initial_energy=1.4, metabolic_cost=0.03, food_gain=0.4, birth_cooldown=3)


def random_actions(env, rng):
    masks = env.get_action_masks()
    actions = np.full(env.num_agents, 6, dtype=int)
    for slot in range(env.num_agents):
        legal = np.flatnonzero(masks[slot])
        if env.reproduce_eligible(slot) and rng.rand() < 0.5:
            actions[slot] = env.reproduce_action
        else:
            actions[slot] = int(rng.choice(legal))
    return actions


def run(env, rng, steps):
    trace = []
    for _ in range(steps):
        actions = random_actions(env, rng)
        obs, rewards, done, info = env.step(actions)
        trace.append((actions.tolist(), obs.tolist(), rewards.tolist(), info))
        if done:
            env.start_next_episode()
    return trace


def logs(env):
    return deepcopy((env.message_log, env.birth_log, env.birth_failure_log, env.lineage, env.corpses))


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_actions_identical_logs(self):
        env_a, env_b = make_env(seed=11, **CONFIG), make_env(seed=11, **CONFIG)
        trace_a = run(env_a, np.random.RandomState(5), 80)
        trace_b = run(env_b, np.random.RandomState(5), 80)
        self.assertEqual(trace_a, trace_b)
        self.assertEqual(logs(env_a), logs(env_b))
        self.assertGreater(len(env_a.birth_log), 0)
        self.assertGreater(len(env_a.message_log), 0)

    def test_clone_restore_gives_identical_continuation(self):
        env = make_env(seed=3, **CONFIG)
        rng = np.random.RandomState(9)
        # advance until there are messages in flight, an active cooldown and at least one birth
        for _ in range(200):
            run(env, rng, 1)
            cooling = any(env.cooldown_remaining(s) > 0 for s in env.live_slots())
            if env.heard_messages and cooling and env.birth_log:
                break
        self.assertTrue(env.heard_messages and env.birth_log)
        state = env.clone_state()
        rng_state = rng.get_state()
        obs0 = env.get_observations()
        trace_1, logs_1 = run(env, rng, 40), logs(env)

        env.restore_state(state)
        rng.set_state(rng_state)
        np.testing.assert_array_equal(env.get_observations(), obs0)
        trace_2, logs_2 = run(env, rng, 40), logs(env)
        self.assertEqual(trace_1, trace_2)
        self.assertEqual(logs_1, logs_2)

        fresh = make_env(seed=999, **CONFIG)
        fresh.restore_state(state)
        rng.set_state(rng_state)
        self.assertEqual(run(fresh, rng, 40), trace_1)

    def test_birth_rng_is_part_of_state(self):
        env = make_env(seed=2, **CONFIG)
        state = env.clone_state()
        first = env.birth_rng.randint(1 << 30)
        env.restore_state(state)
        self.assertEqual(env.birth_rng.randint(1 << 30), first)


if __name__ == "__main__":
    unittest.main()
