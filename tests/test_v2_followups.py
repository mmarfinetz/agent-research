"""Tests for: sender_died_this_step, child_initial_cooldown, slot fill order, consumption_normalizer."""

import unittest

from v2_helpers import make_env, place, waits

R = 7


class TestSenderDiedFlag(unittest.TestCase):
    def test_message_from_dying_sender_is_delivered_and_flagged(self):
        env = make_env(message_mode="symbol", message_cost=0.005)
        place(env, [(3, 3), (3, 4), (3, 5)], energies=[0.003, 0.8, 0.8])
        _, _, _, info = env.step(waits(env, **{"0": env.signal_offset, "1": env.signal_offset + 1}))
        self.assertFalse(env.agents[0].alive)
        by_sender = {m["sender_uid"]: m for m in info["messages"]}
        self.assertTrue(by_sender[0]["sender_died_this_step"])
        self.assertEqual(by_sender[0]["recipient_uids"], [1, 2])
        self.assertFalse(by_sender[1]["sender_died_this_step"])
        self.assertEqual(env.message_log[0]["sender_died_this_step"], True)


class TestChildInitialCooldown(unittest.TestCase):
    def birth(self, **overrides):
        env = make_env(births_enabled=True, max_population=4, birth_cooldown=6, **overrides)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.3, 0.8, 0.8])
        env.step(waits(env))  # birth at global step 1
        _, _, _, info = env.step(waits(env, **{"0": R}))
        slot = info["births"][0]["slot"]
        return env, slot

    def test_default_equals_birth_cooldown(self):
        env, slot = self.birth()
        self.assertEqual(env.child_initial_cooldown, 6)
        self.assertEqual(env.agents[slot].next_birth_step, 1 + 6)

    def test_custom_value_applied_and_masked(self):
        env, slot = self.birth(child_initial_cooldown=3)
        self.assertEqual(env.agents[slot].next_birth_step, 1 + 3)
        env.agents[slot].energy = 1.4
        self.assertEqual(env.get_action_masks()[slot, R], 0.0)
        self.assertEqual(env.get_agent_view(slot)["cooldown_remaining"], 2)
        env.step(waits(env))
        env.agents[slot].energy = 1.4
        self.assertEqual(env.get_action_masks()[slot, R], 0.0)
        env.step(waits(env))
        env.agents[slot].energy = 1.4
        self.assertEqual(env.global_step, 4)
        self.assertEqual(env.get_action_masks()[slot, R], 1.0)

    def test_zero(self):
        env, slot = self.birth(child_initial_cooldown=0)
        env.agents[slot].energy = 1.4
        self.assertEqual(env.get_action_masks()[slot, R], 1.0)


class TestSlotFillOrder(unittest.TestCase):
    def test_empty_slots_before_dead_slots_then_earliest_death(self):
        env = make_env(births_enabled=True, num_agents=3, max_population=5, birth_cooldown=0,
                       child_initial_cooldown=0, grid_size=9)
        place(env, [(4, 4), (0, 0), (8, 8)], energies=[1.5, 0.8, 0.8])
        env.set_agent_energy(2, 0.0)  # slot 2 dies at global step 0
        env.step(waits(env))
        env.set_agent_energy(1, 0.0)  # slot 1 dies at global step 1
        self.assertEqual(env.lineage[env.agents[2].uid]["death_step"], 0)
        self.assertEqual(env.lineage[env.agents[1].uid]["death_step"], 1)
        slots = []
        for _ in range(5):
            env.agents[0].energy = 1.5
            _, _, _, info = env.step(waits(env, **{"0": R}))
            slots += [b["slot"] for b in info["births"]] or [None]
        # empty 3, 4 (index order); then dead 2 (died first), then dead 1; then full
        self.assertEqual(slots, [3, 4, 2, 1, None])
        self.assertEqual(env.birth_failure_log[-1]["reason"], "no_slot")


class TestConsumptionNormalizer(unittest.TestCase):
    def rate_after_one_forage(self, normalizer):
        env = make_env(births_enabled=True, num_agents=3, max_population=6, consumption_window=1,
                       consumption_normalizer=normalizer)
        place(env, [(3, 3), (0, 0), (6, 6)])
        env.set_agent_energy(2, 0.0)
        env.food_active[3, 3] = True
        env.step(waits(env, **{"0": 4}))
        return env.get_consumption_rate_window()

    def test_founders_default(self):
        self.assertEqual(make_env().consumption_normalizer, "founders")
        self.assertAlmostEqual(self.rate_after_one_forage("founders"), 1.0 / 3.0)

    def test_live(self):
        self.assertAlmostEqual(self.rate_after_one_forage("live"), 1.0 / 2.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            make_env(consumption_normalizer="slots")


if __name__ == "__main__":
    unittest.main()
