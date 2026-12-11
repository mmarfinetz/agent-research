import unittest

import numpy as np

from v2_helpers import make_env, place, symbol_channel, waits


def sig(env, k):
    return env.signal_offset + k


class TestActionTable(unittest.TestCase):
    def test_action_ids_for_each_feature_combination(self):
        expected_base = ["move_N", "move_E", "move_S", "move_W", "forage", "share", "wait"]
        cases = {
            (False, "none"): expected_base,
            (True, "none"): expected_base + ["reproduce"],
            (False, "symbol"): expected_base + ["signal_0", "signal_1", "signal_2"],
            (True, "symbol"): expected_base + ["reproduce", "signal_0", "signal_1", "signal_2"],
        }
        for (births, mode), names in cases.items():
            env = make_env(births_enabled=births, message_mode=mode, num_symbols=3)
            self.assertEqual([row["name"] for row in env.action_table], names)
            self.assertEqual([row["id"] for row in env.action_table], list(range(len(names))))
            self.assertEqual(env.action_space_n, len(names))
            labels = [row["label"] for row in env.action_table]
            self.assertEqual(labels[:7], ["N", "E", "S", "W", "F", "G", "Z"])
            self.assertEqual(len(set(labels)), len(labels))

    def test_observation_dim_formula(self):
        for msg_obs in (True, False):
            for kin in (True, False):
                env = make_env(message_mode="symbol", num_symbols=4, message_obs=msg_obs,
                               births_enabled=True, observe_kinship=kin)
                expected = (3 + 4 * int(msg_obs) + int(kin)) * 25 + 2
                self.assertEqual(env.observation_dim, expected)
                self.assertEqual(env.get_observations().shape, (env.num_agents, expected))

    def test_message_radius_cannot_exceed_obs_radius(self):
        with self.assertRaises(ValueError):
            make_env(message_mode="symbol", message_radius=3)


class TestMessages(unittest.TestCase):
    def setUp(self):
        self.env = make_env(message_mode="symbol", num_symbols=4, message_cost=0.005)
        # slot0 sender at (3,3); slot1 at distance 2; slot2 at distance 3 (outside default radius 2)
        place(self.env, [(3, 3), (3, 5), (0, 3)])

    def test_delivery_is_delayed_one_step_and_then_expires(self):
        env = self.env
        obs_before = env.get_observations()
        self.assertEqual(symbol_channel(env, obs_before[1], 2).sum(), 0.0)
        obs, _, _, info = env.step(waits(env, **{"0": sig(env, 2)}))
        # visible in the observation returned by the sending step (used for decision t+1)
        channel = symbol_channel(env, obs[1], 2)
        self.assertEqual(channel.sum(), 1.0)
        # recipient at (3,5) sees sender at relative (0,-2) -> window cell (2,0)
        self.assertEqual(channel[2, 0], 1.0)
        for other in (0, 1, 3):
            self.assertEqual(symbol_channel(env, obs[1], other).sum(), 0.0)
        obs2, _, _, _ = env.step(waits(env))
        self.assertEqual(symbol_channel(env, obs2[1], 2).sum(), 0.0)

    def test_only_recipients_within_radius(self):
        env = self.env
        obs, _, _, info = env.step(waits(env, **{"0": sig(env, 1)}))
        self.assertEqual(len(info["messages"]), 1)
        self.assertEqual(info["messages"][0]["recipient_uids"], [env.agents[1].uid])
        self.assertEqual(symbol_channel(env, obs[2], 1).sum(), 0.0)
        # sender does not hear itself
        self.assertEqual(symbol_channel(env, obs[0], 1).sum(), 0.0)

    def test_radius_one(self):
        env = make_env(message_mode="symbol", message_radius=1)
        place(env, [(3, 3), (3, 4), (3, 5)])
        _, _, _, info = env.step(waits(env, **{"1": sig(env, 0)}))
        self.assertEqual(info["messages"][0]["recipient_uids"], [0, 2])
        _, _, _, info = env.step(waits(env, **{"0": sig(env, 0)}))
        self.assertEqual(info["messages"][0]["recipient_uids"], [1])

    def test_cost_is_charged(self):
        env = self.env
        before = env.agents[0].energy
        env.step(waits(env, **{"0": sig(env, 3)}))
        self.assertAlmostEqual(env.agents[0].energy, before - 0.005, places=12)
        self.assertAlmostEqual(env.agents[1].energy, 0.8, places=12)

    def test_dead_agents_neither_send_nor_receive(self):
        env = self.env
        env.set_agent_energy(1, 0.0)  # slot1 dead (corpse at (3,5))
        self.assertFalse(env.agents[1].alive)
        mask = env.get_action_masks()
        self.assertTrue(np.all(mask[1, env.signal_offset:] == 0))
        place(env, [(3, 3), (3, 5), (3, 4)])
        obs, _, _, info = env.step(waits(env, **{"0": sig(env, 0), "1": sig(env, 1)}))
        self.assertEqual(len(info["messages"]), 1)
        self.assertEqual(info["messages"][0]["sender_uid"], env.agents[0].uid)
        self.assertEqual(info["messages"][0]["recipient_uids"], [env.agents[2].uid])
        self.assertTrue(np.all(obs[1] [:-1] == 0))
        self.assertEqual(info["actions"][1], 6)

    def test_log_matches_observation_channels(self):
        env = make_env(message_mode="symbol", num_symbols=3, grid_size=5, num_agents=4, seed=4)
        rng = np.random.RandomState(0)
        total = 0
        for _ in range(40):
            actions = np.array([rng.choice([0, 1, 2, 3, 7, 8, 9]) for _ in range(env.num_agents)])
            obs, _, _, info = env.step(actions)
            expected = np.zeros((env.num_agents, 3, 5, 5))
            for msg in info["messages"]:
                total += 1
                self.assertEqual(env.message_log[-len(info["messages"]):], info["messages"])
                for uid in msg["recipient_uids"]:
                    slot = env.slot_of_uid(uid)
                    rx, ry = env.agents[slot].position
                    sx, sy = msg["sender_position"]
                    expected[slot, msg["symbol"], sx - rx + 2, sy - ry + 2] = 1.0
            for slot in range(env.num_agents):
                for k in range(3):
                    np.testing.assert_array_equal(symbol_channel(env, obs[slot], k), expected[slot, k])
        self.assertGreater(total, 10)
        row = env.message_log[0]
        self.assertEqual(
            sorted(row), sorted(["episode", "step", "global_step", "sender_uid", "symbol",
                                 "sender_position", "recipient_uids", "sender_died_this_step"]))

    def test_message_obs_flag_excludes_channels(self):
        env = make_env(message_mode="symbol", num_symbols=4, message_obs=False)
        place(env, [(3, 3), (3, 4), (0, 0)])
        obs, _, _, info = env.step(waits(env, **{"0": sig(env, 0)}))
        self.assertEqual(obs.shape[1], 3 * 25 + 2)
        self.assertEqual(len(info["messages"]), 1)
        self.assertEqual(env.get_agent_view(1)["heard"], [{"symbol": 0, "dx": 0, "dy": -1}])

    def test_messages_cleared_at_next_episode(self):
        env = self.env
        env.step(waits(env, **{"0": sig(env, 0)}))
        self.assertTrue(env.heard_messages)
        env.start_next_episode()
        self.assertEqual(env.heard_messages, [])


if __name__ == "__main__":
    unittest.main()
