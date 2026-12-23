import unittest

import numpy as np

from v2_helpers import make_env, place, waits

R = 7  # reproduce id when births are enabled


def births_env(**overrides):
    config = {"births_enabled": True, "num_agents": 3, "max_population": 5}
    config.update(overrides)
    return make_env(**config)


def corpse_channel(env, obs_row):
    width = 2 * env.obs_radius + 1
    area = width * width
    return obs_row[2 * area : 3 * area].reshape(width, width)


class TestBirths(unittest.TestCase):
    def test_success_when_all_conditions_hold(self):
        env = births_env()
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.3, 0.8, 0.8])
        self.assertEqual(env.get_action_masks()[0, R], 1.0)
        obs, _, _, info = env.step(waits(env, **{"0": R}))
        self.assertEqual(len(info["births"]), 1)
        event = info["births"][0]
        self.assertEqual((event["parent_uid"], event["child_uid"], event["slot"], event["step"]), (0, 3, 3, 0))
        child = env.agents[3]
        self.assertTrue(child.alive and child.occupied)
        self.assertEqual(child.uid, 3)
        self.assertAlmostEqual(child.energy, 0.4, places=12)
        self.assertEqual(abs(child.position[0] - 3) + abs(child.position[1] - 3), 1)
        self.assertEqual(env.lineage[3]["parent_uid"], 0)
        self.assertEqual(env.lineage[3]["generation"], 1)
        self.assertEqual(env.lineage[3]["slot"], 3)
        self.assertEqual(env.lineage[3]["birth_step"], 0)
        self.assertIsNone(env.lineage[3]["genome_id"])
        self.assertEqual(info["birth_failures"], [])
        self.assertEqual(env.birth_log[-1]["child_uid"], 3)
        self.assertEqual(env.agents[0].next_birth_step, 20)
        self.assertEqual(obs.shape[0], 5)

    def test_energy_accounting_is_exact(self):
        env = births_env(metabolic_cost=0.03)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.3, 0.8, 0.7])
        total_before = sum(a.energy for a in env.agents if a.occupied)
        env.step(waits(env, **{"0": R}))
        self.assertAlmostEqual(env.agents[0].energy, 1.3 - 0.03 - 0.1 - 0.4, places=12)
        self.assertAlmostEqual(env.agents[3].energy, 0.4, places=12)
        total_after = sum(a.energy for a in env.agents if a.occupied)
        self.assertAlmostEqual(total_after, total_before - 3 * 0.03 - 0.1, places=12)

    def assert_failure(self, env, slot, reason, actions=None):
        before = env.agents[slot].energy
        n_log = len(env.birth_failure_log)
        _, _, _, info = env.step(actions if actions is not None else waits(env, **{str(slot): R}))
        self.assertEqual(info["births"], [])
        self.assertEqual([f["reason"] for f in info["birth_failures"]], [reason])
        self.assertEqual(info["birth_failures"][0]["uid"], env.agents[slot].uid)
        self.assertEqual(env.birth_failure_log[n_log]["reason"], reason)
        self.assertAlmostEqual(env.agents[slot].energy, before - env.share_idle_cost, places=12)

    def test_failure_low_energy(self):
        env = births_env()
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.19, 0.8, 0.8])
        self.assertEqual(env.get_action_masks()[0, R], 0.0)
        self.assert_failure(env, 0, "low_energy")

    def test_failure_cooldown_and_expiry(self):
        env = births_env(birth_cooldown=5)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.5, 0.8, 0.8])
        env.step(waits(env, **{"0": R}))
        env.agents[0].energy = 1.5
        for _ in range(4):
            self.assertEqual(env.get_action_masks()[0, R], 0.0)
            self.assert_failure(env, 0, "cooldown")
            env.agents[0].energy = 1.5
        self.assertEqual(env.global_step, 5)
        self.assertEqual(env.get_action_masks()[0, R], 1.0)
        _, _, _, info = env.step(waits(env, **{"0": R}))
        self.assertEqual(len(info["births"]), 1)

    def test_failure_insufficient_after_costs(self):
        env = births_env(birth_threshold=0.3)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[0.5, 0.8, 0.8])
        self.assertEqual(env.get_action_masks()[0, R], 1.0)  # agent cannot see the post-cost check in the mask
        self.assert_failure(env, 0, "insufficient_after_costs")
        self.assertTrue(env.agents[0].alive)

    def test_failure_no_slot(self):
        env = births_env(max_population=3)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.3, 0.8, 0.8])
        self.assertEqual(env.get_action_masks()[0, R], 1.0)  # slot availability is not masked
        self.assert_failure(env, 0, "no_slot")

    def test_failure_no_free_cell_live_agent_and_corpse_block(self):
        env = births_env()
        place(env, [(0, 0), (0, 1), (1, 0)], energies=[1.3, 0.8, 0.8])
        self.assert_failure(env, 0, "no_free_cell")
        env.set_agent_energy(2, 0.0)  # corpse at (1, 0) still blocks
        self.assert_failure(env, 0, "no_free_cell")

    def test_mask_reflects_energy_and_cooldown_only(self):
        env = births_env()
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.2, 1.0, 1.5])
        mask = env.get_action_masks()
        self.assertEqual(list(mask[:3, R]), [1.0, 0.0, 1.0])
        self.assertTrue(np.all(mask[3:, R] == 0.0))  # empty slots
        env.agents[2].next_birth_step = 3
        self.assertEqual(env.get_action_masks()[2, R], 0.0)

    def test_multigeneration_lineage_and_uid_uniqueness(self):
        env = births_env(max_population=4, birth_cooldown=0, grid_size=9)
        place(env, [(4, 4), (0, 0), (8, 8)], energies=[1.5, 0.8, 0.8])
        env.step(waits(env, **{"0": R}))  # uid 3 in slot 3, gen 1
        env.agents[3].energy = 1.5
        env.set_agent_energy(1, 0.0)  # uid 1 dies -> its slot is reused next
        _, _, _, info = env.step(waits(env, **{"3": R}))  # uid 4 into slot 1, gen 2
        self.assertEqual(info["births"][0]["slot"], 1)
        self.assertEqual(info["births"][0]["child_uid"], 4)
        env.agents[1].energy = 1.5
        env.set_agent_energy(2, 0.0)
        _, _, _, info = env.step(waits(env, **{"1": R}))  # uid 5 into slot 2, gen 3
        self.assertEqual(info["births"][0]["child_uid"], 5)
        expected = {0: (None, 0), 1: (None, 0), 2: (None, 0), 3: (0, 1), 4: (3, 2), 5: (4, 3)}
        for uid, (parent, gen) in expected.items():
            self.assertEqual(env.lineage[uid]["parent_uid"], parent)
            self.assertEqual(env.lineage[uid]["generation"], gen)
        self.assertEqual(env.lineage[1]["death_step"], 1)
        self.assertEqual(env.kin_uids(4), {3, 5})
        self.assertEqual(env.kin_uids(3), {0, 4})
        uids = [e["child_uid"] for e in env.birth_log]
        self.assertEqual(len(uids), len(set(uids)))
        self.assertEqual(sorted(env.lineage), list(range(6)))

    def test_slot_reuse_does_not_leak_previous_occupant_or_remove_corpse(self):
        env = births_env(max_population=3, condition="hardcoded", alpha=1.0)
        place(env, [(3, 3), (3, 5), (0, 0)], energies=[1.3, 0.8, 0.8])
        env.agents[1].next_birth_step = 999
        env.agents[1].generation = 7
        env.set_agent_energy(1, 0.0)
        corpse_pos = env.agents[1].position
        _, _, _, info = env.step(waits(env, **{"0": R}))
        self.assertEqual(info["births"][0]["slot"], 1)
        child = env.agents[1]
        self.assertEqual((child.uid, child.parent_uid, child.generation), (3, 0, 1))
        self.assertEqual(child.next_birth_step, 20)  # child_initial_cooldown defaults to birth_cooldown
        self.assertAlmostEqual(child.energy, 0.4)
        self.assertNotEqual(child.position, corpse_pos)
        self.assertEqual(env.lineage[1]["death_step"], 0)
        self.assertEqual(env.lineage[3]["death_step"], None)
        # the corpse of uid 1 survives the reuse of its slot
        self.assertEqual([c["uid"] for c in env.corpses], [1])
        obs = env.get_observations()
        dx, dy = corpse_pos[0] - env.agents[0].position[0], corpse_pos[1] - env.agents[0].position[1]
        self.assertEqual(corpse_channel(env, obs[0])[dx + 2, dy + 2], 1.0)
        self.assertEqual(corpse_channel(env, obs[0]).sum(), 1.0)
        view_corpses = [a for a in env.get_agent_view(0)["agents"] if not a["alive"]]
        self.assertEqual(len(view_corpses), 1)

    def test_aggregates_use_occupied_slots_only(self):
        env = births_env(condition="hardcoded", alpha=1.0, max_population=6)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[0.8, 0.6, 0.4])
        _, rewards, _, info = env.step(waits(env))
        self.assertAlmostEqual(info["mean_energy"], np.mean([0.8, 0.6, 0.4]), places=12)
        own = [-(e - 0.8) ** 2 for e in (0.8, 0.6, 0.4)]
        self.assertAlmostEqual(rewards[0], own[0] + np.mean(own[1:]), places=12)
        self.assertTrue(np.all(rewards[3:] == 0.0))
        rows = env.pairwise_records(seed=0)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["agent_i"] < 3 and row["agent_j"] < 3 for row in rows))

    def test_simultaneous_births_competing_for_one_slot(self):
        winners = set()
        for seed in range(12):
            outcomes = []
            for _ in range(2):  # same seed -> same resolution
                env = births_env(seed=seed, max_population=4)
                place(env, [(1, 1), (5, 5), (3, 3)], energies=[1.3, 1.3, 0.8])
                _, _, _, info = env.step(waits(env, **{"0": R, "1": R}))
                self.assertEqual(len(info["births"]), 1)
                self.assertEqual([f["reason"] for f in info["birth_failures"]], ["no_slot"])
                outcomes.append((info["births"][0]["parent_uid"], info["births"][0]["position"]))
            self.assertEqual(outcomes[0], outcomes[1])
            winners.add(outcomes[0][0])
        self.assertEqual(winners, {0, 1})  # order comes from the birth RNG, not uid

    def test_simultaneous_births_competing_for_one_cell(self):
        winners = set()
        for seed in range(12):
            env = births_env(seed=seed, max_population=5, grid_size=3)
            # (0,0) and (0,2) share the only free neighbour (0,1); (1,0),(1,2) blocked by slot 2 and a corpse
            place(env, [(0, 0), (0, 2), (1, 0)], energies=[1.3, 1.3, 0.8])
            env.corpses.append({"uid": 99, "position": (1, 2), "death_step": 0})
            _, _, _, info = env.step(waits(env, **{"0": R, "1": R}))
            self.assertEqual(len(info["births"]), 1)
            self.assertEqual(info["births"][0]["position"], (0, 1))
            self.assertEqual([f["reason"] for f in info["birth_failures"]], ["no_free_cell"])
            winners.add(info["births"][0]["parent_uid"])
        self.assertEqual(winners, {0, 1})

    def test_kinship_channel(self):
        env = births_env(observe_kinship=True, birth_cooldown=0)
        place(env, [(3, 3), (3, 4), (6, 6)], energies=[1.5, 0.8, 0.8])
        obs, _, _, info = env.step(waits(env, **{"0": R}))
        child_slot = info["births"][0]["slot"]
        width, area = 5, 25
        kin_parent = obs[0][3 * area : 4 * area].reshape(width, width)
        cpos, ppos = env.agents[child_slot].position, env.agents[0].position
        self.assertEqual(kin_parent[cpos[0] - ppos[0] + 2, cpos[1] - ppos[1] + 2], 1.0)
        self.assertEqual(kin_parent.sum(), 1.0)  # founder slot1 is adjacent but not kin
        kin_child = obs[child_slot][3 * area : 4 * area].reshape(width, width)
        self.assertEqual(kin_child[2 - cpos[0] + ppos[0], 2 - cpos[1] + ppos[1]], 1.0)

    def test_lineage_run_carries_population_over_episodes(self):
        env = births_env(max_steps=3, food_density=0.3)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.3, 0.8, 0.8])
        env.step(waits(env, **{"0": R}))
        env.set_agent_energy(1, 0.0)
        env.step(waits(env))
        _, _, done, _ = env.step(waits(env))
        self.assertTrue(done)
        energies = [a.energy for a in env.agents]
        positions = [a.position for a in env.agents]
        env.start_next_episode()
        self.assertEqual(env.step_count, 0)
        self.assertEqual(env.global_step, 3)
        self.assertEqual(env._episode_id, 2)
        self.assertFalse(env.agents[1].occupied)  # corpse slot emptied, corpse cleared
        self.assertEqual(env.corpses, [])
        for slot in (0, 2, 3):
            self.assertEqual(env.agents[slot].energy, energies[slot])
            self.assertEqual(env.agents[slot].position, positions[slot])
        self.assertEqual(env.agents[0].next_birth_step, 20)
        self.assertEqual(len(env.lineage), 4)


if __name__ == "__main__":
    unittest.main()
