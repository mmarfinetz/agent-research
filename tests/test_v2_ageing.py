import unittest

from v2_helpers import make_env, place, waits
from agents.render import render_prompt

R = 7


class TestAgeing(unittest.TestCase):
    def test_founder_dies_on_reaching_max_age(self):
        env = make_env(max_age=5)
        place(env, [(1, 1), (3, 3), (5, 5)], energies=[1.0, 1.0, 1.0])
        for step in range(5):
            _, _, _, info = env.step(waits(env))
            self.assertTrue(all(a.alive for a in env.agents), step)
            self.assertEqual(env.age_of_slot(0), step + 1)
        _, _, _, info = env.step(waits(env))  # global step 5: age reaches 5
        self.assertTrue(all(info["died_this_step"]))
        for uid in (0, 1, 2):
            self.assertEqual(env.lineage[uid]["death_step"], 5)
            self.assertEqual(env.lineage[uid]["death_step"] - env.lineage[uid]["birth_step"], 5)
            self.assertEqual(env.lineage[uid]["death_cause"], "age")
        self.assertEqual(len(env.corpses), 3)
        self.assertEqual(env.agents[0].energy, 0.0)

    def test_child_dies_max_age_after_its_birth_step(self):
        env = make_env(max_age=6, births_enabled=True, max_population=4, birth_cooldown=100)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.4, 1.0, 1.0])
        env.step(waits(env))
        env.step(waits(env))
        _, _, _, info = env.step(waits(env, **{"0": R}))  # child born in global step 2
        child_uid = info["births"][0]["child_uid"]
        self.assertEqual(env.lineage[child_uid]["birth_step"], 2)
        while env.lineage[child_uid]["death_step"] is None:
            env.step(waits(env))
        self.assertEqual(env.lineage[child_uid]["death_step"], 8)
        self.assertEqual(env.lineage[child_uid]["death_cause"], "age")
        self.assertEqual(env.lineage[0]["death_step"], 6)

    def test_starvation_cause_recorded(self):
        env = make_env(max_age=50, metabolic_cost=0.3)
        place(env, [(1, 1), (3, 3), (5, 5)], energies=[0.5, 1.0, 1.0])
        env.step(waits(env))
        env.step(waits(env))
        self.assertEqual(env.lineage[0]["death_cause"], "starvation")
        self.assertEqual(env.lineage[0]["death_step"], 1)

    def test_slot_reuse_after_ageing_death(self):
        env = make_env(max_age=3, births_enabled=True, max_population=3, birth_cooldown=0,
                       child_initial_cooldown=0)
        place(env, [(3, 3), (0, 0), (6, 6)], energies=[1.0, 1.0, 1.0])
        env.lineage[0]["birth_step"] = 2  # slot 0 is "younger": it outlives the others
        for _ in range(4):
            env.step(waits(env))
        self.assertTrue(env.agents[0].alive)
        self.assertFalse(env.agents[1].alive or env.agents[2].alive)
        self.assertEqual(env.lineage[1]["death_cause"], "age")
        env.agents[0].energy = 1.4
        _, _, _, info = env.step(waits(env, **{"0": R}))
        self.assertEqual(info["births"][0]["slot"], 1)  # earliest-dead slot reused
        child = env.agents[1]
        self.assertEqual((child.uid, child.parent_uid, child.generation), (3, 0, 1))
        self.assertEqual(env.lineage[3]["birth_step"], 4)
        self.assertIsNone(env.lineage[3]["death_cause"])
        self.assertEqual(env.age_of_slot(1), 1)
        self.assertEqual(sorted(c["uid"] for c in env.corpses), [1, 2])

    def test_off_by_default_and_validation(self):
        env = make_env()
        self.assertIsNone(env.max_age)
        place(env, [(1, 1), (3, 3), (5, 5)], energies=[1.0, 1.0, 1.0])
        for _ in range(40):
            env.step(waits(env))
        self.assertTrue(all(a.alive for a in env.agents))
        self.assertNotIn("age reaches", render_prompt(env.get_agent_view(0), [], {}))
        with self.assertRaises(ValueError):
            make_env(max_age=0)

    def test_prompt_states_rule_and_age(self):
        env = make_env(max_age=30)
        env.step(waits(env))
        text = render_prompt(env.get_agent_view(0), [], {})
        self.assertIn("An agent dies when its age reaches 30 steps.", text)
        self.assertIn("Your age: 1 of 30 steps", text)


if __name__ == "__main__":
    unittest.main()
