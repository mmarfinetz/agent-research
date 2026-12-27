"""Gate 0a harness: it must be the calibrated simulation when nobody gets a message, and messages must be right."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import step4_gate0a as g  # noqa: E402
from agents.policy import CalibrationPolicy  # noqa: E402
from calibrate_v2_ecology import simulate  # noqa: E402
from envs.viability_world_v2 import ViabilityWorldV2  # noqa: E402

INF = g.INF


class TestBaselineEqualsCalibration(unittest.TestCase):
    def test_lineage_identical_to_teacherproxy(self):
        for world, horizon in (("c134", 800), ("c044", 600)):
            env = g.load_env_config(world)
            for seed in (0, 1):
                a = g.run(env, ("none",), seed, horizon=horizon)
                b = simulate(env, episodes=int(np.ceil(horizon / env["max_steps"])), policy_name="teacherproxy",
                             seed=seed, horizon=horizon)
                self.assertGreater(len(a["children"]), 10)
                self.assertEqual(a["lineage"], b["lineage"], f"{world} seed {seed}")

    def test_choose_equals_calibration_policy_on_views(self):
        env = ViabilityWorldV2(seed=3, **g.load_env_config("c134"))
        env.reset(seed=3)
        geo = g.Geometry(env.grid_size, env.obs_radius)
        rng = np.random.RandomState(0)
        checked = blind = 0
        for step in range(300):
            live = env.live_slots()
            if not live:
                env.reset(seed=int(rng.randint(1000)))
                continue
            env.food_active &= rng.rand(6, 6) < (0.0 if step % 5 == 0 else 0.6)  # thin the food, so some see none
            food = env.food_active.ravel().tolist()
            for slot in live:
                ceiling = float(rng.choice([0.8, 1.1, 1.5]))
                view = env.get_agent_view(slot)
                cell = env.agents[slot].position[0] * env.grid_size + env.agents[slot].position[1]
                ours = g.choose(cell, env.agents[slot].energy, ceiling, env.reproduce_eligible(slot), food, geo,
                                env.global_step)
                self.assertEqual(ours, CalibrationPolicy(forage_ceiling=ceiling).choose(view))
                checked += 1
                blind += not any(any(r) for r in view["food"])
            masks = env.get_action_masks()
            env.step([int(rng.choice(np.flatnonzero(m))) for m in masks])
        self.assertGreater(checked, 500)
        self.assertGreater(blind, 0)


class TestMessages(unittest.TestCase):
    def setUp(self):
        self.geo = g.Geometry(6, 2)

    def test_truth_timer_matches_when_food_returns(self):
        env = ViabilityWorldV2(seed=5, **g.load_env_config("c134"))
        env.reset(seed=5)
        slot = env.live_slots()[0]
        cell = tuple(map(int, np.argwhere(env.food_active)[0]))
        env.agents[slot].position = cell
        actions = np.full(env.num_agents, 6)
        actions[slot] = 4
        env.step(actions)
        due = g.truth(env)[cell[0] * 6 + cell[1]]
        self.assertGreater(due, env.global_step)
        while not env.food_active[cell]:
            for s in env.live_slots():
                env.set_agent_energy(s, 1.0)
            env.step(np.full(env.num_agents, 6))
        self.assertEqual(env.global_step, due)

    def test_truth_marks_barren_cells_unknown(self):
        env = ViabilityWorldV2(seed=5, **g.load_env_config("c134"))
        env.reset(seed=5)
        known = np.array(g.truth(env)).reshape(6, 6)
        self.assertTrue(np.array_equal(known != INF, env.food_active))

    def test_message_sends_child_to_unseen_food_and_none_goes_north(self):
        food = [False] * 36
        food[35] = True  # far corner, outside the window of cell 0
        known = [INF] * 36
        known[35] = 0
        self.assertEqual(g.choose(0, 0.5, 1.5, False, food, self.geo, 0), 0)
        self.assertEqual(g.choose(0, 0.5, 1.5, False, food, self.geo, 0, known), 2)

    def test_waits_for_regrowth_when_that_is_sooner(self):
        food = [False] * 36
        food[2] = True  # distance 2 from cell 0
        known = [INF] * 36
        known[0] = 11
        self.assertEqual(g.choose(0, 0.5, 1.5, False, food, self.geo, 10, known), g.WAIT)
        known[0] = 14
        self.assertEqual(g.choose(0, 0.5, 1.5, False, food, self.geo, 10, known), 1)

    def test_look_corrects_only_told_sites_unless_learning(self):
        food = [False] * 36
        food[1] = True
        known = [INF] * 36
        known[7] = 3
        told = list(known)
        g.look(told, 0, food, self.geo, 5, 12, learn=False)
        self.assertEqual((told[1], told[7]), (INF, 17))
        g.look(known, 0, food, self.geo, 5, 12, learn=True)
        self.assertEqual(known[1], 5)

    def test_shift_moves_and_drops_cells_off_the_grid(self):
        msg = [INF] * 36
        msg[0], msg[35] = 4, 9
        out = g.shift(msg, 6, 1, 1, 10)
        self.assertEqual(out[7], 14)
        self.assertEqual(sum(v != INF for v in out), 1)


class TestMeasuredChild(unittest.TestCase):
    def table(self, action):
        row = np.cumsum(np.eye(12)[action])
        return {"reproduce": 1.0, "bins": np.array([0.4, 0.8, 1.2]), "cdf": [[row] * 4, [row] * 4]}

    def act(self, action, known=None, food_here=False, follow=1.0, may=False):
        food = [False] * 36
        food[14] = food_here
        return [g.measured_action(self.table(action), 14, 0.5, may, food, g.Geometry(6, 2), 0, known, follow,
                                  np.random.RandomState(i), np.random.RandomState(i)) for i in range(200)]

    def test_moves_are_uniform_without_a_message_and_directed_with_one(self):
        counts = np.bincount(self.act(2), minlength=4)
        self.assertGreater(counts.min(), 30)
        known = [INF] * 36
        known[17] = 0  # three cells east
        self.assertEqual(set(self.act(2, known)), {1})
        self.assertGreater(len(set(self.act(2, known, follow=0.3))), 1)
        known[14] = 1  # own cell regrows next step: nearer in time
        self.assertEqual(set(self.act(2, known)), {g.WAIT})

    def test_message_does_not_override_eating_waiting_or_birth(self):
        known = [INF] * 36
        known[17] = 0
        self.assertEqual(set(self.act(g.FORAGE, known, food_here=True)), {g.FORAGE})
        self.assertEqual(set(self.act(g.WAIT, known)), {g.WAIT})
        self.assertEqual(set(self.act(2, known, may=True)), {g.REPRODUCE})


class TestRuns(unittest.TestCase):
    def test_deterministic_and_arms_assigned(self):
        env = g.load_env_config("c134")
        for planner in (False, True):
            a = g.run(env, g.RUN_TYPES["R2"], 2, horizon=500, planner=planner)
            b = g.run(env, g.RUN_TYPES["R2"], 2, horizon=500, planner=planner)
            self.assertEqual(a["children"], b["children"])
            self.assertEqual({r["arm"] for r in a["children"]}, set(g.RUN_TYPES["R2"]))

    def test_scope_and_expiry_limit_the_message(self):
        env = g.load_env_config("c134")
        table = TestMeasuredChild().table(2)
        table["cdf"][1] = [np.cumsum(np.eye(12)[g.FORAGE])] * 4  # eat when there is food, else walk
        runs = {k: g.run(env, ("own",), 2, horizon=300, measured=table, **o)["lineage"] for k, o in
                {"all": {}, "seen": {"scope": "seen"}, "unseen": {"scope": "unseen"}, "short": {"note_steps": 3}}.items()}
        self.assertEqual(runs["all"], g.run(env, ("own",), 2, horizon=300, measured=table, note_steps=10**6)["lineage"])
        for k in ("seen", "unseen", "short"):
            self.assertNotEqual(runs["all"], runs[k], k)

    def test_literal_reading_differs_once_the_child_moves(self):
        env = g.load_env_config("c134")
        table = TestMeasuredChild().table(2)
        table["cdf"][1] = [np.cumsum(np.eye(12)[g.FORAGE])] * 4
        a = g.run(env, ("own",), 2, horizon=300, measured=table)["lineage"]
        self.assertNotEqual(a, g.run(env, ("own",), 2, horizon=300, measured=table, literal=True)["lineage"])
        first = {k: g.run(env, ("own",), 2, horizon=300, measured=table, note_steps=1, literal=k)["lineage"] for k in (True, False)}
        self.assertEqual(first[True], first[False])  # one step after birth the child has not moved yet

    def test_messages_change_behaviour(self):
        env = g.load_env_config("c134")
        base = g.run(env, ("none",), 2, horizon=400)["lineage"]
        for arm in ("oracle", "wrong", "own", "live", "oracle8"):
            self.assertNotEqual(base, g.run(env, (arm,), 2, horizon=400)["lineage"], arm)


class TestTextNotes(unittest.TestCase):
    """The rehearsal's notes: one place, written after birth, directions kept up to date."""

    TABLE = {"bins": [], "cdf": [[np.cumsum([.25, .25, .25, .25] + [0] * 8)], [np.cumsum([0, 0, 0, 0, 1] + [0] * 7)]], "reproduce": 1.0}

    def note(self, **kw):
        return {"source": "view", "accuracy": 1.0, **kw}

    def test_writing(self):
        geo, food = g.Geometry(6, 2), [False] * 36
        rng = np.random.RandomState(0)
        self.assertIsNone(g.write_note(14, food, [INF] * 36, 0, geo, "view", 1.0, rng))
        food[14] = food[2] = food[15] = food[35] = True  # own cell, two rows north, one east, far away
        self.assertEqual(g.write_note(14, food, [INF] * 36, 0, geo, "view", 1.0, rng), 15)
        wrong = {g.write_note(14, food, [INF] * 36, 0, geo, "view", 0.0, rng) for _ in range(300)}
        self.assertTrue(all(not food[d] and d != 14 and max(abs(d // 6 - 2), abs(d % 6 - 2)) <= 2 for d in wrong))
        self.assertGreater(len(wrong), 15)
        known = [INF] * 36
        known[35], known[0] = 3, 9
        self.assertEqual(g.write_note(14, food, known, 5, geo, "episode", 1.0, rng), 35)  # cell 0 is believed empty until 9
        share = np.mean([g.write_note(14, food, known, 0, geo, "view", 0.65, rng) == 15 for _ in range(4000)])
        self.assertAlmostEqual(share, 0.65, delta=0.03)

    def test_moved_place(self):
        self.assertEqual(g.moved_place(14, 6, 15, 21), 20)
        self.assertIsNone(g.moved_place(0, 6, 7, 1))

    def test_no_note_arm_changes_nothing(self):
        env = g.load_env_config("c134")
        a = g.run(env, ("none",), 3, horizon=600, measured=self.TABLE)
        b = g.run(env, ("none",), 3, horizon=600, measured=self.TABLE, text_note=self.note())
        self.assertGreater(len(a["children"]), 20)
        self.assertEqual(a["lineage"], b["lineage"])

    def test_true_notes_are_true_and_followers_arrive(self):
        env = g.load_env_config("c134")
        rows = g.run(env, g.RUN_TYPES["A3"], 4, horizon=1200, measured=self.TABLE, text_note=self.note())["children"]
        got = [r for r in rows if r["arm"] == "own" and r["has_note"]]
        self.assertGreater(len(got), 10)
        self.assertTrue(all(r["note_true"] and r["note_given"] for r in got))
        self.assertFalse(any(r["note_given"] for r in rows if r["arm"] == "none"))
        lived = [r for r in got if r["death_step"] < 0 or r["death_step"] - r["birth_step"] > 12]
        lived = [r for r in lived if r["episode_left"] > 12]
        self.assertGreater(np.mean([0 <= r["reached"] <= 12 for r in lived]), 0.8)  # detours: food underfoot is eaten first
        self.assertTrue(all(r["has_donor"] and r["note_given"] for r in rows if r["arm"] == "shuffled_rel" and r["has_donor"]))


if __name__ == "__main__":
    unittest.main()
