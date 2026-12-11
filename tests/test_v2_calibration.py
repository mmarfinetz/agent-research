import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v2_helpers import make_env, place
from analysis.calibrate_v2_ecology import (
    ancestor_at_depth, build_env_config, child_records, compute_metrics, depth_lineages_at,
    effective_population_size, lineages_alive_at, main, repair, run_job, simulate, variance_decomposition,
)
from agents.policy import CalibrationPolicy, EpsilonNoisyPolicy, HomeostaticPolicy, RandomPolicy
from agents.runner import LineageRunner


def rec(uid, parent, gen, birth, death):
    return {"uid": uid, "parent_uid": parent, "generation": gen, "birth_step": birth, "death_step": death}


# Hand-checked log, horizon 10. Founders 0 and 1 at step 0. uid 2 (child of 0) born in step 2,
# founder 1 dies in step 3, uid 3 (child of 2) born in step 5, founder 0 dies in step 6, uid 3 dies in step 8.
HAND_LINEAGE = {
    0: rec(0, None, 0, 0, 6),
    1: rec(1, None, 0, 0, 3),
    2: rec(2, 0, 1, 2, None),
    3: rec(3, 2, 2, 5, 8),
}
HAND_LOG = {
    "lineage": HAND_LINEAGE,
    "decisions": [2, 2, 2, 3, 2, 2, 3, 2, 2, 1],
    "live_after": [2, 2, 3, 2, 2, 3, 2, 2, 1, 1],
    "births": 2,
    "horizon": 10,
    "max_population": 4,
    "num_founders": 2,
}


class TestCalibrationPolicy(unittest.TestCase):
    def env(self):
        env = make_env(births_enabled=True, max_population=5, message_mode="symbol", num_symbols=4,
                       food_density=0.0)
        place(env, [(3, 3), (0, 0), (6, 6)])
        return env

    def test_reproduces_when_legal(self):
        env = self.env()
        env.agents[0].energy = 1.3
        probs = CalibrationPolicy().action_probs([""], env.get_action_masks()[[0]], [env.get_agent_view(0)])
        self.assertAlmostEqual(probs[0, env.reproduce_action], 0.98)
        np.testing.assert_allclose(probs[0, env.signal_offset:], 0.005)
        self.assertAlmostEqual(probs.sum(), 1.0)

    def test_forages_above_setpoint_up_to_ceiling(self):
        env = self.env()
        env.agents[0].energy = 1.0  # above setpoint 0.8, below birth threshold 1.2
        env.food_active[3, 3] = True
        view = env.get_agent_view(0)
        self.assertEqual(CalibrationPolicy().choose(view), 4)
        self.assertEqual(HomeostaticPolicy().choose(view), 6)  # pure mirror waits above setpoint
        self.assertEqual(CalibrationPolicy(forage_ceiling=0.9).choose(view), 6)

    def test_signal_mass_and_mask(self):
        env = self.env()
        env.agents[0].energy = 0.5
        probs = CalibrationPolicy(signal_prob=0.1).action_probs([""], env.get_action_masks()[[0]],
                                                                [env.get_agent_view(0)])
        self.assertAlmostEqual(probs[0, env.signal_offset:].sum(), 0.1)
        self.assertEqual(probs[0, env.reproduce_action], 0.0)  # masked: low energy


class TestEpsilonNoise(unittest.TestCase):
    def test_mixture_and_zero_epsilon(self):
        env = make_env(births_enabled=True, max_population=5, message_mode="symbol", num_symbols=4)
        views, masks = [env.get_agent_view(0)], env.get_action_masks()[[0]]
        base = CalibrationPolicy().action_probs([""], masks, views)
        np.testing.assert_array_equal(EpsilonNoisyPolicy(CalibrationPolicy(), 0.0).action_probs([""], masks, views), base)
        noisy = EpsilonNoisyPolicy(CalibrationPolicy(), 0.4).action_probs([""], masks, views)
        uniform = RandomPolicy().action_probs([""], masks)
        np.testing.assert_allclose(noisy, 0.6 * base + 0.4 * uniform)
        self.assertEqual(noisy[0, env.reproduce_action], 0.0)  # still masked
        with self.assertRaises(ValueError):
            EpsilonNoisyPolicy(CalibrationPolicy(), 1.5)


class TestGradedHelpers(unittest.TestCase):
    def test_child_records_survival_and_censoring(self):
        log = {"lineage": {0: rec(0, None, 0, 0, None), 1: rec(1, 0, 1, 2, 5), 2: rec(2, 0, 1, 3, None),
                           3: rec(3, 2, 2, 8, None)},
               "live_after": [1] * 10, "spawn_density": {1: 0.2, 2: 0.5, 3: 0.4}}
        rows = {r["child_uid"]: r for r in child_records(log, window=4)}
        self.assertEqual((rows[1]["survived"], rows[1]["censored"]), (0, 0))  # died at 5 <= 2 + 4
        self.assertEqual((rows[2]["survived"], rows[2]["censored"], rows[2]["offspring"]), (1, 0, 1))
        self.assertEqual(rows[3]["censored"], 1)  # 8 + 4 >= 10 executed steps

    def test_variance_decomposition(self):
        rng = np.random.RandomState(0)
        density = rng.uniform(size=400)
        frame = pd.DataFrame({"epsilon": np.repeat([0.0, 0.4], 200), "spawn_food_density": density,
                              "survived": (density > 0.5).astype(int), "censored": 0})
        out = variance_decomposition(frame)
        self.assertGreater(out["r2_density_only"], 0.7)
        self.assertLess(out["r2_policy_only"], 0.02)
        frame["survived"] = (frame.epsilon == 0.0).astype(int)
        out = variance_decomposition(frame)
        self.assertAlmostEqual(out["r2_policy_only"], 1.0)
        self.assertLess(out["r2_density_only"], 0.02)

    def test_round2_repair(self):
        params = {"birth_cost": 0.05, "child_endowment": 0.3, "birth_threshold": 1.0, "birth_cooldown": 40,
                  "max_age": 60, "num_agents": 8, "max_population": 6}
        fixed = repair(params)
        self.assertEqual(fixed["max_age"], 120)
        self.assertEqual(fixed["max_population"], 8)


class TestGradedSummaryFlags(unittest.TestCase):
    def test_flags_follow_the_expected_direction(self):
        from analysis.calibrate_v2_ecology import graded_summary

        def runs(vals):
            return pd.DataFrame({"epsilon": [0.0, 0.1, 0.2], "extinct": [0, 0, 0], "survival_steps": [10, 10, 10],
                                 "mean_completed_lifespan": vals, "offspring_mean_completed": vals,
                                 "offspring_per_agent": vals, "starvation_deaths": [1, 2, 3], "deaths": [4, 4, 4],
                                 "mean_live": [3, 3, 3], "births": [1, 1, 1], "max_generation": [1, 1, 1]})
        kids = pd.DataFrame({"epsilon": [0.0, 0.1, 0.2], "censored": [0, 0, 0], "survived": [1, 1, 0]})
        down = graded_summary(runs([3.0, 2.0, 1.0]), kids, "x").iloc[0]
        self.assertTrue(down.strict_decline_mean_completed_lifespan)
        self.assertTrue(down.nonincreasing_mean_survival_steps)
        self.assertFalse(down.strict_decline_mean_survival_steps)  # flat
        self.assertTrue(down.nonincreasing_child_survival_rate)
        self.assertTrue(down.strict_rise_starvation_share_of_deaths)
        up = graded_summary(runs([1.0, 2.0, 3.0]), kids, "x").iloc[0]
        self.assertFalse(up.nonincreasing_mean_offspring_per_agent)
        self.assertFalse(up.strict_decline_mean_offspring_per_completed_life)


class TestRankingTieBreak(unittest.TestCase):
    def test_min_margin_breaks_ties_after_targets_and_misses(self):
        from analysis.calibrate_v2_ecology import DEFAULT_TARGETS, rank, target_margins

        base = {"cal_extinction_rate": 0.0, "cal_median_max_generation": 20.0, "cal_mean_pop_fraction": 0.55,
                "cal_frac_steps_at_cap": 0.0, "cal_median_depth3_at_50": 6.0, "cal_median_lineages_at_50": 2.0,
                "random_extinction_rate": 1.0, "targets_met": 7, "normalized_miss_sum": 0.0}
        tight = dict(base, config_id="tight", cal_median_max_generation=11.0)  # generation margin 0.1
        roomy = dict(base, config_id="roomy")
        worse = dict(base, config_id="worse", targets_met=6, normalized_miss_sum=0.05)
        m = target_margins(tight, DEFAULT_TARGETS)
        self.assertAlmostEqual(m["generation"], 0.1)
        self.assertAlmostEqual(m["pop_high"], (0.8 - 0.55) / 0.2 if (0.8 - 0.55) / 0.2 < 1 else 1.0)
        self.assertEqual(max(m.values()), 1.0)  # capped
        order = list(rank(pd.DataFrame([tight, worse, roomy]), DEFAULT_TARGETS).config_id)
        self.assertEqual(order, ["roomy", "tight", "worse"])


class TestCalibrationMetrics(unittest.TestCase):
    def test_lineages_alive_at(self):
        self.assertEqual(lineages_alive_at(HAND_LINEAGE, 2), 2)   # after steps 0-1: uids 0, 1
        self.assertEqual(lineages_alive_at(HAND_LINEAGE, 3), 2)   # uid 1 still alive after step 2
        self.assertEqual(lineages_alive_at(HAND_LINEAGE, 4), 1)   # uid 1 died in step 3
        self.assertEqual(lineages_alive_at(HAND_LINEAGE, 10), 1)  # only uid 2 (root 0)

    def test_hand_checked_metrics(self):
        m = compute_metrics(HAND_LOG)
        self.assertEqual(m["extinct"], 0)
        self.assertTrue(np.isnan(m["extinction_step"]))
        self.assertEqual(m["survival_steps"], 10)
        self.assertAlmostEqual(m["mean_live"], 2.0)
        self.assertAlmostEqual(m["mean_pop_fraction"], 0.5)
        self.assertEqual(m["frac_steps_at_cap"], 0.0)
        self.assertAlmostEqual(m["births_per_1000_steps"], 200.0)
        self.assertEqual(m["max_generation"], 2)
        self.assertEqual(m["live_agent_steps"], 21)
        # 25% -> 2 steps (round(2.5) == 2), 50% -> 5, 75% -> 8 (round(7.5) == 8), 100% -> 10
        self.assertEqual((m["lineages_at_25"], m["lineages_at_50"], m["lineages_at_75"], m["lineages_at_100"]),
                         (2, 1, 1, 1))
        # lines shorter than 3 generations resolve to their founder, so depth-3 counts equal founder counts here
        self.assertEqual((m["depth3_at_25"], m["depth3_at_50"], m["depth3_at_75"], m["depth3_at_100"]), (2, 1, 1, 1))
        self.assertEqual(m["founders_alive_end"], 0)
        self.assertEqual(m["aged_death_fraction"], 0.0)
        self.assertAlmostEqual(m["offspring_per_agent"], 0.5)
        # completed lives: uids 0, 1, 3 with offspring 1, 0, 0 -> var (ddof=1) = 1/3; N = mean live = 2.0
        self.assertAlmostEqual(m["offspring_var_completed"], 1.0 / 3.0)
        self.assertAlmostEqual(m["ne"], (4 * 2.0 - 2) / (1.0 / 3.0 + 2.0))

    def test_depth3_lineages_on_deep_lineage(self):
        # founder 0 -> 2 -> 3 -> 4 -> 5 (gens 1..4); founder 1 dies early. 4 and 5 alive at the end.
        lineage = {
            0: rec(0, None, 0, 0, 3), 1: rec(1, None, 0, 0, 1), 2: rec(2, 0, 1, 1, 5),
            3: rec(3, 2, 2, 2, 7), 4: rec(4, 3, 3, 3, None), 5: rec(5, 4, 4, 4, None),
        }
        self.assertEqual(ancestor_at_depth(lineage, 5, 3), 2)
        self.assertEqual(ancestor_at_depth(lineage, 4, 3), 0)
        self.assertEqual(ancestor_at_depth(lineage, 2, 3), 0)
        self.assertEqual(lineages_alive_at(lineage, 10), 1)
        self.assertEqual(depth_lineages_at(lineage, 10, 3), 2)  # ancestors {0, 2}
        self.assertEqual(depth_lineages_at(lineage, 10, 1), 2)  # parents {3, 4}

    def test_effective_population_size_needs_two_completed_lives(self):
        lineage = {0: rec(0, None, 0, 0, None), 1: rec(1, 0, 1, 1, 4)}
        self.assertTrue(np.isnan(effective_population_size(lineage, 2.0)["ne"]))

    def test_extinct_run_and_cap(self):
        log = {"lineage": {0: rec(0, None, 0, 0, 1)}, "decisions": [1, 1], "live_after": [1, 0],
               "births": 0, "horizon": 5, "max_population": 1, "num_founders": 1}
        m = compute_metrics(log)
        self.assertEqual(m["extinct"], 1)
        self.assertEqual(m["extinction_step"], 2)
        self.assertEqual(m["survival_steps"], 2)
        self.assertAlmostEqual(m["mean_live"], 0.2)
        self.assertAlmostEqual(m["frac_steps_at_cap"], 0.2)
        self.assertEqual(m["lineages_at_50"], 0)


PARAMS = {"metabolic_cost": 0.02, "food_gain": 0.4, "regen_base": 6, "food_density": 0.3,
          "food_patch_count": 0, "food_patch_boost": 2.0, "food_patch_background_scale": 1.0,
          "birth_threshold": 1.1, "birth_cost": 0.05, "child_endowment": 0.4, "birth_cooldown": 15,
          "child_initial_cooldown": 15, "max_population": 8, "episode_length": 50, "message_cost": 0.005}


class TestCalibrationDeterminism(unittest.TestCase):
    def test_run_job_is_deterministic(self):
        for policy in ("calibration", "random", "homeostatic"):
            a = run_job(("x", PARAMS, policy, 3, 150))
            b = run_job(("x", PARAMS, policy, 3, 150))
            self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_simulation_matches_lineage_runner(self):
        env_config, episodes = build_env_config(PARAMS, 150)
        log = simulate(env_config, episodes, "calibration", 4, horizon=150)
        runner = LineageRunner({"seed": 4, "env": env_config, "policy": {"name": "calibration"},
                                "run": {"episodes": episodes}})
        runner.run()
        strip = lambda lin: {u: {k: v for k, v in r.items() if k != "genome_id"} for u, r in lin.items()}
        self.assertEqual(strip(log["lineage"]), strip(runner.env.lineage))
        self.assertGreater(log["births"], 0)

    def test_short_search_stage_is_deterministic(self):
        outputs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                main(["--stage", "search", "--search-seeds", "0-1", "--horizon", "120", "--n-coarse", "3",
                      "--top-k", "1", "--n-refine-per", "1", "--workers", "1", "--output-dir", tmp])
                outputs.append({name: pd.read_csv(Path(tmp) / name).to_csv(index=False)
                                for name in ("coarse_runs.csv", "refine_runs.csv", "refine_configs.csv")})
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
