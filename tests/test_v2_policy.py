import importlib
import unittest

import numpy as np

from v2_helpers import make_env
from agents.genome import GenomeRegistry, VectorGenomeBackend
from agents.policy import HomeostaticPolicy, LLMLogitPolicy, RandomPolicy
from envs.viability_world import ViabilityWorldMinimal
from train.policies import ScriptedPolicySet


def transformers_available():
    try:
        importlib.import_module("transformers")
        importlib.import_module("torch")
        return True
    except ImportError:
        return False


class TestPolicies(unittest.TestCase):
    def test_random_policy_uniform_over_legal(self):
        masks = np.array([[1, 0, 1, 1], [0, 0, 0, 1]], dtype=float)
        probs = RandomPolicy().action_probs(["a", "b"], masks)
        np.testing.assert_allclose(probs, [[1 / 3, 0, 1 / 3, 1 / 3], [0, 0, 0, 1]])

    def test_homeostatic_mirrors_paper1_scripted_policy(self):
        """Same choice as ScriptedPolicySet.homeostatic_forage whenever the agent is above the
        setpoint, stands on food, or sees food; the no-visible-food fallback is the documented
        in-window deviation and is excluded."""
        policy = HomeostaticPolicy()
        compared = 0
        for seed in range(4):
            base = ViabilityWorldMinimal(seed=seed, grid_size=10, num_agents=4, max_steps=80, food_density=0.15)
            v2 = make_env(seed=seed, grid_size=10, num_agents=4, max_steps=80, food_density=0.15,
                          metabolic_cost=0.03, initial_energy=0.85)
            base.reset(seed=seed)
            done = False
            rng = np.random.RandomState(seed)
            while not done:
                live = v2.live_slots()
                if not live:
                    break
                views = [v2.get_agent_view(s) for s in live]
                probs = policy.action_probs([""] * len(live), v2.get_action_masks()[live], views=views)
                mirror = ScriptedPolicySet.homeostatic_forage(base, np.random.RandomState(0))
                actions = np.full(v2.num_agents, 6)
                for i, slot in enumerate(live):
                    chosen = int(np.argmax(probs[i]))
                    x, y = base.agents[slot].position
                    window = base.food_active[max(0, x - 2):x + 3, max(0, y - 2):y + 3]
                    if base.agents[slot].energy > base.setpoint or window.any():
                        self.assertEqual(chosen, int(mirror[slot]))
                        compared += 1
                    actions[slot] = chosen
                base.step(actions)
                _, _, done, _ = v2.step(actions)
        self.assertGreater(compared, 200)

    def test_homeostatic_smoke_knobs(self):
        env = make_env(births_enabled=True, max_population=5, message_mode="symbol", num_symbols=2)
        env.agents[0].energy = 1.3
        views = [env.get_agent_view(0)]
        masks = env.get_action_masks()[[0]]
        probs = HomeostaticPolicy(reproduce_when_legal=True, signal_prob=0.2).action_probs([""], masks, views)
        self.assertAlmostEqual(probs[0, env.reproduce_action], 0.8)
        self.assertAlmostEqual(probs[0, env.signal_offset], 0.1)
        self.assertAlmostEqual(probs.sum(), 1.0)

    def test_llm_logit_policy_uses_text_only_and_renormalizes(self):
        calls = []

        def fake_logits(prompts):
            calls.append(prompts)
            logits = np.zeros((len(prompts), 50))
            for i, prompt in enumerate(prompts):
                logits[i, 10 + len(prompt) % 3] = 5.0
            return logits

        policy = LLMLogitPolicy(fake_logits, label_token_ids=[10, 11, 12, 13])
        masks = np.array([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=float)
        prompts = ["abc", "abcd"]
        p1 = policy.action_probs(prompts, masks)
        p2 = policy.action_probs(prompts, masks, views=[{"energy": 1e9}, object()])
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(calls, [prompts, prompts])
        self.assertTrue(all(isinstance(p, str) for p in calls[0]))
        self.assertEqual(p1[0, 2], 0.0)
        np.testing.assert_allclose(p1.sum(axis=1), 1.0)
        expected = np.exp([5.0, 0.0, 0.0]) / np.exp([5.0, 0.0, 0.0]).sum()
        np.testing.assert_allclose(p1[0, [0, 1, 3]], expected)

    @unittest.skipIf(transformers_available(), "optional LLM dependencies are installed")
    def test_llm_backend_imports_cleanly_without_optional_deps(self):
        module = importlib.import_module("agents.policy")
        self.assertTrue(hasattr(module, "LLMLogitPolicy"))
        with self.assertRaises(ImportError):
            LLMLogitPolicy.from_pretrained("any-model", action_labels=["N"])


class TestGenome(unittest.TestCase):
    def test_registry_records_parents_and_is_deterministic(self):
        def build():
            reg = GenomeRegistry(VectorGenomeBackend(dim=4, sigma=0.1))
            rng = np.random.RandomState(0)
            f = reg.create_founder(rng)
            c = reg.create_child(f, rng)
            g = reg.create_child(c, rng)
            return reg, f, c, g
        reg, f, c, g = build()
        reg2 = build()[0]
        self.assertEqual((reg.parent_of[f], reg.parent_of[c], reg.parent_of[g]), (None, f, c))
        self.assertEqual(len({f, c, g}), 3)
        for gid in (f, c, g):
            np.testing.assert_array_equal(reg.get(gid), reg2.get(gid))
        self.assertFalse(np.array_equal(reg.get(f), reg.get(c)))
        state = reg.to_dict()
        reg3 = GenomeRegistry(VectorGenomeBackend(dim=4))
        reg3.load_dict(state)
        np.testing.assert_array_equal(reg3.get(g), reg.get(g))

    def test_pluggable_mutate_fn(self):
        reg = GenomeRegistry(VectorGenomeBackend(dim=3), mutate_fn=lambda parent, rng: parent + 1.0)
        rng = np.random.RandomState(1)
        f = reg.create_founder(rng)
        c = reg.create_child(f, rng)
        np.testing.assert_allclose(reg.get(c), reg.get(f) + 1.0)


if __name__ == "__main__":
    unittest.main()
