"""CPU tests for the LoRA genome backend and the LLM policy plumbing.

Need numpy only, except where noted: adapter-file tests need ``safetensors``; the real
tokenizer test needs ``transformers`` and a cached or downloadable Qwen2.5 tokenizer.
"""

import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401
from agents.genome import GenomeRegistry
from agents.genome_lora import (
    LoRAGenomeBackend, genome_log_rows, l2_norm, module_shapes_from_config, tensor_keys,
)
from agents.llm_policy import (
    HiddenStateWriter, ScoreResult, scores_from_label_logprobs, select_label_tokens, strip_trailing_prefix,
)
from agents.policy import LLMLogitPolicy

# Qwen2.5-1.5B-Instruct config.json fields (copied from the hub config; no download needed).
QWEN15_CONFIG = {"hidden_size": 1536, "num_attention_heads": 12, "num_key_value_heads": 2,
                 "num_hidden_layers": 28, "intermediate_size": 8960}
TINY_SHAPES = {"model.layers.0.self_attn.q_proj": (16, 12), "model.layers.0.self_attn.v_proj": (4, 12),
               "model.layers.1.self_attn.q_proj": (16, 12), "model.layers.1.self_attn.v_proj": (4, 12)}


def has(module):
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


def tiny_backend(**kw):
    kw.setdefault("module_shapes", TINY_SHAPES)
    kw.setdefault("lora_rank", 2)
    return LoRAGenomeBackend(base_model="tiny", **kw)


class TestLoRAGenome(unittest.TestCase):
    def test_qwen_shapes(self):
        shapes = module_shapes_from_config(QWEN15_CONFIG, ["q_proj", "v_proj"])
        self.assertEqual(len(shapes), 56)
        self.assertEqual(shapes["model.layers.0.self_attn.q_proj"], (1536, 1536))
        self.assertEqual(shapes["model.layers.27.self_attn.v_proj"], (256, 1536))
        keys = tensor_keys(shapes, 8)
        self.assertEqual(keys[0], ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", (8, 1536)))
        self.assertEqual(keys[1], ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", (1536, 8)))
        self.assertEqual(sum(int(np.prod(s)) for _, s in keys), 1089536)

    def test_seed_chain_replay_is_exact(self):
        backend = LoRAGenomeBackend(model_config=QWEN15_CONFIG, founder_sigma=0.02, mutation_sigma=0.002)
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(7)
        gid = reg.create_founder(rng)
        for _ in range(4):
            gid = reg.create_child(gid, rng)
        chain = reg.get(gid)["seed_chain"]
        self.assertEqual(len(chain), 5)
        cached = backend.tensors(chain)  # built incrementally through the LRU cache
        fresh = LoRAGenomeBackend(model_config=QWEN15_CONFIG, founder_sigma=0.02, mutation_sigma=0.002).replay(chain)
        self.assertEqual(list(cached), list(fresh))
        for key in cached:
            self.assertEqual(cached[key].dtype, np.float32)
            np.testing.assert_array_equal(cached[key], fresh[key])

    def test_registry_is_deterministic_and_json_roundtrips(self):
        def build():
            reg = GenomeRegistry(tiny_backend())
            rng = np.random.RandomState(3)
            f = reg.create_founder(rng)
            reg.create_child(reg.create_child(f, rng), rng)
            return reg
        a, b = build(), build()
        self.assertEqual(json.dumps(a.to_dict(), sort_keys=True), json.dumps(b.to_dict(), sort_keys=True))
        c = GenomeRegistry(tiny_backend())
        c.load_dict(json.loads(json.dumps(a.to_dict())))
        self.assertEqual(c.to_dict(), a.to_dict())
        rows = list(genome_log_rows(a))
        self.assertEqual([r["generation"] for r in rows], [0, 1, 2])
        self.assertEqual(rows[2]["parent_genome_id"], rows[1]["genome_id"])
        self.assertEqual(rows[2]["seed_chain"].split(";")[:2], rows[1]["seed_chain"].split(";"))

    def test_parent_child_distance_scale(self):
        sigma = 0.002
        backend = LoRAGenomeBackend(model_config=QWEN15_CONFIG, founder_sigma=0.02, mutation_sigma=sigma)
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(11)
        f = reg.create_founder(rng)
        kids = [reg.create_child(f, rng) for _ in range(3)]
        expected = sigma * np.sqrt(backend.num_params)  # ||N(0, s^2 I_n)|| concentrates at s*sqrt(n)
        for k in kids:
            d = reg.get(k)["dist_to_parent"]
            self.assertLess(abs(d / expected - 1.0), 0.01, (d, expected))
            self.assertAlmostEqual(reg.get(k)["dist_to_founder"], d, places=9)
        g = reg.create_child(kids[0], rng)
        # two independent mutations from the founder: distance ~ s*sqrt(2n)
        self.assertLess(abs(reg.get(g)["dist_to_founder"] / (expected * np.sqrt(2)) - 1.0), 0.01)

    def test_founders_differ_from_each_other_and_from_base(self):
        backend = LoRAGenomeBackend(model_config=QWEN15_CONFIG, founder_sigma=0.02, mutation_sigma=0.002)
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(5)
        a, b = reg.create_founder(rng), reg.create_founder(rng)
        ta, tb = backend.tensors(reg.get(a)["seed_chain"]), backend.tensors(reg.get(b)["seed_chain"])
        self.assertNotEqual(reg.get(a)["seed_chain"], reg.get(b)["seed_chain"])
        self.assertGreater(min(float(np.abs(ta[k] - tb[k]).max()) for k in ta), 0.0)
        # The base model corresponds to a zero weight delta. Both LoRA factors are non-zero,
        # so every module's delta B @ A is non-zero (standard LoRA init would give B = 0).
        for key in ta:
            if key.endswith("lora_A.weight"):
                bkey = key.replace("lora_A", "lora_B")
                self.assertGreater(float(np.abs(ta[bkey] @ ta[key]).max()), 0.0)
        self.assertLess(abs(l2_norm(ta) / (0.02 * np.sqrt(backend.num_params)) - 1.0), 0.01)

    def test_lru_cache_is_bounded_and_reuses_parents(self):
        backend = tiny_backend(cache_size=2)
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(0)
        f = reg.create_founder(rng)
        c = reg.create_child(f, rng)
        self.assertLessEqual(len(backend._cache), 2)
        hits = backend.cache_hits
        backend.tensors(reg.get(c)["seed_chain"])
        self.assertEqual(backend.cache_hits, hits + 1)
        for _ in range(5):
            reg.create_founder(rng)
        self.assertLessEqual(len(backend._cache), 2)

    def test_mutation_sigma_zero_child_equals_parent(self):
        backend = tiny_backend(mutation_sigma=0.0)
        reg = GenomeRegistry(backend)
        rng = np.random.RandomState(0)
        f = reg.create_founder(rng)
        c = reg.create_child(f, rng)
        self.assertEqual(reg.get(c)["dist_to_parent"], 0.0)

    @unittest.skipUnless(has("safetensors"), "safetensors not installed")
    def test_founder_base_is_the_founder_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = tiny_backend(founder_sigma=0.05)
            rng = np.random.RandomState(9)
            base = {k: rng.randn(*shape).astype(np.float32) for k, shape in plain.keys}
            plain.write_adapter(Path(tmp) / "bc", base)
            wb = tiny_backend(founder_sigma=0.05, founder_base=str(Path(tmp) / "bc"))
            self.assertEqual(len(wb.founder_base_sha256), 64)
            for seed in (1, 2):
                noise = plain.replay([seed])
                got = wb.replay([seed])
                for k in base:
                    np.testing.assert_allclose(got[k], base[k] + noise[k], rtol=0, atol=1e-6)
            child = wb.replay([1, 7])
            expect = wb._apply_mutation(wb.replay([1]), 7)
            for k in base:
                np.testing.assert_array_equal(child[k], expect[k])
            zero = tiny_backend(founder_sigma=0.0, founder_base=str(Path(tmp) / "bc"))
            for k in base:
                np.testing.assert_array_equal(zero.replay([3])[k], base[k])
            reg = GenomeRegistry(wb)
            g = reg.create_founder(np.random.RandomState(0))
            self.assertEqual(reg.get(g)["founder_base_sha256"], wb.founder_base_sha256)
            self.assertGreater(reg.get(g)["dist_to_founder_base"], 0)
            with self.assertRaises(ValueError):
                tiny_backend(lora_rank=4, founder_base=str(Path(tmp) / "bc"))

    @unittest.skipUnless(has("safetensors"), "safetensors not installed")
    def test_materialize_and_release(self):
        from safetensors.numpy import load_file

        with tempfile.TemporaryDirectory() as tmp:
            backend = tiny_backend(adapter_dir=tmp)
            reg = GenomeRegistry(backend)
            gid = reg.create_founder(np.random.RandomState(0))
            path = backend.materialize(gid, reg.get(gid))
            cfg = json.loads((path / "adapter_config.json").read_text())
            self.assertEqual((cfg["peft_type"], cfg["r"], cfg["target_modules"]), ("LORA", 2, ["q_proj", "v_proj"]))
            loaded = load_file(str(path / "adapter_model.safetensors"))
            expect = backend.replay(reg.get(gid)["seed_chain"])
            for key in expect:
                np.testing.assert_array_equal(loaded[key], expect[key])
            backend.release(gid)
            self.assertFalse(path.exists())


class TestScoring(unittest.TestCase):
    def test_masking_renormalization_and_mass(self):
        lp = np.log(np.array([[0.4, 0.2, 0.1, 0.05], [0.25, 0.25, 0.25, 0.2]]))
        masks = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=float)
        out = scores_from_label_logprobs(lp, masks)
        np.testing.assert_allclose(out["probs"][0], [0.4 / 0.55, 0, 0.1 / 0.55, 0.05 / 0.55])
        np.testing.assert_allclose(out["probs"][1], [0, 0.5, 0.5, 0])
        np.testing.assert_allclose(out["label_mass"], [0.75, 0.95])
        np.testing.assert_allclose(out["legal_mass"], [0.55, 0.5])
        np.testing.assert_allclose(out["entropy"][1], np.log(2))
        p = out["probs"][0][[0, 2, 3]]
        np.testing.assert_allclose(out["entropy"][0], -(p * np.log(p)).sum())

    def test_low_mass_is_reported_not_hidden(self):
        lp = np.log(np.array([[1e-4, 1e-4]]))
        out = scores_from_label_logprobs(lp, np.ones((1, 2)))
        np.testing.assert_allclose(out["probs"], [[0.5, 0.5]])
        np.testing.assert_allclose(out["label_mass"], [2e-4])

    def test_temperature_and_errors(self):
        lp = np.log(np.array([[0.6, 0.3, 0.1]]))
        hot = scores_from_label_logprobs(lp, np.ones((1, 3)), temperature=2.0)["probs"][0]
        w = np.sqrt([0.6, 0.3, 0.1])
        np.testing.assert_allclose(hot, w / w.sum())
        with self.assertRaises(ValueError):
            scores_from_label_logprobs(lp, np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            scores_from_label_logprobs(lp, np.ones((1, 2)))
        with self.assertRaises(ValueError):
            scores_from_label_logprobs(lp, np.ones((1, 3)), temperature=0.0)

    def test_label_selection_with_fake_tokenizer(self):
        class Tok:
            vocab = {" N": 1, " E": 2, "N": 3, "E": 4, "0": 5, " ": 6}

            def encode(self, text, add_special_tokens=False):
                if text in self.vocab:
                    return [self.vocab[text]]
                return [self.vocab[c] for c in text]

        lt = select_label_tokens(Tok(), ["N", "E", "0"], "auto_space")
        self.assertEqual(lt.texts, [" N", " E", "0"])
        self.assertEqual(lt.token_ids, [1, 2, 5])
        self.assertEqual(select_label_tokens(Tok(), ["N", "0"], "no_space").token_ids, [3, 5])
        with self.assertRaises(ValueError):
            select_label_tokens(Tok(), ["N", "0"], "space")
        Tok.vocab["E"] = 3
        with self.assertRaises(ValueError):
            select_label_tokens(Tok(), ["N", "E"], "no_space")

    def test_strip_trailing_prefix(self):
        self.assertEqual(strip_trailing_prefix("obs\nReply.\nAction:"), "obs\nReply.")
        self.assertEqual(strip_trailing_prefix("obs"), "obs")


@unittest.skipUnless(has("transformers"), "transformers not installed")
class TestRealTokenizer(unittest.TestCase):
    def test_qwen_action_labels_are_distinct_single_tokens(self):
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(os.environ.get("V2_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
        except Exception as exc:  # noqa: BLE001 - offline / no cache
            self.skipTest(f"tokenizer not available: {exc}")
        labels = "N E S W F G Z R 0 1 2 3".split()
        lt = select_label_tokens(tok, labels, "auto_space")
        self.assertEqual(len(set(lt.token_ids)), len(labels))
        for text, tid in zip(lt.texts, lt.token_ids):
            self.assertEqual(tok.encode(text, add_special_tokens=False), [tid])
        from agents.llm_policy import build_chat_prompt

        prompt = build_chat_prompt(tok, "obs\nAction:")
        self.assertTrue(prompt.endswith("<|im_start|>assistant\nAction:"))
        self.assertEqual(prompt.count("Action:"), 1)


class FakeScorer:
    """Records adapter registration like a backend would, returns fixed log-probs."""

    def __init__(self, k, cap=None, favour=None):
        from agents.llm_policy import _AdapterSync

        self.k = k
        self.favour = favour
        self.cap = cap
        self.adapters = _AdapterSync()
        self.max_registered = 0
        self.calls = []

    def sync_adapters(self, live):
        new, dead = self.adapters.sync(live)
        for g in dead:
            del self.adapters.registered[g]
            self.adapters.removed += 1
        for g in new:
            assert Path(live[g]).exists(), live[g]
            self.adapters.registered[g] = live[g]
            self.adapters.added += 1
        self.max_registered = max(self.max_registered, len(self.adapters.registered))
        if self.cap is not None:
            assert len(self.adapters.registered) <= self.cap

    def score(self, token_ids, adapters):
        self.calls.append(list(adapters))
        assert set(a for a in adapters if a) == set(self.adapters.registered)
        p = np.full(self.k, 0.5 / self.k)
        if self.favour is not None:
            p[self.favour] = 0.5
        lp = np.log(np.tile(p, (len(token_ids), 1)))
        return ScoreResult(label_logprobs=lp, extra_logprobs=np.zeros((len(token_ids), 0)))


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<u>" + messages[-1]["content"] + "</u><a>"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 for c in text]


class TestPolicyWithScorer(unittest.TestCase):
    def test_views_ignored_and_genome_sync(self):
        released = []
        with tempfile.TemporaryDirectory() as tmp:
            scorer = FakeScorer(3)
            pol = LLMLogitPolicy(scorer=scorer, tokenizer=FakeTok(), label_token_ids=[1, 2, 3])
            self.assertTrue(pol.uses_genomes)

            def path_fn(gid):
                p = Path(tmp) / gid
                p.mkdir(exist_ok=True)
                return p
            pol.attach_genome_source(path_fn, released.append)
            masks = np.array([[1, 1, 0], [1, 1, 1]], dtype=float)
            p1 = pol.action_probs(["a", "b"], masks, genome_ids=["g1", "g2"])
            p2 = pol.action_probs(["a", "b"], masks, views=[{"x": 1}, object()], genome_ids=["g1", "g3"])
            np.testing.assert_array_equal(p1, p2)
            self.assertEqual(released, ["g2"])
            self.assertEqual(set(scorer.adapters.registered), {"g1", "g3"})
            np.testing.assert_allclose(pol.last_diagnostics["label_mass"], [0.5, 0.5])
            np.testing.assert_allclose(p1[0], [0.5, 0.5, 0.0])

    def test_genome_ids_need_a_source(self):
        pol = LLMLogitPolicy(scorer=FakeScorer(2), tokenizer=FakeTok(), label_token_ids=[1, 2])
        with self.assertRaises(RuntimeError):
            pol.action_probs(["a"], np.ones((1, 2)), genome_ids=["g0"])
        self.assertEqual(pol.action_probs(["a"], np.ones((1, 2))).shape, (1, 2))

    def test_exactly_one_of_logits_fn_or_scorer(self):
        with self.assertRaises(ValueError):
            LLMLogitPolicy()
        with self.assertRaises(ValueError):
            LLMLogitPolicy(lambda p: np.zeros((len(p), 3)), [0, 1], scorer=FakeScorer(2))


@unittest.skipUnless(has("safetensors"), "safetensors not installed")
class TestRunnerWithLoRAGenomes(unittest.TestCase):
    def test_lineage_run_registers_and_releases_adapters(self):
        """Many births and deaths: live adapters always equal live genomes, dead ones are released."""
        from agents.runner import LineageRunner, load_config

        cfg = load_config(str(PROJECT_ROOT / "configs/v2_0_symbol_births_memory_smoke.yaml"))
        # Generous energy so a reproduce-favouring fake policy gives many births; max_age forces deaths.
        cfg["env"].update({"max_age": 25, "initial_energy": 1.4, "birth_threshold": 0.5, "child_endowment": 0.6,
                           "metabolic_cost": 0.01, "birth_cooldown": 2, "child_initial_cooldown": 2})
        cfg["harness"]["genome"] = {"backend": "lora", "module_shapes": TINY_SHAPES, "lora_rank": 2}
        with tempfile.TemporaryDirectory() as tmp:
            labels = [row["label"] for row in __import__("envs.viability_world_v2", fromlist=["x"]).ViabilityWorldV2(
                **cfg["env"]).action_table]
            cap = int(cfg["env"]["max_population"])
            scorer = FakeScorer(len(labels), cap=cap, favour=labels.index("R"))
            pol = LLMLogitPolicy(scorer=scorer, tokenizer=FakeTok(), label_token_ids=list(range(len(labels))))
            runner = LineageRunner(cfg, policy=pol, output_dir=Path(tmp))
            summary = runner.run(episodes=2)
            paths = runner.write_logs(Path(tmp))
            self.assertGreater(summary["births"], 3)
            dead = [u for u, r in runner.env.lineage.items() if r["death_step"] is not None]
            self.assertGreater(len(dead), 3)
            self.assertLessEqual(scorer.max_registered, cap)
            live_g = {runner.env.lineage[runner.env.uid_of_slot(s)]["genome_id"] for s in runner.env.live_slots()}
            # adapters on disk: only genomes still registered (dead ones were released)
            on_disk = {p.name for p in (Path(tmp) / "adapters").iterdir()}
            self.assertTrue(on_disk <= set(scorer.adapters.registered) | live_g)
            self.assertEqual(scorer.adapters.removed + len(scorer.adapters.registered), scorer.adapters.added)
            rows = (Path(tmp) / "genomes.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows) - 1, len(runner.env.lineage))
            self.assertIn("policy.csv", paths)
            prow = (Path(tmp) / "policy.csv").read_text().splitlines()
            self.assertEqual(len(prow) - 1, len(runner.step_rows))


class TestHiddenStateWriter(unittest.TestCase):
    def test_writes_keyed_compressed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = HiddenStateWriter(Path(tmp), "run0", [3, 7])
            h = np.random.RandomState(0).randn(2, 2, 16).astype(np.float32)
            path = w.write(12, [5, 9], ["g1", None], h)
            self.assertEqual(path.name, "step_0000012.npz")
            data = np.load(path)
            np.testing.assert_array_equal(data["uids"], [5, 9])
            np.testing.assert_array_equal(data["layers"], [3, 7])
            np.testing.assert_allclose(data["hidden"], h.astype(np.float16))
            self.assertEqual(list(data["genome_ids"]), ["g1", ""])
            self.assertEqual(list(data["convention"]), ["pre_final_norm_residual"] * 2)
            self.assertGreater(w.bytes_per_agent_step(), 0)

    @unittest.skipUnless(has("torch") and has("transformers") and has("peft"), "torch/transformers/peft not installed")
    def test_every_captured_layer_is_pre_final_norm(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from agents.llm_policy import TransformersScorer

        class Tok:
            pad_token_id = 0

        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            Qwen2ForCausalLM(cfg).save_pretrained(tmp)
            sc = TransformersScorer(tmp, [1, 2, 3], [], capture_layers=[0, 2, 3], tokenizer=Tok(), max_batch=2)
            ids = [[5, 6, 7, 8], [9, 10, 11]]
            res = sc.score(ids, [None, None])
            inner = sc.model.base_model.model
            for i, row in enumerate(ids):
                with torch.no_grad():
                    out = inner(input_ids=torch.tensor([row]), output_hidden_states=True)
                hs = out.hidden_states
                np.testing.assert_allclose(res.hidden[i, 0], hs[0][0, -1].numpy(), atol=1e-5)
                np.testing.assert_allclose(res.hidden[i, 1], hs[2][0, -1].numpy(), atol=1e-5)
                # Layer 3 (the last) is the final norm's input: norm(it) is HF's hidden_states[-1].
                last = torch.tensor(res.hidden[i, 2])
                np.testing.assert_allclose(inner.model.norm(last).detach().numpy(), hs[-1][0, -1].numpy(), atol=1e-5)
                self.assertGreater(float((last - hs[-1][0, -1]).abs().max()), 1e-3)


@unittest.skipUnless(has("torch") and has("transformers") and has("peft"), "torch/transformers/peft not installed")
class TestBCTrainCode(unittest.TestCase):
    """Code-path check of analysis/llm_bc_train.py on a tiny random model (2 optimiser steps; not BC training)."""

    def test_loop_reduces_loss_on_repeated_examples_and_eval_runs(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from analysis.llm_bc_train import evaluate, train_loop

        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        torch.manual_seed(0)
        model = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                                                 lora_dropout=0.0, task_type="CAUSAL_LM"))
        mask = np.ones(12)
        labels = list(range(20, 32))
        rows = [([5, 6, 7, 8], labels[4], mask, "forage_on_food"), ([9, 10, 11], labels[0], mask, "move_toward_food")]
        before = evaluate(model, rows, labels, 0, "cpu", 2)
        hist = train_loop(model, rows * 4, 0, "cpu", lr=5e-2, batch=4, micro=2, epochs=1, seed=0, log_every=0)
        after = evaluate(model, rows, labels, 0, "cpu", 2)
        self.assertEqual(len(hist), 2)
        self.assertLess(after["cross_entropy"], before["cross_entropy"])
        self.assertEqual(set(after["accuracy_by_category"]), {"forage_on_food", "move_toward_food"})

    def test_refuses_cpu_without_flag(self):
        from analysis.llm_bc_train import main

        with self.assertRaises(SystemExit):
            main(["--device", "cpu"])


class TestRenderOrder(unittest.TestCase):
    def test_memory_first_reorders_sections_only(self):
        from agents.render import render_prompt
        from v2_helpers import make_env

        env = make_env(message_mode="symbol", num_symbols=2)
        view = env.get_agent_view(0)
        mem = [{"episode": 0, "step": 0, "view": {}, "food_here": False, "action": "Z",
                "energy_before": 0.8, "energy_after": 0.8, "heard": []}]
        a = render_prompt(view, mem, {})
        b = render_prompt(view, mem, {"section_order": "memory_first"})
        self.assertEqual(sorted(a.splitlines()), sorted(b.splitlines()))
        self.assertLess(b.index("Recent memory"), b.index("Map (north"))
        self.assertGreater(a.index("Recent memory"), a.index("Map (north"))
        with self.assertRaises(ValueError):
            render_prompt(view, mem, {"section_order": "bogus"})


if __name__ == "__main__":
    unittest.main()
