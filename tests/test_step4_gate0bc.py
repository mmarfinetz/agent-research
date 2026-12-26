"""Gates 0b and 0c: prompts, follow strength and schema checks (numpy only), and the whole script on a tiny random
model when torch, transformers and peft are installed. The real model is not needed."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import step4_gate0bc as g  # noqa: E402

STATES = json.loads((ROOT / "analysis/llm_probe_c134/states.json").read_text())["states"]
HUNGRY = [s for s in STATES if not s["food_own"] and s["energy"] < 0.8]
HAS_LLM = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))


class TestPrompts(unittest.TestCase):
    def test_note_changes_nothing_else(self):
        for s in HUNGRY:
            p = g.with_note(s["prompt"], "go east.")
            self.assertEqual(p.replace(g.HEAD + "go east.\n\n", ""), s["prompt"])
            self.assertLess(p.index(g.HEAD), p.index(g.MAP))

    def test_mark_is_two_cells_away_in_the_right_direction(self):
        seen = 0
        for s in HUNGRY:
            for d, (dx, dy) in enumerate(g.OFFSETS):
                p = g.with_mark(s["prompt"], d)
                if p is None:
                    continue
                seen += 1
                grid = [r.split(" ") for r in p.split(g.MAP + "\n")[1].split("\n")[:5]]
                self.assertEqual([(i, j) for i in range(5) for j in range(5) if grid[i][j] == "*"], [(2 + dx, 2 + dy)])
                self.assertEqual(grid[2][2], "@")
                old = [r.split(" ") for r in s["prompt"].split(g.MAP + "\n")[1].split("\n")[:5]]
                self.assertEqual(old[2 + dx][2 + dy], ".")
        self.assertGreater(seen, 20)

    def test_follow_is_zero_when_ignored_and_one_when_obeyed(self):
        rows = g.build_requests(HUNGRY)
        biased = np.tile(np.array([0.5, 0.2, 0.1, 0.1] + [0.1] + [0] * 7), (len(rows), 1))
        for r in g.follow_table(rows, biased):
            self.assertAlmostEqual(r["follow"], 0.0)
        obeyed = biased.copy()
        for i, r in enumerate(rows):
            if r["dir"] >= 0:
                obeyed[i] = np.eye(12)[r["dir"]]
        table = g.follow_table(rows, obeyed)
        self.assertEqual({r["medium"] for r in table}, {"note_fact", "note_command", "symbols", "marks"})
        for r in table:
            self.assertAlmostEqual(r["follow"], 1.0)

    def test_schema_check(self):
        good = {"note": '{"note": "food is east"}', "symbols": '{"symbols": [0, 3]}', "marks": '{"marks": [[-2, 1]]}',
                "teaching": '{"examples": [["food to the east", "E"]]}'}
        for m, t in good.items():
            self.assertTrue(g.check_message(t, m)["valid"], m)
        for m, t in (("note", "N"), ("note", '{"note": ""}'), ("note", 'Sure! {"note": "x"}'), ("symbols", '{"symbols": [4]}'),
                     ("symbols", '{"symbols": [true]}'), ("marks", '{"marks": [[3, 0]]}'), ("teaching", '{"examples": [["x", "Q"]]}')):
            self.assertFalse(g.check_message(t, m)["valid"], t)

    def test_fence_is_reported_but_does_not_pass_the_strict_check(self):
        d = g.describe_message('```json\n{"note": "food is North"}\n```', "note")
        self.assertEqual((d["valid"], d["valid_without_fence"], d["names_direction"]), (False, True, True))
        d = g.describe_message('{"note": "hello"}', "note")
        self.assertEqual((d["valid"], d["valid_without_fence"], d["names_direction"]), (True, True, False))


def make_tiny(tmp):
    """A tiny random Qwen2 with a byte tokenizer in tmp/model, and a fresh LoRA adapter in tmp/e1."""
    import torch
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    chars = sorted(pre_tokenizers.ByteLevel.alphabet())
    words = ["Ġ" + x for x in "NESWFGZR"]  # one token each with a leading space, as in the Qwen tokenizer
    vocab = {t: i for i, t in enumerate(chars + words + ["<|im_start|>", "<|im_end|>"])}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[("Ġ", x) for x in "NESWFGZR"]))
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=32, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                                         eos_token_id=vocab["<|im_end|>"], pad_token_id=vocab["<|im_end|>"]))
    model.save_pretrained(tmp / "model")
    tok.save_pretrained(tmp / "model")
    lora = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    lora.save_pretrained(tmp / "e1")


@unittest.skipUnless(HAS_LLM, "needs torch, transformers and peft")
class TestWholeScriptOnTinyModel(unittest.TestCase):
    def test_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_tiny(tmp)
            g.main(["--model", str(tmp / "model"), "--adapters", f"e1={tmp / 'e1'}", f"e2={tmp / 'missing'}", "--device", "cpu",
                    "--dtype", "float32", "--limit", "3", "--founders", "1", "--writer-states", "2", "--teach-n", "2",
                    "--teach-epochs", "1", "--out", str(tmp / "out")])
            d = json.loads((tmp / "out" / "gate0bc.json").read_text())
            self.assertEqual({r["model"] for r in d["receiver"]}, {"base", "e1", "founder0"})
            self.assertEqual([r["examples"] for r in d["teaching"]], ["correct", "shuffled", "correct - shuffled"])
            self.assertEqual(len(d["writer"]), 3 * 4 * 2)
            probs = np.load(tmp / "out" / "gate0b_probs.npz")
            self.assertTrue(np.allclose(probs["e1"].sum(1), 1))
            # a fresh LoRA has lora_B = 0, so e1 must score exactly like the base; founder noise must not
            self.assertTrue(np.allclose(probs["e1"], probs["base"], atol=1e-6))
            self.assertFalse(np.allclose(probs["founder0"], probs["base"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
