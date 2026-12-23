"""GPU tests for the LLM policy: backend agreement, adapter lifecycle, smoke run.

Skipped unless CUDA, torch, transformers, peft, safetensors and vllm are all present.
Results are also written to ``runs/llm_gpu/*.json`` for the report.

Agreement tolerance (fixed before any GPU run; do not loosen): the maximum absolute
difference between vLLM and the transformers reference over every legal action
probability must be <= ``PROB_TOL`` = 0.02, with the reference run in the same dtype as
vLLM. The float32 reference difference is reported too, as a secondary number.
"""

import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_support import PROJECT_ROOT  # noqa: F401

PROB_TOL = 0.02
MODEL = os.environ.get("V2_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
VLLM_DTYPE = os.environ.get("V2_VLLM_DTYPE", "bfloat16")
OUT = PROJECT_ROOT / "runs" / "llm_gpu"


def gpu_stack_available():
    try:
        for m in ("torch", "transformers", "peft", "safetensors", "vllm"):
            importlib.import_module(m)
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


GPU = gpu_stack_available()
_STATE = {}


def setUpModule():
    if not GPU:
        return
    from transformers import AutoTokenizer

    from agents.llm_policy import VLLMScorer, select_label_tokens

    tok = AutoTokenizer.from_pretrained(MODEL)
    labels = select_label_tokens(tok, "N E S W F G Z R 0 1 2 3".split(), "auto_space")
    extra = tok.encode(" ", add_special_tokens=False)
    _STATE.update(tok=tok, labels=labels, extra=extra)
    _STATE["vllm"] = VLLMScorer(MODEL, labels.token_ids, extra, max_loras=16, max_lora_rank=8, max_model_len=4096,
                                gpu_memory_utilization=float(os.environ.get("V2_VLLM_GPU_MEM", "0.45")),
                                dtype=VLLM_DTYPE, tokenizer=tok)


def tearDownModule():
    if "vllm" in _STATE:
        _STATE["vllm"].close()


def _prompts(n):
    sys_path = str(PROJECT_ROOT / "analysis")
    import sys

    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from llm_cpu_checks import sample_prompts

    return sample_prompts(str(PROJECT_ROOT / "configs/v2_1_calibrated_baseline.yaml"), n)


@unittest.skipUnless(GPU, "needs CUDA + torch/transformers/peft/safetensors/vllm")
class TestBackendAgreement(unittest.TestCase):
    def test_vllm_matches_transformers(self):
        import torch

        from agents.genome import GenomeRegistry
        from agents.genome_lora import LoRAGenomeBackend
        from agents.llm_policy import TransformersScorer, build_chat_prompt, scores_from_label_logprobs

        tok, labels, extra = _STATE["tok"], _STATE["labels"], _STATE["extra"]
        prompts = _prompts(16)
        ids = [tok.encode(build_chat_prompt(tok, p), add_special_tokens=False) for p, _ in prompts]
        masks = np.stack([m for _, m in prompts]).astype(float)
        with tempfile.TemporaryDirectory() as tmp:
            backend = LoRAGenomeBackend(MODEL, adapter_dir=tmp)
            reg = GenomeRegistry(backend)
            rng = np.random.RandomState(0)
            founders = [reg.create_founder(rng) for _ in range(4)]
            kids = [reg.create_child(founders[0], rng), reg.create_child(founders[1], rng)]
            gids = founders + kids
            live = {g: str(backend.materialize(g, reg.get(g))) for g in gids}
            names = [gids[i % len(gids)] for i in range(len(ids))]
            names[0] = None  # one prompt on the base model
            vl = _STATE["vllm"]
            vl.sync_adapters(live)
            v = vl.score(ids, names)
            result = {"model": MODEL, "vllm_dtype": VLLM_DTYPE, "prob_tol": PROB_TOL, "n_prompts": len(ids)}
            for ref_dtype in (VLLM_DTYPE, "float32"):
                ref = TransformersScorer(MODEL, labels.token_ids, extra, device="cuda", dtype=ref_dtype, tokenizer=tok,
                                         max_batch=8)
                ref.sync_adapters(live)
                r = ref.score(ids, names)
                pv = scores_from_label_logprobs(v.label_logprobs, masks)
                pr = scores_from_label_logprobs(r.label_logprobs, masks)
                result[f"ref_{ref_dtype}"] = {
                    "max_abs_prob_diff": float(np.abs(pv["probs"] - pr["probs"]).max()),
                    "max_abs_label_logprob_diff": float(np.abs(v.label_logprobs - r.label_logprobs).max()),
                    "max_abs_label_mass_diff": float(np.abs(pv["label_mass"] - pr["label_mass"]).max()),
                    "mean_label_mass_vllm": float(pv["label_mass"].mean()),
                    "mean_label_mass_ref": float(pr["label_mass"].mean()),
                }
                del ref
                torch.cuda.empty_cache()
            vl.sync_adapters({})
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "agreement.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        self.assertLessEqual(result[f"ref_{VLLM_DTYPE}"]["max_abs_prob_diff"], PROB_TOL)


@unittest.skipUnless(GPU, "needs CUDA + torch/transformers/peft/safetensors/vllm")
class TestAdapterLifecycle(unittest.TestCase):
    def test_births_and_deaths_without_engine_restart(self):
        """A lineage run with forced turnover: engine adapters always equal live genomes."""
        from agents.llm_policy import VLLMScorer
        from agents.policy import LLMLogitPolicy
        from agents.runner import LineageRunner, load_config

        cfg = load_config(str(PROJECT_ROOT / "configs/v2_2_llm_lora_smoke.yaml"))
        cfg["env"].update({"max_age": 40, "max_steps": 200, "initial_energy": 1.3, "birth_threshold": 0.9})
        vl: VLLMScorer = _STATE["vllm"]
        pol = LLMLogitPolicy(scorer=vl, tokenizer=_STATE["tok"], label_token_ids=_STATE["labels"].token_ids,
                             label_texts=_STATE["labels"].texts, extra_token_ids=_STATE["extra"])
        checks = []
        with tempfile.TemporaryDirectory() as tmp:
            runner = LineageRunner(cfg, policy=pol, output_dir=Path(tmp))
            runner.start()
            added0, removed0 = vl.adapters.added, vl.adapters.removed
            for _ in range(200):
                live_before = {runner.env.lineage[runner.env.uid_of_slot(s)]["genome_id"]
                               for s in runner.env.live_slots()}
                done = runner.step()
                registered = set(vl.adapters.registered)
                engine_ids = vl.registered_engine_ids()
                checks.append({"registered_equals_live": registered == live_before,
                               "registered_in_engine": {vl.lora_int_id(g) for g in registered} <= engine_ids,
                               "n_registered": len(registered), "n_engine": len(engine_ids)})
                if done or not runner.env.live_slots():
                    break
            births = len(runner.env.birth_log)
            deaths = sum(1 for r in runner.env.lineage.values() if r["death_step"] is not None)
        res = {"steps": len(checks), "births": births, "deaths": deaths,
               "adapters_added": vl.adapters.added - added0, "adapters_removed": vl.adapters.removed - removed0,
               "max_engine_adapters": max(c["n_engine"] for c in checks),
               "all_registered_in_engine": all(c["registered_in_engine"] for c in checks),
               "registered_always_equals_live": all(c["registered_equals_live"] for c in checks)}
        vl.sync_adapters({})
        res["engine_adapters_after_release"] = len(vl.registered_engine_ids())
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "lifecycle.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        self.assertTrue(res["all_registered_in_engine"])
        self.assertTrue(res["registered_always_equals_live"])
        self.assertGreater(res["adapters_removed"], 0)
        self.assertLessEqual(res["max_engine_adapters"], 16)
        self.assertEqual(res["engine_adapters_after_release"], 0)


@unittest.skipUnless(GPU, "needs CUDA + torch/transformers/peft/safetensors/vllm")
class TestSmokeRunShort(unittest.TestCase):
    def test_short_smoke_run_writes_pipeline_logs(self):
        from agents.policy import LLMLogitPolicy
        from agents.runner import LineageRunner, load_config

        cfg = load_config(str(PROJECT_ROOT / "configs/v2_2_llm_lora_smoke.yaml"))
        cfg["env"]["max_steps"] = 50
        pol = LLMLogitPolicy(scorer=_STATE["vllm"], tokenizer=_STATE["tok"], label_token_ids=_STATE["labels"].token_ids,
                             label_texts=_STATE["labels"].texts, extra_token_ids=_STATE["extra"])
        with tempfile.TemporaryDirectory() as tmp:
            runner = LineageRunner(cfg, policy=pol, output_dir=Path(tmp))
            runner.run(episodes=1)
            paths = runner.write_logs(Path(tmp))
            self.assertIn("genomes.csv", paths)
            rows = (Path(tmp) / "policy.csv").read_text().splitlines()
            self.assertEqual(len(rows) - 1, len(runner.step_rows))
            self.assertNotEqual(rows[1].split(",")[8], "")  # label_mass logged
        _STATE["vllm"].sync_adapters({})


if __name__ == "__main__":
    unittest.main()
