"""A finished or failed run must stop its vLLM engine process and let Python exit.

A stand-in ``vllm`` package runs a real child process that, like vLLM 0.35's engine, is not a daemon and stops only
from a finalizer or ``engine_core.shutdown``. No GPU or model is needed.

The whole-run tests register Python's exit hooks in an order that makes an engine left running block the exit. That
reproduces the symptom seen on Colab on 2026-12-21 (stuck at exit before vLLM's cleanup ran). It is not known to be
the cause there: vLLM's own imports register the hooks in the safe order.
"""
import contextlib
import io
import multiprocessing
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from test_support import PROJECT_ROOT
from agents.llm_policy import stop_processes

FAKE_VLLM = '''
import multiprocessing, signal, time, weakref

def _engine(stubborn):
    if stubborn:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        time.sleep(60)

def _stop(proc):
    proc.terminate()
    proc.join(5)

class _Core:
    def __init__(self, mode):
        self.mode, self.shutdowns = mode, 0
        self.proc = multiprocessing.get_context("spawn").Process(target=_engine, args=(mode == "stubborn",))
        self.proc.start()
        self._finalizer = weakref.finalize(self, _stop, self.proc)

    def shutdown(self, timeout=None):
        self.shutdowns += 1
        if self.mode == "broken":
            raise RuntimeError("engine is gone")
        if self.mode != "stubborn" and self._finalizer.detach():
            _stop(self.proc)

class LLM:
    mode = "normal"
    def __init__(self, **kwargs):
        self.llm_engine = type("Engine", (), {})()
        self.llm_engine.engine_core = _Core(LLM.mode)

class SamplingParams:
    def __init__(self, **kwargs):
        pass
'''

# A whole lineage run through agents.runner.main with a VLLMScorer, as `python -m agents.runner` does it.
RUN = '''
import weakref
class _X: pass
_x = _X(); weakref.finalize(_x, lambda: None)  # weakref's exit hook first, so multiprocessing's runs before it
import atexit, multiprocessing, sys, threading, time
import numpy as np
from pathlib import Path
import agents.runner as runner
from agents.genome_lora import LoRAGenomeBackend
from agents.llm_policy import ScoreResult, VLLMScorer
from agents.policy import LLMLogitPolicy

class Scorer(VLLMScorer):
    steps = 0
    def sync_adapters(self, live): self.adapters.registered = dict(live)
    def score(self, ids, adapters):
        Scorer.steps += 1
        if "fail" in sys.argv and Scorer.steps == 3:
            raise RuntimeError("scoring failed on purpose")
        n = len(self.label_ids)
        return ScoreResult(label_logprobs=np.full((len(ids), n), -np.log(n)), extra_logprobs=np.zeros((len(ids), 0)))

class Tok:
    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True): return m[-1]["content"]
    def encode(self, text, add_special_tokens=False): return [1]

def build(spec):
    k = len(spec["kwargs"]["action_labels"])
    return LLMLogitPolicy(scorer=Scorer("m", range(k), tokenizer=Tok()), tokenizer=Tok(), label_token_ids=range(k))

def write_adapter(self, path, tensors):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)

if __name__ == "__main__":
    runner.build_policy = build
    LoRAGenomeBackend.write_adapter = write_adapter
    config = runner.load_config("configs/v2_0_symbol_births_memory_smoke.yaml")
    config["env"]["max_steps"] = 10
    config["policy"] = {"name": "llm_logit"}
    config["harness"]["genome"] = {"backend": "lora", "lora_rank": 2, "module_shapes": MODULE_SHAPES}
    runner.load_config = lambda path: config
    if "noclose" in sys.argv:
        runner.LineageRunner.close = lambda self: None
    try:
        runner.main(["--config", "-", "--output-dir", sys.argv[1], "--episodes", "1"])
        if "child" in sys.argv:  # a child process that no scorer knows about
            multiprocessing.get_context("spawn").Process(target=time.sleep, args=(20,)).start()
        if "stuck" in sys.argv:  # something else keeps Python from exiting
            atexit.register(threading.Event().wait)
    finally:
        runner.finish_process(3.0)
'''


class TestEngineShutdown(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        (self.tmp / "vllm" / "lora").mkdir(parents=True)
        (self.tmp / "vllm" / "__init__.py").write_text(FAKE_VLLM)
        (self.tmp / "vllm" / "lora" / "__init__.py").write_text("")
        (self.tmp / "vllm" / "lora" / "request.py").write_text("class LoRARequest: pass\n")

    # -- one scorer in this process
    def scorer(self, mode):
        from agents.llm_policy import VLLMScorer

        saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "vllm"}
        for k in saved:
            del sys.modules[k]
        sys.path.insert(0, str(self.tmp))

        def restore():
            sys.path.remove(str(self.tmp))
            for k in [k for k in sys.modules if k.split(".")[0] == "vllm"]:
                del sys.modules[k]
            sys.modules.update(saved)
        self.addCleanup(restore)
        import vllm

        with mock.patch.object(vllm.LLM, "mode", mode):
            scorer = VLLMScorer("m", [1, 2], tokenizer=object())
        proc = scorer.llm.llm_engine.engine_core.proc
        self.addCleanup(lambda: proc.is_alive() and proc.kill())
        self.assertTrue(proc.is_alive())
        self.assertEqual(scorer._engine_procs, [proc])
        return scorer, proc

    def close(self, scorer):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            scorer.close()
        return err.getvalue()

    def test_close_stops_the_engine_once(self):
        scorer, proc = self.scorer("normal")
        self.assertEqual(self.close(scorer), "")
        self.assertFalse(proc.is_alive())
        self.assertEqual(self.close(scorer), "")
        self.assertEqual(scorer.llm.llm_engine.engine_core.shutdowns, 1)

    def test_close_kills_an_engine_that_outlives_shutdown(self):
        scorer, proc = self.scorer("stubborn")
        time.sleep(1.0)  # let the child start ignoring SIGTERM
        with mock.patch("agents.llm_policy.stop_processes", lambda procs: stop_processes(procs, timeout=0.5)):
            self.assertIn("outlived shutdown", self.close(scorer))
        self.assertFalse(proc.is_alive())

    def test_close_does_not_raise_when_shutdown_fails(self):
        scorer, proc = self.scorer("broken")
        self.assertIn("engine is gone", self.close(scorer))
        self.assertFalse(proc.is_alive())

    def test_stop_processes_leaves_finished_ones_alone(self):
        p = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(0,))
        p.start()
        p.join()
        self.assertEqual(stop_processes([p]), [])

    # -- a whole run in its own Python process
    def run_lineage(self, *flags, timeout=60):
        script = self.tmp / "run.py"
        sys.path.insert(0, str(PROJECT_ROOT / "tests"))
        from test_v2_llm_cpu import TINY_SHAPES

        script.write_text(textwrap.dedent(RUN).replace("MODULE_SHAPES", repr(TINY_SHAPES)))
        out = self.tmp / "out"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(self.tmp), str(PROJECT_ROOT)]))
        r = subprocess.run([sys.executable, str(script), str(out), *flags], cwd=PROJECT_ROOT, env=env, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return r, out

    def test_finished_run_exits_and_keeps_its_results(self):
        r, out = self.run_lineage()
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertTrue((out / "run_summary.json").is_file())
        self.assertNotIn("WARNING", r.stdout)

    def test_run_stuck_for_another_reason_stops_itself_and_says_where(self):
        start = time.monotonic()
        r, out = self.run_lineage("stuck")
        self.assertLess(time.monotonic() - start, 18)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertTrue((out / "run_summary.json").is_file())
        self.assertIn("Timeout", r.stdout)
        self.assertIn("most recent call first", r.stdout)

    def test_leftover_child_does_not_hold_up_the_exit(self):
        start = time.monotonic()
        r, _ = self.run_lineage("child")
        self.assertLess(time.monotonic() - start, 18)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("stopped 1 child process(es) still running", r.stdout)

    def test_failed_run_exits_with_its_error(self):
        r, out = self.run_lineage("fail")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("scoring failed on purpose", r.stdout)
        self.assertFalse((out / "run_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
