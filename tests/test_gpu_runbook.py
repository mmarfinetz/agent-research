"""scripts/gpu_runbook.sh: what reaches Google Drive, and when.

Runs the real script in a temporary folder. A stand-in ``python`` replaces the lineage runner and the scorer, so
no GPU, model or Drive is needed.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_support import PROJECT_ROOT

TOOLS = "bash basename cat cp date dirname git head id ls mkdir ps rm sleep tar tee wc".split()

# Stand-in for $VENV/bin/python. FAKE_CRASH, FAKE_STUCK and FAKE_DROP name the lineage at which the run fails, at
# which it fails after writing its results, or at which the whole runtime disappears (SIGKILL to the runbook, so its
# exit trap cannot run).
FAKE_PYTHON = '''\
#!{python}
import json, os, pathlib, signal, sys
args = sys.argv[1:]
if args[:1] == ["-c"]:
    sys.argv = ["-c"] + args[2:]
    exec(args[1])
    sys.exit(0)
if args[:2] == ["-m", "agents.runner"]:
    out = pathlib.Path(json.load(open(args[args.index("--config") + 1]))["output_dir"])
    (out / "adapters" / "g000001").mkdir(parents=True)
    (out / "adapters" / "g000001" / "adapter_model.safetensors").write_bytes(b"x" * 1000)
    if os.environ.get("FAKE_CRASH") == out.name:
        sys.exit("lineage failed")
    if os.environ.get("FAKE_DROP") == out.name:
        os.kill(int(open(os.environ["RUNBOOK_PID_FILE"]).read()), signal.SIGKILL)
        sys.exit(1)
    (out / "genomes.csv").write_text("genome_id,seed_chain\\n")
    (out / "run_summary.json").write_text("{{}}")
    print("ran", out.name)
    if os.environ.get("FAKE_STUCK") == out.name:
        sys.exit("Timeout! stopped while exiting")
elif args[0] == "analysis/llm_heredity_tv.py":
    run = pathlib.Path(args[args.index("--runs") + 1])
    if os.environ.get("FAKE_CRASH") == "score:" + run.name:
        sys.exit("scoring failed")
    (run / "genome_probs.npz").write_bytes(b"p")
    (run / "genome_scoring.json").write_text("{{}}")
    print("scored", run.name)
    if os.environ.get("FAKE_STUCK") == "score:" + run.name:
        sys.exit("Timeout! stopped while exiting")
else:
    sys.exit("unexpected call: " + " ".join(args))
'''


@unittest.skipUnless(shutil.which("bash") and os.access("/usr/bin/time", os.X_OK), "needs bash and GNU time")
class TestRunbookDriveCopies(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "repo"
        self.drive = Path(self._tmp.name) / "drive" / "runs_root"
        (self.root / "venv" / "bin").mkdir(parents=True)
        self.drive.parent.mkdir()
        (self.root / "configs").symlink_to(PROJECT_ROOT / "configs")
        fake = self.root / "venv" / "bin" / "python"
        fake.write_text(FAKE_PYTHON.format(python=sys.executable))
        fake.chmod(0o755)
        # The BC adapter that every founder starts from: this one must be copied.
        bc = self.root / "runs" / "llm_gpu" / "bc_adapter"
        bc.mkdir(parents=True)
        (bc / "adapter_model.safetensors").write_bytes(b"bc")

    def runbook(self, steps, stamp="S", rsync=True, **env):
        bin_dir = Path(self._tmp.name) / ("bin_rsync" if rsync else "bin_plain")
        if not bin_dir.exists():
            bin_dir.mkdir()
            for tool in TOOLS + (["rsync"] if rsync else []):
                (bin_dir / tool).symlink_to(shutil.which(tool))
        pid_file = Path(self._tmp.name) / "pid"
        launch = f'echo $$ > "{pid_file}"; exec bash "{PROJECT_ROOT / "scripts" / "gpu_runbook.sh"}"'
        return subprocess.run(
            ["bash", "-c", launch], cwd=self.root, capture_output=True, text=True, timeout=120,
            env={"PATH": str(bin_dir), "HOME": self._tmp.name, "VENV": "venv", "SKIP_PREFLIGHT": "1", "STEPS": steps,
                 "HEREDITY_RUNS": "0.02:1000 0.02:1001 0.01:1000", "DRIVE_DIR": str(self.drive), "RUN_STAMP": stamp,
                 "RUNBOOK_PID_FILE": str(pid_file), **env})

    def on_drive(self, name, stamp="S"):
        """Names of the lineages whose file ``name`` reached Drive."""
        return sorted(p.parent.name for p in (self.drive / stamp / "runs").glob(f"v2_2/heredity_c134/*/{name}"))

    def manifest(self, stamp="S"):
        return dict(line.split(":", 1) for line in
                    (self.drive / stamp / "runs" / "drive_manifest.txt").read_text().splitlines())

    def check_copy(self, rsync):
        r = self.runbook("heredity_runs heredity_score", rsync=rsync)
        self.assertEqual(r.returncode, 0, r.stderr)
        everything = ["sigma0.01_seed1000", "sigma0.02_seed1000", "sigma0.02_seed1001"]
        for name in ("run_summary.json", "genomes.csv", "config.json", "runner.log", "genome_probs.npz"):
            self.assertEqual(self.on_drive(name), everything, name)
        copied = self.drive / "S" / "runs"
        self.assertEqual([str(p.relative_to(copied)) for p in copied.rglob("*.safetensors")],
                         ["llm_gpu/bc_adapter/adapter_model.safetensors"])
        self.assertEqual(self.manifest()["steps completed"].split(), ["heredity_runs", "heredity_score"])
        # The local copies stay: only the copy to Drive leaves them out.
        self.assertEqual(len(list((self.root / "runs").rglob("g000001"))), 3)

    @unittest.skipUnless(shutil.which("rsync"), "rsync not installed")
    def test_copies_results_but_not_per_genome_adapters(self):
        self.check_copy(rsync=True)

    def test_copies_the_same_files_without_rsync(self):
        self.check_copy(rsync=False)

    def test_copy_adapters_can_be_turned_on(self):
        self.runbook("heredity_runs", rsync=False, COPY_ADAPTERS="1")
        self.assertEqual(len(list((self.drive / "S" / "runs").rglob("g000001"))), 3)

    def test_finished_lineages_survive_a_lost_runtime_and_are_skipped_on_resume(self):
        r = self.runbook("heredity_runs", rsync=False, FAKE_DROP="sigma0.01_seed1000")
        self.assertEqual(r.returncode, -9)
        done = ["sigma0.02_seed1000", "sigma0.02_seed1001"]
        self.assertEqual(self.on_drive("run_summary.json"), done)
        self.assertEqual(self.manifest()["steps completed"].strip(), "")  # the step itself did not finish

        # New runtime: empty disk, then the documented restore command.
        shutil.rmtree(self.root / "runs" / "v2_2")
        subprocess.run(f'mkdir -p runs/v2_2 && cp -r "{self.drive}/S/runs/v2_2/." runs/v2_2/', shell=True, check=True,
                       cwd=self.root)
        r = self.runbook("heredity_runs", stamp="S2", rsync=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("(done)"), 2)
        self.assertEqual([line for line in r.stdout.splitlines() if line.startswith("ran ")], ["ran sigma0.01_seed1000"])
        self.assertEqual(self.on_drive("run_summary.json", "S2"), ["sigma0.01_seed1000"] + done)

    def test_failed_lineage_stops_the_step_and_keeps_earlier_ones(self):
        r = self.runbook("heredity_runs heredity_score", rsync=False, FAKE_CRASH="sigma0.02_seed1001")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.on_drive("run_summary.json"), ["sigma0.02_seed1000"])
        self.assertEqual(self.on_drive("genome_probs.npz"), [])

    def test_scores_are_copied_per_lineage_and_not_recomputed(self):
        r = self.runbook("heredity_runs heredity_score", rsync=False, FAKE_CRASH="score:sigma0.02_seed1001")
        self.assertNotEqual(r.returncode, 0)
        done = ["sigma0.01_seed1000", "sigma0.02_seed1000"]
        self.assertEqual(self.on_drive("genome_probs.npz"), done)
        r = self.runbook("heredity_score", rsync=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("(scored)"), 2)
        self.assertEqual(self.on_drive("genome_probs.npz"), done + ["sigma0.02_seed1001"])

    def test_run_that_fails_only_after_writing_its_results_is_accepted(self):
        for stuck in ("sigma0.02_seed1000", "score:sigma0.01_seed1000"):
            with self.subTest(stuck):
                r = self.runbook("heredity_runs heredity_score", stamp=stuck[:5], rsync=False, FAKE_STUCK=stuck)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stderr.count("its results are complete, continuing"), 1)
                self.assertEqual(len(self.on_drive("genome_probs.npz", stuck[:5])), 3)
                shutil.rmtree(self.root / "runs" / "v2_2")

    def test_failed_copy_is_reported_and_does_not_stop_the_run(self):
        self.drive.mkdir()
        (self.drive / "S").mkdir()
        (self.drive / "S" / "runs").write_text("a file where the folder should be")
        r = self.runbook("heredity_runs", rsync=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WARNING: copy to Drive failed", r.stderr)
        self.assertNotIn("== copied runs/", r.stdout)


if __name__ == "__main__":
    unittest.main()
