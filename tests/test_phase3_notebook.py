"""Cell 10 of notebooks/colab_phase3_c134.ipynb: when the BC training data are regenerated.

Runs the cell's real source in a temporary folder with a stand-in runbook, so no GPU or model is needed.
"""
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_support import PROJECT_ROOT

COLAB_REPO = "/content/agent-research"
DATA = {"train": b'{"a": 1}\n', "val": b'{"b": 2}\n'}

# Records the steps it was asked for. bc_data writes the data as llm_bc_data.py does: manifest.json last.
FAKE_RUNBOOK = '''\
echo "$STEPS" >> calls.txt
if [[ "$STEPS" == "bc_data" ]]; then
  [[ -f fail_bc_data ]] && exit 1
  mkdir -p runs/bc_data && cp source/*.jsonl runs/bc_data/ && echo "{}" > runs/bc_data/manifest.json
fi
'''


def bc_epochs_cell():
    nb = json.loads((PROJECT_ROOT / "notebooks" / "colab_phase3_c134.ipynb").read_text(encoding="utf-8"))
    found = [s for s in ("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
             if 'STEPS="bc_epochs"' in s]
    assert len(found) == 1, "expected one cell that runs bc_epochs"
    magic, _, body = found[0].partition("\n")
    assert magic == "%%bash" and COLAB_REPO in body
    return body


@unittest.skipUnless(shutil.which("bash") and shutil.which("sha256sum"), "needs bash and sha256sum")
class TestBcEpochsCell(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("scripts", "source", "analysis/llm_bc", "runs/llm_gpu"):
            (self.root / d).mkdir(parents=True)
        (self.root / "scripts" / "gpu_runbook.sh").write_text(FAKE_RUNBOOK)
        for split, content in DATA.items():
            (self.root / "source" / f"{split}.jsonl").write_bytes(content)
        (self.root / "analysis" / "llm_bc" / "manifest.json").write_text(json.dumps(
            {"splits": {s: {"sha256": hashlib.sha256(c).hexdigest()} for s, c in DATA.items()}}, indent=1))

    def add_adapter(self, name):
        d = self.root / "runs" / "llm_gpu" / name
        d.mkdir()
        (d / "bc_metrics.json").write_text("{}")

    def run_cell(self):
        r = subprocess.run(["bash", "-c", bc_epochs_cell().replace(COLAB_REPO, str(self.root))],
                           capture_output=True, text=True, timeout=60)
        calls = self.root / "calls.txt"
        return r, calls.read_text().split() if calls.exists() else []

    def test_missing_data_are_generated_before_retraining(self):
        self.add_adapter("bc_adapter")
        r, calls = self.run_cell()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls, ["bc_data", "bc_epochs"])

    def test_one_missing_adapter_is_enough_to_need_the_data(self):
        self.add_adapter("bc_adapter_e2")
        _, calls = self.run_cell()
        self.assertEqual(calls, ["bc_data", "bc_epochs"])

    def test_no_data_needed_when_both_adapters_were_restored(self):
        self.add_adapter("bc_adapter_e2")
        self.add_adapter("bc_adapter_e3")
        r, calls = self.run_cell()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls, ["bc_epochs"])

    def test_existing_data_are_reused(self):
        shutil.copytree(self.root / "source", self.root / "runs" / "bc_data")
        (self.root / "runs" / "bc_data" / "manifest.json").write_text("{}")
        _, calls = self.run_cell()
        self.assertEqual(calls, ["bc_epochs"])

    def test_unfinished_data_are_regenerated(self):
        (self.root / "runs" / "bc_data").mkdir()
        (self.root / "runs" / "bc_data" / "train.jsonl").write_bytes(b"cut off")
        r, calls = self.run_cell()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls, ["bc_data", "bc_epochs"])

    def test_different_data_stop_the_cell_before_training(self):
        for split in DATA:
            with self.subTest(split=split):
                (self.root / "source" / f"{split}.jsonl").write_bytes(b"other data\n")
                r, calls = self.run_cell()
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(f"{split}.jsonl differs from the committed manifest", r.stdout)
                self.assertNotIn("bc_epochs", calls)
                (self.root / "source" / f"{split}.jsonl").write_bytes(DATA[split])
                shutil.rmtree(self.root / "runs" / "bc_data")

    def test_failed_generation_stops_the_cell_before_training(self):
        (self.root / "fail_bc_data").write_text("")
        r, calls = self.run_cell()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("TRAINING DATA FAILED", r.stdout)
        self.assertEqual(calls, ["bc_data"])


if __name__ == "__main__":
    unittest.main()
