import csv
import json
import tempfile
import unittest
from pathlib import Path

from test_support import PROJECT_ROOT
from agents.runner import (BIRTH_FAILURE_COLUMNS, BIRTHS_COLUMNS, LINEAGE_COLUMNS, MESSAGES_COLUMNS, STEPS_COLUMNS, LineageRunner,
                           load_config, main)

SMOKE = PROJECT_ROOT / "configs" / "v2_0_symbol_births_memory_smoke.yaml"


def short_config():
    config = load_config(str(SMOKE))
    config["env"]["max_steps"] = 25
    config["run"]["episodes"] = 2
    return config


def read(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


class TestRunner(unittest.TestCase):
    def test_smoke_run_writes_four_csvs_with_documented_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = main(["--config", str(SMOKE), "--output-dir", tmp, "--episodes", "2"])
            expected = {"steps.csv": STEPS_COLUMNS, "messages.csv": MESSAGES_COLUMNS,
                        "births.csv": BIRTHS_COLUMNS, "lineage.csv": LINEAGE_COLUMNS}
            for name, columns in expected.items():
                header, rows = read(Path(tmp) / name)
                self.assertEqual(header, columns, name)
            _, lineage = read(Path(tmp) / "lineage.csv")
            _, births = read(Path(tmp) / "births.csv")
            _, steps = read(Path(tmp) / "steps.csv")
            self.assertEqual(len(lineage), summary["agents_ever"])
            self.assertEqual(len(births), summary["births"])
            self.assertTrue(all(row["genome_id"] for row in lineage))
            for row in births:
                self.assertTrue(row["child_genome_id"] and row["parent_genome_id"])
            self.assertTrue(steps)
            run_summary = json.loads((Path(tmp) / "run_summary.json").read_text())
            self.assertTrue(run_summary)
            header, failures = read(Path(tmp) / "birth_failures.csv")
            self.assertEqual(header, BIRTH_FAILURE_COLUMNS)
            self.assertEqual(len(failures), summary["birth_failures"])
            self.assertEqual(run_summary["agent_steps"], len(steps))
            self.assertGreater(run_summary["wall_seconds"], 0)

    def test_runner_is_deterministic_and_clonable(self):
        a, b = LineageRunner(short_config()), LineageRunner(short_config())
        a.run(), b.run()
        self.assertEqual(a.step_rows, b.step_rows)
        self.assertEqual(a.memory.to_dict(), b.memory.to_dict())

        r = LineageRunner(short_config())
        r.start()
        for _ in range(10):
            r.step()
        state = r.clone_state()
        for _ in range(10):
            r.step()
        rows, memory = list(r.step_rows), r.memory.to_dict()
        r.restore_state(state)
        for _ in range(10):
            r.step()
        self.assertEqual(r.step_rows, rows)
        self.assertEqual(r.memory.to_dict(), memory)

    def test_child_memory_inherited_in_run(self):
        config = short_config()
        r = LineageRunner(config)
        r.run()
        self.assertTrue(r.env.birth_log)  # this seeded smoke config produces births
        self.assertEqual(r.memory.inheritance, "copy_parent")
        birth = r.env.birth_log[0]
        child_entries = r.memory.to_dict()["buffers"][str(birth["child_uid"])]
        self.assertTrue(child_entries)  # starts from a copy of the parent's buffer


if __name__ == "__main__":
    unittest.main()
