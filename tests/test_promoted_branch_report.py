import unittest

import pandas as pd

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.package_promoted_branch import (
    _subset_window,
    promoted_leakage_audit,
    resolve_eval_dir,
)
from train.common import load_config


class TestPromotedBranchReport(unittest.TestCase):
    def test_resolve_eval_dir_uses_existing_promoted_mappings(self):
        seed0_floor = resolve_eval_dir("independent", 0)
        seed3_floor = resolve_eval_dir("independent", 3)
        seed0_ceiling = resolve_eval_dir("hardcoded", 0)
        seed4_shared = resolve_eval_dir("shared_regen", 4)
        self.assertIn("v0_41_eval100_independent_top_seed0", str(seed0_floor))
        self.assertIn("v0_46_eval100_independent_candidate003_seed3", str(seed3_floor))
        self.assertIn("v0_43_eval100_hardcoded_top_seed0", str(seed0_ceiling))
        self.assertIn("v0_45_eval100_shared_candidate003_seed4", str(seed4_shared))

    def test_subset_window_filters_inclusive_bounds(self):
        df = pd.DataFrame({"timestep": [1, 49, 50, 250, 251]})
        subset = _subset_window(df, step_min=50, step_max=250)
        self.assertEqual(subset["timestep"].tolist(), [50, 250])

    def test_promoted_leakage_audit_flags_no_partner_energy_leak(self):
        env_config = load_config(
            PROJECT_ROOT / "configs" / "v0_45_shared_regen_patchscope_pairedga_candidate003_contextjoint.yaml"
        )["env"]
        audit = promoted_leakage_audit(env_config)
        self.assertFalse(audit["partner_energy_leakage_detected"])
        self.assertTrue(audit["corpse_visible_only_after_death"])


if __name__ == "__main__":
    unittest.main()
