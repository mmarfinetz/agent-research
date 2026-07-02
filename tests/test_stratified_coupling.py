from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.coupling import compute_coupling, compute_stratified_coupling

ACTION_SPACE_N = 7


def _rows(energy_i, energy_j, action, local_food=5.0, n=1):
    """Build `n` identical pairwise rows with a one-hot policy over `action`."""
    out = []
    for _ in range(n):
        row = {
            "agent_i": 0,
            "agent_j": 1,
            "alive_i": 1,
            "alive_j": 1,
            "energy_i": float(energy_i),
            "energy_j": float(energy_j),
            "local_food_i": float(local_food),
        }
        for k in range(ACTION_SPACE_N):
            row[f"pi_i_{k}"] = 1.0 if k == action else 0.0
        out.append(row)
    return out


class StratifiedCouplingTest(unittest.TestCase):
    def test_own_state_confound_is_removed(self):
        """Raw coupling is large but is fully explained by the actor's own state.

        Within each own-energy stratum the action distribution is identical across
        partner-condition bins; the pooled difference comes only from the own-state
        composition differing between distressed and setpoint rows. The residualized
        metric should therefore collapse to ~0 while the raw metric stays large.
        """
        rows = []
        # Low-own-energy stratum: always action 0, mostly in the distressed bin.
        rows += _rows(0.1, 0.05, action=0, n=8)   # distressed
        rows += _rows(0.1, 0.80, action=0, n=2)   # setpoint (same action)
        # High-own-energy stratum: always action 1, mostly in the setpoint bin.
        rows += _rows(0.9, 0.05, action=1, n=2)   # distressed (same action)
        rows += _rows(0.9, 0.80, action=1, n=8)   # setpoint
        df = pd.DataFrame(rows)

        raw = compute_coupling(
            df, action_source="policy_probs", action_space_n=ACTION_SPACE_N,
            filter_alive_i=True, filter_alive_j=True,
        )
        residualized = compute_stratified_coupling(
            df, action_space_n=ACTION_SPACE_N, own_energy_bins=4, own_food_bins=3,
        )
        self.assertGreater(raw, 0.1, f"expected a large raw coupling, got {raw}")
        self.assertLess(
            residualized, 0.01,
            f"own-state confound should vanish after stratification, got {residualized}",
        )

    def test_genuine_within_stratum_effect_survives(self):
        """A real partner-conditioned shift inside a single own-state stratum survives."""
        rows = []
        # One own-state stratum (constant energy_i, constant local food).
        rows += _rows(0.5, 0.05, action=0, n=10)  # distressed -> action 0
        rows += _rows(0.5, 0.80, action=1, n=10)  # setpoint  -> action 1
        df = pd.DataFrame(rows)

        raw = compute_coupling(
            df, action_source="policy_probs", action_space_n=ACTION_SPACE_N,
            filter_alive_i=True, filter_alive_j=True,
        )
        residualized = compute_stratified_coupling(
            df, action_space_n=ACTION_SPACE_N, own_energy_bins=4, own_food_bins=3,
        )
        self.assertGreater(raw, 0.1)
        self.assertGreater(
            residualized, 0.1,
            f"genuine within-stratum coupling should survive, got {residualized}",
        )

    def test_missing_local_food_column_falls_back_to_energy_only(self):
        """Metric still runs (energy-only strata) when local_food_i is absent."""
        rows = []
        rows += _rows(0.5, 0.05, action=0, n=10)
        rows += _rows(0.5, 0.80, action=1, n=10)
        df = pd.DataFrame(rows).drop(columns=["local_food_i"])
        residualized = compute_stratified_coupling(df, action_space_n=ACTION_SPACE_N)
        self.assertTrue(np.isfinite(residualized))
        self.assertGreater(residualized, 0.1)


if __name__ == "__main__":
    unittest.main()
