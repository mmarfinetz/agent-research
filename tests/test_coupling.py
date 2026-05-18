import unittest

import numpy as np
import pandas as pd

from test_support import PROJECT_ROOT  # noqa: F401
from metrics.coupling import compute_coupling, compute_coupling_table


class TestCoupling(unittest.TestCase):
    def test_policy_prob_coupling_respects_alive_filter(self):
        rows = [
            {
                "condition": "independent",
                "seed": 0,
                "agent_i": 0,
                "agent_j": 1,
                "energy_j": 0.1,
                "alive_i": 1,
                "alive_j": 1,
                "visible_ij": 1,
                "action_i_argmax": 5,
                "action_i_sampled": 5,
                **{f"pi_i_{idx}": value for idx, value in enumerate([0.0, 0.0, 0.0, 0.0, 0.1, 0.9, 0.0])},
            },
            {
                "condition": "independent",
                "seed": 0,
                "agent_i": 0,
                "agent_j": 1,
                "energy_j": 0.8,
                "alive_i": 1,
                "alive_j": 1,
                "visible_ij": 1,
                "action_i_argmax": 4,
                "action_i_sampled": 4,
                **{f"pi_i_{idx}": value for idx, value in enumerate([0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.0])},
            },
            {
                "condition": "independent",
                "seed": 0,
                "agent_i": 0,
                "agent_j": 1,
                "energy_j": 0.1,
                "alive_i": 0,
                "alive_j": 1,
                "visible_ij": 1,
                "action_i_argmax": 6,
                "action_i_sampled": 6,
                **{f"pi_i_{idx}": value for idx, value in enumerate([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])},
            },
            {
                "condition": "independent",
                "seed": 0,
                "agent_i": 0,
                "agent_j": 1,
                "energy_j": 0.8,
                "alive_i": 0,
                "alive_j": 1,
                "visible_ij": 1,
                "action_i_argmax": 6,
                "action_i_sampled": 6,
                **{f"pi_i_{idx}": value for idx, value in enumerate([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])},
            },
        ]
        df = pd.DataFrame(rows)
        alive_score = compute_coupling(
            df,
            action_source="policy_probs",
            filter_alive_i=True,
            filter_alive_j=True,
        )
        unfiltered_score = compute_coupling(
            df,
            action_source="policy_probs",
            filter_alive_i=False,
            filter_alive_j=True,
        )
        self.assertGreater(alive_score, 0.0)
        self.assertGreater(alive_score, unfiltered_score)

    def test_coupling_table_uses_policy_alive_for_gap(self):
        rows = []
        for condition, score_bias in [("independent", 0.2), ("shared_regen", 0.5), ("hardcoded", 0.8)]:
            for energy_j, share_prob in [(0.1, score_bias), (0.8, 0.05)]:
                rows.append(
                    {
                        "condition": condition,
                        "seed": 0,
                        "agent_i": 0,
                        "agent_j": 1,
                        "energy_j": energy_j,
                        "alive_i": 1,
                        "alive_j": 1,
                        "visible_ij": 1,
                        "action_i_argmax": 5 if share_prob > 0.5 else 4,
                        "action_i_sampled": 5 if share_prob > 0.5 else 4,
                        **{
                            f"pi_i_{idx}": value
                            for idx, value in enumerate([0.0, 0.0, 0.0, 0.0, 1.0 - share_prob, share_prob, 0.0])
                        },
                    }
                )
        pairwise_df = pd.DataFrame(rows)
        summary = compute_coupling_table(pairwise_df)
        shared_gap = summary[summary["condition"] == "shared_regen"]["G_shared"].iloc[0]
        self.assertTrue(np.isfinite(shared_gap))
        self.assertGreater(shared_gap, 0.0)


if __name__ == "__main__":
    unittest.main()
