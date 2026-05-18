import unittest

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.run_extended_heldout_audit import _centralized_shared_config, _parse_seeds


class TestExtendedHeldoutAudit(unittest.TestCase):
    def test_parse_seeds_supports_ranges_and_commas(self):
        self.assertEqual(_parse_seeds("5-7,10,9"), [5, 6, 7, 9, 10])

    def test_centralized_shared_config_does_not_mutate_source(self):
        source = {
            "env": {"condition": "shared_regen"},
            "train": {"use_centralized_critic": False, "hidden_size": 16},
        }
        derived = _centralized_shared_config(source)
        self.assertFalse(source["train"]["use_centralized_critic"])
        self.assertTrue(derived["train"]["use_centralized_critic"])
        self.assertEqual(derived["env"]["condition"], "shared_regen")


if __name__ == "__main__":
    unittest.main()
