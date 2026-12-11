import unittest

from test_support import PROJECT_ROOT  # noqa: F401
from analysis.llm_competence_probe import energy_bin, toward_moves


def grid(cells):
    g = [[False] * 5 for _ in range(5)]
    for r, c in cells:
        g[r][c] = True
    return g


class TestTowardMoves(unittest.TestCase):
    def test_orientation_matches_env_move_deltas(self):
        from envs.viability_world import MOVE_DELTAS

        # Food directly north (row 1, col 2): only N (action 0) reduces the distance.
        self.assertEqual(toward_moves(grid([(1, 2)])), [0])
        self.assertEqual(toward_moves(grid([(2, 4)])), [1])  # east
        self.assertEqual(toward_moves(grid([(4, 2)])), [2])  # south
        self.assertEqual(toward_moves(grid([(2, 0)])), [3])  # west
        for aid, (dr, dc) in MOVE_DELTAS.items():
            self.assertEqual(toward_moves(grid([(2 + dr, 2 + dc)])), [aid])

    def test_diagonal_and_ties_and_own_cell(self):
        self.assertEqual(toward_moves(grid([(1, 3)])), [0, 1])  # north-east: N or E
        self.assertEqual(toward_moves(grid([(2, 2)])), [])  # own cell excluded
        self.assertEqual(toward_moves(grid([(1, 2), (4, 4)])), [0])  # only the nearest counts
        self.assertEqual(sorted(toward_moves(grid([(1, 2), (3, 2)]))), [0, 2])  # equal-distance tie

    def test_energy_bins(self):
        self.assertEqual([energy_bin(e) for e in (0.0, 0.39, 0.4, 0.8, 1.19, 1.2, 1.5)], [0, 0, 1, 2, 2, 3, 3])


if __name__ == "__main__":
    unittest.main()
