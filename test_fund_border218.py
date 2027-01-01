"""A manually framed label can pick up a thin gold line from vertical padding."""
import unittest

import numpy as np

import core
from test_funds214 import Clip, T, render


class MoneyBorder(unittest.TestCase):
    def setUp(self):
        # A 56 x 31 manual selection receives two extra rows at each edge.
        self.chip = np.pad(render(72), ((4, 4), (5, 6), (0, 0)))
        self.box = (0, 2, 56, 31)
        self.gold = (255, 200, 0)

    def test_solid_detached_edge_in_padding(self):
        for edge in (0, -1):
            chip = self.chip.copy()
            chip[edge] = self.gold
            for follow in (False, True):
                with self.subTest(edge=edge, follow=follow):
                    source = Clip(chip)
                    value, score = core.read_funds(source, self.box, follow, T, .80)
                    self.assertEqual(value, 72)
                    self.assertGreaterEqual(score, .80)
                    self.assertIsNone(core.read_funds(source, self.box, follow, T, 1.))

    def test_partial_internal_and_attached_bars_are_not_padding(self):
        for label, region in (
                ("short", np.s_[-1, 5:]),
                ("internal", np.s_[-2, :]),
                ("thick", np.s_[-4:, :])):
            chip = self.chip.copy()
            chip[region] = self.gold
            with self.subTest(label=label):
                self.assertIsNone(core.read_money_amount(chip, T))
        chip = self.chip.copy()
        chip[-1] = self.gold
        chip[25:, 34] = self.gold
        self.assertIsNone(core.read_money_amount(chip, T))

    def test_thin_edge_does_not_hide_a_clipped_digit(self):
        self.chip[-1] = self.gold
        self.chip[:-1, 28:] = 0
        self.assertIsNone(core.read_money_amount(self.chip, T))


if __name__ == "__main__":
    unittest.main()
