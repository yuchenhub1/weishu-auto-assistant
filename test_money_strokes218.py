"""Check the fallback on dark HUDs without storing any game frames."""
import unittest
from unittest.mock import patch
import numpy as np

from test_funds214 import T, render
import core


class DarkAmounts(unittest.TestCase):
    def setUp(self):
        # Dim gold field and bright yellow strokes. Blue follows each glyph,
        # but is too weak for the mocked independent recognition below.
        self.shot = np.empty((30, 44, 3), np.uint8)
        self.shot[:] = (45, 32, 8)
        for x in (6, 24):
            self.shot[4:25, x:x+12] = (234, 176, 68)
        self.good = (35, .94)

    def run_votes(self, shot=None, end=None, blue=None):
        # one original vote, confirmed green, missing blue, corrected green
        # then corrected blue has no vote. Only now may all six checks run.
        votes = [None, self.good, None] + [self.good]*7 + [None]*7
        votes += [self.good]*7 + ([None]*7 if blue is None else blue)
        votes += [self.good]*5 + [end or self.good]
        with patch.object(core, '_money_pass', side_effect=votes):
            return core.read_money_amount(self.shot if shot is None else shot, T)

    def test_original_mask_and_red_must_both_confirm(self):
        self.assertEqual(self.run_votes(end=(35, .87)), (35, .87))
        self.assertIsNone(self.run_votes(end=(85, .98)))

    def test_one_misaligned_half_is_enough_to_cancel(self):
        for start in (0, 22):
            s = self.shot.copy()
            s[:, start:start+22, 2] = np.roll(s[:, start:start+22, 2], 10, axis=1)
            self.assertIsNone(self.run_votes(s))

    def test_no_flat_or_contradictory_blue(self):
        s = self.shot.copy()
        s[:, :, 2] = 30
        self.assertIsNone(self.run_votes(s))
        self.assertIsNone(self.run_votes(blue=[self.good, (85, .98)]))

    def test_blue_plateau_cannot_be_a_background_but_zero_is_valid(self):
        for value in (5, 17, 35, 90):
            s = render(value)
            self.assertEqual(core.read_money_amount(s, T)[0], value)
            s[:, :, 2] = 67
            self.assertIsNone(core.read_money_amount(s, T))


if __name__ == '__main__':
    unittest.main()

