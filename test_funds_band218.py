"""Offline checks for bright bands over full-size funds labels."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import core
from test_funds214 import T


class FundsBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent / "tests" / "funds.npz") as data:
            cls.flash = data["flash"][16:46, 58:102].copy()
        # Only one side of the chip gets the full highlight. The median
        # falls below 165 even though the brightest strokes are washed out.
        cls.band = np.clip(cls.flash - np.linspace(0, 90, 44)[None, :, None],
                           0, 255).astype(np.uint8)

    def test_dimmer_side_of_flash(self):
        self.assertLess(np.median(self.band.max(axis=2)), 165)
        value, score = core.read_money_amount(self.band, T)
        self.assertEqual(value, 27)
        self.assertGreaterEqual(score, .80)
        self.assertIsNone(core.read_money_amount(self.band, T, .99))

    def test_first_pass_is_a_veto(self):
        for raw in ([(26, .96), None, None], [(26, .96), (27, .99)]):
            with self.subTest(raw=raw), patch("core._money_pass", side_effect=raw+[(27, .99)]*14):
                self.assertIsNone(core.read_money_amount(self.band, T))

    def test_failed_channel_cannot_override_raw_votes(self):
        for second in ([None]*7, [(27, .96)]+[None]*8):
            votes = [None]*3 + [None]*7 + second
            with self.subTest(second=second), patch("core._money_pass", side_effect=votes), \
                    patch("core.cv2.blur") as blur:
                self.assertIsNone(core.read_money_amount(self.band, T))
                blur.assert_not_called()

    def test_score_includes_the_initial_partial_vote(self):
        votes = [(27, .82), None, None] + [(27, .97)]*14
        with patch("core._money_pass", side_effect=votes):
            self.assertEqual(core.read_money_amount(self.band, T), (27, .82))


if __name__ == "__main__":
    unittest.main()
