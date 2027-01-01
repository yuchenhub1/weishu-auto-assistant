"""Offline funds checks using the bundled HUD strips and digit templates."""
from pathlib import Path
import unittest

import numpy as np

import core
from test_funds214 import T, render


class Money217(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent / 'tests' / 'funds.npz') as data:
            # Keep the top border in the dim capture and a slightly offset
            # window during the flash. Both are 44 x 30 automatic captures.
            cls.samples = (
                (data['dim'][16:46, 58:102], 36, (0, 1)),
                (data['flash'][14:44, 60:104], 27, (1, 2)),
            )

    def test_border_and_flash(self):
        for chip, expected, _ in self.samples:
            with self.subTest(expected=expected):
                value, score = core.read_money_amount(chip, T)
                self.assertEqual(value, expected)
                self.assertGreaterEqual(score, .80)
                self.assertIsNone(core.read_money_amount(chip, T, .99))

    def test_either_channel_missing(self):
        for chip, expected, channels in self.samples:
            for channel in channels:
                with self.subTest(expected=expected, channel=channel):
                    damaged = chip.copy()
                    damaged[..., channel] = np.median(chip[..., channel])
                    self.assertIsNone(core.read_money_amount(damaged, T))

    def test_only_detached_edge_strip_is_ignored(self):
        mask = render(27)[..., 0].astype(np.float32) / 255
        chip = np.stack((50+80*mask, 30+68*mask, 8+10*mask), axis=2).astype(np.uint8)
        stripe = (130, 98, 18)
        border = chip.copy()
        border[0] = stripe
        self.assertEqual(core.read_money_amount(border, T)[0], 27)
        border[:5, 14:16] = stripe
        self.assertIsNone(core.read_money_amount(border, T))
        for row, width in ((0, 27), (1, 45)):
            partial = chip.copy()
            partial[row, :width] = stripe
            self.assertIsNone(core.read_money_amount(partial, T))

    def test_channels_must_agree_on_amount(self):
        a = render(27)[..., 0].astype(np.float32) / 255
        b = render(36)[..., 0].astype(np.float32) / 255
        for flash in (False, True):
            def capture(first, second):
                if flash:
                    planes = (228+25*first, 170+80*first, 65+155*second)
                else:
                    planes = (50+80*first, 30+68*second, 8+10*first)
                return np.stack(planes, axis=2).astype(np.uint8)

            with self.subTest(flash=flash):
                self.assertEqual(core.read_money_amount(capture(a, a), T)[0], 27)
                self.assertEqual(core.read_money_amount(capture(b, b), T)[0], 36)
                self.assertIsNone(core.read_money_amount(capture(a, b), T))
                self.assertIsNone(core.read_money_amount(capture(b, a), T))
