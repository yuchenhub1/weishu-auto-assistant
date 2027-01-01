"""Offline, small-label OCR regression under a diagonal gold flash."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import core


DIGITS = Path(__file__).parent / "assets" / "money_digits"
TEMPLATES = core.load_money_digit_templates(sorted(DIGITS.glob("*.png")))


def _mask(amount):
    text = str(amount)
    mask = np.zeros((30, 45), np.float32)
    for index, digit in enumerate(text):
        glyph = cv2.imdecode(np.fromfile(DIGITS / (digit + ".png"), np.uint8), 0)
        width = 8 if digit == "1" else 14
        left = (45 - 17*len(text))//2 + 17*index + (17-width)//2
        tile = cv2.resize(glyph, (width, 20), interpolation=cv2.INTER_AREA)
        mask[4:24, left:left+width] = tile.astype(np.float32) / 255
    return mask


def flash(amount, direction=1, strength=100, blue_amount=None):
    """Sweep a diagonal highlight across glyphs, then sample at 720p."""
    a = _mask(amount)
    b = a if blue_amount is None else _mask(blue_amount)
    y, x = np.indices(a.shape)
    shade = strength * np.clip(.5 + direction * (x + y/2 - 29) / 4, 0, 1)
    red, green, blue = 245 - .7*shade, 201 - shade, 75 - .5*shade
    rgb = np.stack((red + (255-red)*a, green + (250-green)*a, blue + (225-blue)*b), axis=2)
    return cv2.resize(rgb.astype(np.uint8), (30, 20), interpolation=cv2.INTER_AREA)


class SmallFlashFunds(unittest.TestCase):
    def test_glow_from_either_side(self):
        for amount, direction in ((23, 1), (69, -1), (27, 1), (36, -1)):
            with self.subTest(amount=amount):
                shot = flash(amount, direction)
                value, score = core.read_money_amount(shot, TEMPLATES)
                self.assertEqual(value, amount)
                self.assertGreaterEqual(score, .80)
                self.assertIsNone(core.read_money_amount(shot, TEMPLATES, .99))

    def test_partial_amount_or_disagreeing_channels(self):
        for amount, direction in ((23, 1), (69, -1)):
            with self.subTest(amount=amount):
                mismatch = flash(amount, direction, blue_amount=amount-1)
                self.assertIsNone(core.read_money_amount(mismatch, TEMPLATES))
                for channel in (1, 2):
                    shot = flash(amount, direction)
                    shot[..., channel] = np.median(shot[..., channel])
                    self.assertIsNone(core.read_money_amount(shot, TEMPLATES))
                shot = flash(amount, direction)
                shot[:, :15] = shot[:, :1]
                self.assertIsNone(core.read_money_amount(shot, TEMPLATES))

    def test_correction_requires_unanimous_raw_evidence(self):
        shot = flash(23)
        for votes in ([None]*14, [(23, .92), (28, .97)] + [None]*7):
            with self.subTest(votes=votes), patch("core._money_pass", side_effect=votes), \
                    patch("core.cv2.blur") as blur:
                self.assertIsNone(core.read_money_amount(shot, TEMPLATES))
                blur.assert_not_called()

    def test_corrected_pair_cannot_override_raw_digit(self):
        # Only one raw cut succeeds. Even unanimous corrected channels
        # cannot replace that observation with a different balance.
        votes = [(28, .91)] + [None]*15 + [(23, .95)]*14
        with patch("core._money_pass", side_effect=votes):
            self.assertIsNone(core.read_money_amount(flash(23), TEMPLATES))

    def test_clear_label_avoids_extra_processing(self):
        with patch("core.cv2.blur") as blur:
            self.assertEqual(core.read_money_amount(flash(23, strength=0), TEMPLATES)[0], 23)
            blur.assert_not_called()


if __name__ == "__main__":
    unittest.main()
