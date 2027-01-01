"""Funds OCR tests using local strips and simulated, read-only captures."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import core
from fund_guard import FundGuard
from test_funds214 import T, render


class MoneyRecheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent / 'tests' / 'funds.npz') as z:
            # A pulse along the HUD rim and a lateral fade across the digits.
            flash = z['flash'][16:46, 58:102].copy()
            flash[0, :12] = np.clip(flash[0, :12].astype(int) + 72, 0, 255)
            dim = z['dim'][16:46, 58:102].copy()
            dim = np.clip(dim + np.linspace(-8, 8, 44)[None, :, None], 0, 255)
            cls.flash = flash
            cls.dim = dim.astype(np.uint8)

    def test_partial_glow_and_fade(self):
        for chip, expected in ((self.flash, 27), (self.dim, 36)):
            with self.subTest(expected=expected):
                value, score = core.read_money_amount(chip, T)
                self.assertEqual(value, expected)
                self.assertGreaterEqual(score, .80)
                self.assertIsNone(core.read_money_amount(chip, T, .99))

    def test_recheck_requires_both_sides_and_unanimity(self):
        good, bad = (27, .92), (21, .93)
        first = [None, None, good, None, None, None, None]
        for pair in ([good, None], [None, good], [good, bad], [bad, good]):
            with self.subTest(pair=pair), patch('core._money_pass', side_effect=first+pair+[good]*7):
                self.assertIsNone(core.read_money_amount(self.flash, T))
        with patch('core._money_pass', side_effect=first+[good]*2+[bad]*7):
            self.assertIsNone(core.read_money_amount(self.flash, T))
        with patch('core._money_pass', side_effect=[good, bad]+[good]*14):
            self.assertIsNone(core.read_money_amount(self.flash, T))

    def test_only_identical_boxes_within_one_plane_reuse_glyphs(self):
        with patch('core._normalized_money_glyph', wraps=core._normalized_money_glyph) as glyph:
            chip = render(88)
            self.assertEqual(core.read_money_amount(chip, T)[0], 88)
            self.assertEqual(glyph.call_count, 2)
            self.assertEqual(core.read_money_amount(chip.copy(), T)[0], 88)
            self.assertEqual(glyph.call_count, 4)

    def test_settled_pair_needs_no_extra_wait_or_capture(self):
        cfg = core.ClickerConfig(money_region_left=0, money_region_top=2,
                                 money_region_width=44, money_region_height=26)
        frame = SimpleNamespace(grab=Mock(return_value=self.flash))
        engine = SimpleNamespace(_fund_guard=FundGuard(), backend=Mock(), session=None,
                                 screen_geometry=lambda: (None, None, (0, 0)),
                                 _stop_event=SimpleNamespace(wait=Mock(return_value=False)))
        prior = frame.prior = SimpleNamespace(grab=Mock(return_value=self.flash.copy()))
        self.assertEqual(core.Engine._read_money(engine, cfg, T, frame)[0], 27)
        prior.grab.assert_called_once()
        frame.grab.assert_called_once()
        engine.backend.grab.assert_not_called()
        engine._stop_event.wait.assert_not_called()

        # A self-reference is one observation even when its OCR is strong.
        engine._fund_guard.refresh()
        frame.prior = frame
        engine._stop_event.wait.return_value = True
        self.assertIsNone(core.Engine._read_money(engine, cfg, T, frame))
        engine._stop_event.wait.assert_called_once()
        self.assertEqual(engine._fund_guard.balance, 27)
