"""Offline checks on cropped 44 x 30 RGB funds labels under moving gold glare."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import core
import fund_glare
from fund_guard import FundGuard
from test_funds214 import T, render


class GlareAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The 17 originally unreadable HUD labels in the long-clip review CSV,
        # in chronological order. No full game or desktop frames are required.
        with np.load(Path(__file__).parent / "tests" / "fund_glare.npz") as data:
            cls.samples = data["rgb"]
        cls.expected = (18, 18, 18, 18, 28, 28, 28, 48, 75, 75, 75, 77, 84, 84, 84, 88, 73)
        cls.glyphs = T.reshape(10, *core.MONEY_DIGIT_SIZE[::-1])

    def test_both_digits_survive_glare(self):
        self.assertEqual(self.samples.shape, (len(self.expected), 30, 44, 3))
        for index, (shot, expected) in enumerate(zip(self.samples, self.expected)):
            with self.subTest(index=index):
                amount, score = core.read_money_amount(shot, T)
                self.assertEqual(amount, expected)
                self.assertGreaterEqual(score, .80)
                self.assertIsNone(core.read_money_amount(shot, T, .99))

    def test_conflicting_or_missing_channel_stops_a_read(self):
        for index, shot in enumerate(self.samples):
            for channel in (1, 2):
                with self.subTest(index=index, channel=channel):
                    damaged = shot.copy()
                    damaged[:, :, channel] = np.median(shot[:, :, channel])
                    self.assertIsNone(core.read_money_amount(damaged, T))
                    other = self.samples[(index + 6) % len(self.samples)]
                    damaged[:, :, channel] = other[:, :, channel]
                    self.assertIsNone(core.read_money_amount(damaged, T))

    def test_partial_or_blank_digit_is_never_extrapolated(self):
        for index, shot in enumerate(self.samples):
            with self.subTest(index=index):
                self.assertIsNone(core.read_money_amount(shot[:, 13:], T))
                missing = shot.copy()
                missing[:, :20] = missing[:, :1]
                self.assertIsNone(fund_glare.read_pair(missing, self.glyphs, .80, []))

    def test_hint_never_replaces_either_channel(self):
        chip = self.samples[0]
        self.assertIsNone(fund_glare.read_pair(chip, self.glyphs, .80, [(19, .94)]))
        self.assertIsNone(fund_glare.read_pair(chip, self.glyphs, .80, [(18, .93), (19, .95)]))
        self.assertEqual(fund_glare.read_pair(chip, self.glyphs, .80, [(18, .801)]), (18, .801))
        # Match both best and runner-up to the same glyph. The score gap
        # must veto the result even though both will exceed the threshold.
        ambiguous = self.glyphs.copy()
        ambiguous[3] = ambiguous[8]
        self.assertIsNone(fund_glare.read_pair(chip, ambiguous, .80, []))

    def test_fast_path_stays_separate(self):
        with patch.object(fund_glare, "read_pair") as fallback:
            for amount in (0, 1, 18, 28, 75, 84, 88, 99):
                self.assertEqual(core.read_money_amount(render(amount), T)[0], amount)
            fallback.assert_not_called()

    def test_high_dpi_retry_checks_physical_samples(self):
        for width in (2560, 3200, 3840):
            k = width/1920
            dims = round(44*k), round(30*k)
            chip = cv2.resize(self.samples[0], dims, interpolation=cv2.INTER_LINEAR)
            raw = SimpleNamespace(client_origin=lambda title: (0, 0),
                                  client_size=lambda title: (width, round(1080*k)),
                                  grab=lambda box: chip)
            view = core.viewport.Scaled(raw, "offline", (1920, 1080))
            with self.subTest(width=width):
                got = core.read_funds(view, (0, 2, 44, 26), True, T, .80)
                self.assertEqual(got[0], 18)
                self.assertGreaterEqual(got[1], .80)
                self.assertIsNone(core.read_funds(view, (0, 2, 44, 26), True, T, .99))
                other = cv2.resize(self.samples[7], dims, interpolation=cv2.INTER_LINEAR)
                chip[:, :, 2] = other[:, :, 2]
                self.assertIsNone(core.read_funds(view, (0, 2, 44, 26), True, T, .80))

    def test_high_dpi_conflicts_veto_resampling(self):
        shot = cv2.resize(self.samples[0], (88, 60), interpolation=cv2.INTER_LINEAR)
        self.assertIsNone(fund_glare.read_pair(shot, self.glyphs, .80, [(19, .94)]))

        def contradictory(shot, templates, threshold, evidence):
            evidence.extend([(18, .93), (19, .95)])

        with patch.object(fund_glare, "_fit", side_effect=contradictory) as fit:
            self.assertIsNone(fund_glare.read_pair(shot, self.glyphs, .80, []))
            fit.assert_called_once()

    def test_no_single_frame_transaction_authorization(self):
        cfg = core.ClickerConfig(money_region_left=0, money_region_top=2,
                                 money_region_width=44, money_region_height=26)
        for first, second, expected in ((0, 3, 18), (0, 7, None)):
            with self.subTest(first=first, second=second):
                images = iter((self.samples[first], self.samples[second]))
                waits = []
                def wait(seconds):
                    waits.append(seconds)
                    return len(waits) >= 2
                engine = SimpleNamespace(_fund_guard=FundGuard(), session=None,
                                         backend=SimpleNamespace(grab=lambda box: next(images)),
                                         screen_geometry=lambda: (None, None, (0, 0)),
                                         _stop_event=SimpleNamespace(wait=wait))
                result = core.Engine._read_money(engine, cfg, T)
                self.assertEqual(result[0] if result else None, expected)
                self.assertEqual(waits, [.06] if expected else [.06, .06])


if __name__ == "__main__":
    unittest.main()
