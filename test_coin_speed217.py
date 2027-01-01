"""Equipment recognition regressions using synthetic images and a fake clock."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import coin_decision as decision
import coin_temporal as temporal
import coin_vision as vision
from test_coin_vision import builtins


class CoinSpeed217(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((127,586,3), (202,185,171), np.uint8)

    def test_gold_centre_requires_61_pixels_and_gold_contact(self):
        area = np.zeros((9,9,3), np.uint8)
        area.reshape(-1,3)[:60] = (208,163,95)
        self.assertFalse(vision._gold_centres(area).any())
        area[6,6] = (208,163,95)
        self.assertEqual(cv2.countNonZero(vision._gold_centres(area)), 1)
        area[4,4] = 0
        area[7:] = (208,163,95)
        self.assertFalse(vision._gold_centres(area).any())

    def test_no_gold_skips_matching_but_obscured_stays_unknown(self):
        image = self.clean.copy()
        image[48:82,34:71] = 12
        with patch.object(cv2, 'matchTemplate', side_effect=AssertionError):
            result = decision.scan(lambda:image, builtins(), .70, lambda _:False)
        self.assertEqual([r.status for r in result], ['check']+['empty']*4)

    def test_replaced_template_invalidates_cached_pieces(self):
        ref = SimpleNamespace(path='coin_8.png',rgb=builtins()[-1].rgb.copy())
        self.clean[38:94,28:84] = ref.rgb
        self.assertEqual(len(vision.locate(self.clean,[ref])), 1)
        ref.rgb[:] = 0
        self.assertFalse(vision.locate(self.clean,[ref]))

    def test_small_glint_and_warm_veil_never_clear(self):
        image = self.clean.copy()
        image[63:69,53:59] = (248,231,195)
        image[42:95,145:202] = (218,183,157)
        result = decision.scan(lambda:image, builtins(), .70, lambda _:False)
        self.assertEqual([r.status for r in result], ['check']*2+['empty']*3)

    def test_gap_accounts_for_processing_and_stop_after_slow_scan(self):
        wait = Mock(return_value=False)
        with patch.object(decision.time, 'perf_counter', side_effect=[4.,4.015]):
            decision.scan(lambda:self.clean, [], .70, wait)
        self.assertAlmostEqual(wait.call_args.args[0], .050)
        wait.return_value = True
        capture = Mock(return_value=self.clean)
        with patch.object(decision.time, 'perf_counter', side_effect=[4.,4.081]):
            with self.assertRaises(InterruptedError):
                decision.scan(capture, [], .70, wait)
        wait.assert_called_with(0.)
        capture.assert_called_once()

    def test_late_glints_need_a_strong_match(self):
        weak = {3:(408,61,.73)}
        strong = {3:(408,61,.93)}
        with patch.object(temporal, '_read', side_effect=[{}, weak, weak]):
            self.assertFalse(temporal.fuse([self.clean]*3, []))
        with patch.object(temporal, '_read', side_effect=[{}, weak, strong]):
            self.assertEqual(temporal.fuse([self.clean]*3, []), [strong[3]])


if __name__ == '__main__':
    unittest.main()
