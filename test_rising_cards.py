"""Synthetic shop frames. No desktop, window or input backend."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import core
import game_ui
import screen_panel
import screen_test
from test_refresh_transition import WIDTHS, resized, shot


def incoming():
    rgb = shot()
    rgb[800:] = 0
    for i in range(6):
        x = 363+round(i*218.6)
        rgb[896:1079,x:x+208] = 100
    # A low-contrast last gap and the visible level block put the best fit
    # one whole slot too far left, without moving the actual shop.
    rgb[896:1079,1438:1464] = 100
    rgb[815:1079,200:352] = 100
    return rgb


class RisingCards(unittest.TestCase):
    def setUp(self):
        self.cfg = core.ClickerConfig(game_ui_mode='auto', relative_to_window=True,
            region_left=362, region_top=800, region_width=1312, region_height=279,
            click_x=1801, click_y=727, calibration_size=[1920,1080])
        self.enterContext(patch('screen_test._bench'))

    def test_one_slot_alias_and_strip(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                rgb = resized(incoming(), width)
                ev = game_ui.detect(rgb)
                self.assertEqual(ev.percent, 90)
                self.assertAlmostEqual(ev.left*1920/width, 145, delta=2)
                self.assertTrue(game_ui.cards_rising(rgb, ev.percent))
                self.assertFalse(game_ui.cards_rising(rgb, 100))
                self.assertFalse(game_ui.cards_rising(rgb, None))
                crop = rgb[round(800*width/1920):round(1079*width/1920),
                           round(361*width/1920):round(1674*width/1920)]
                self.assertTrue(game_ui.cards_rising(crop, 90))

    def test_stable_or_isolated_clues_do_not_veto(self):
        header_only = np.zeros_like(incoming())
        header_only[896:950,363:1664] = 230
        no_shared_header = incoming()
        for i in range(6):
            x = 363+round(i*218.6)
            no_shared_header[896:896+i*10,x:x+208] = 0
        for frame in (shot(), shot(100), np.roll(shot(),60,axis=1),
                      np.zeros_like(header_only), header_only, no_shared_header):
            self.assertFalse(game_ui.cards_rising(frame, 90))

    def test_preserve_saved_box_and_refuse_both_editors(self):
        rgb = incoming()
        result = screen_test.analyze(rgb,self.cfg)
        panel = SimpleNamespace(closed=False, editing=False, busy=False, result=result, source=rgb)
        self.assertFalse(screen_panel.Panel.can_edit(panel))
        self.assertEqual(result.state, '商店未确认')
        self.assertIn(screen_test.CARDS_RISING, result.warnings)
        self.assertFalse(any('重新标定' in w for w in result.warnings))
        self.assertFalse(any(m.lane=='card' for m in result.marks))
        self.assertIn('保留原商店标定框  (362, 800, 1674, 1079)', result.notes)
        self.assertEqual(self.cfg.region_tuple(), (362,800,1312,279))
        self.assertEqual(result.refresh_point, (1801,727))
        with patch('screen_test._reward_box', return_value=(362,800,1674,1079)):
            result = screen_test.analyze(rgb,self.cfg)
        self.assertEqual(result.state, '晋升奖励界面')
        self.assertNotIn(screen_test.CARDS_RISING, result.warnings)

    def test_real_mismatch_remains_editable(self):
        self.cfg.region_left = 145
        rgb = shot()
        result = screen_test.analyze(rgb,self.cfg)
        panel = SimpleNamespace(closed=False, editing=False, busy=False, result=result, source=rgb)
        self.assertTrue(screen_panel.Panel.can_edit(panel))
        self.assertTrue(any('重新标定' in w for w in result.warnings))
        self.assertEqual(self.cfg.region_left, 145)
        with patch('screen_test.shop_recovery.state', return_value='unknown'):
            result = screen_test.analyze(rgb, self.cfg)
        self.assertEqual(result.state, '商店未确认')
        self.assertFalse(any('重新标定' in w for w in result.warnings))
        self.assertTrue(any('停稳后核对' in note for note in result.notes))


if __name__ == '__main__':
    unittest.main()
