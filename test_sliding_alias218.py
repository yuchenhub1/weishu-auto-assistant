"""Synthetic frame checks for horizontal shop movement. No desktop input."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2

import game_ui
import screen_panel
import screen_test
import video_test
from test_refresh_transition import WIDTHS, resized, shot
from test_shot_review218 import config


BOX = (362,800,1312,279)


def moving(dx=24,dy=15):
    rgb = shot(90,freeze_dy=dy)
    rgb[800:,:1674] = 0
    x = 363+dx
    # The gap between LEVEL and the first card is as wide as a real gap.
    rgb[814:1070,x-161:x-11] = (32,72,68)
    cv2.rectangle(rgb,(x-143,871),(x-29,965),(109,125,116),3)
    rgb[874:963,x-140:x-31] = 15
    for i in range(6):
        a = x+round(i*218.6)
        rgb[814:1070,a:min(1673,a+208)] = 140
    rgb[814:1070,1674:1679] = (31,130,113)
    return rgb


def issues(result):
    marks = [(m.lane,m.text,m.box,m.color) for m in result.marks]
    return video_test.classify(result.state,marks,result.warnings)


class HorizontalSlide(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset,token)
        self.enterContext(patch('screen_test._bench'))
        self.enterContext(patch('screen_test._equipment'))

    def test_open_and_close_across_widths(self):
        for dx,dy in [(24,15),(145,0)]:
            sample = moving(dx,dy)
            for w in WIDTHS:
                with self.subTest(width=w,dx=dx):
                    rgb = resized(sample,w)
                    ev = game_ui.detect(rgb)
                    self.assertEqual(ev.percent,90)
                    self.assertFalse(ev.matches(tuple(v*w/1920 for v in BOX)))
                    self.assertFalse(game_ui.cards_rising(rgb,90))
                    self.assertTrue(game_ui.cards_sliding(rgb,ev))
                    self.assertIsNone(game_ui.active.get())

    def test_independent_anchors_required(self):
        for dx,dy in [(24,0),(24,6),(145,12)]:
            rgb = moving(dx,dy)
            self.assertFalse(game_ui.cards_sliding(rgb,game_ui.detect(rgb)))
        for dx,dy in [(24,15),(145,0)]:
            rgb = moving(dx,dy)
            ev = game_ui.detect(rgb)
            self.assertFalse(game_ui.cards_sliding(rgb,ev,(.77,(1508,704+dy,1695,749+dy))))
            self.assertFalse(game_ui.cards_sliding(rgb,ev,(.99,(1518,704+dy,1705,749+dy))))
            blank = rgb.copy()
            blank[840:,1667:1684] = 0
            self.assertFalse(game_ui.cards_sliding(blank,ev))
            rgb[860:980,363+dx-149:363+dx-20] = 30
            self.assertFalse(game_ui.cards_sliding(rgb,ev))
        for img in [shot(),shot(100)]:
            with patch('coin_probe.freeze_match') as probe:
                self.assertFalse(game_ui.cards_sliding(img,game_ui.detect(img)))
                probe.assert_not_called()

    def test_preview_holds_without_suppressing_unrelated_failures(self):
        for frame in [moving(),moving(9,5),moving(145,0)]:
            cfg = config('auto',BOX)
            result = screen_test.analyze(frame,cfg)
            self.assertIn(screen_test.SHOP_SLIDING,result.warnings)
            self.assertEqual(result.state,'商店未确认')
            self.assertFalse(set(issues(result)) & set(video_test.CRITICAL))
            self.assertFalse(any(m.lane=='card' for m in result.marks))
            panel = SimpleNamespace(closed=False,busy=False,editing=False,result=result,source=frame)
            self.assertFalse(screen_panel.Panel.can_edit(panel))
            self.assertEqual(cfg.region_tuple(),BOX)
        for mode,x in [('auto',145),('100',362)]:
            cfg = config(mode,(x,*BOX[1:]))
            self.assertIn('标定或比例冲突',issues(screen_test.analyze(frame,cfg)))
        cfg = config('auto',BOX)
        cfg.click_x = 1950
        self.assertIn('标定或比例冲突',issues(screen_test.analyze(frame,cfg)))
        with patch('screen_test._reward_box',return_value=(362,800,1674,1079)):
            self.assertEqual(screen_test.analyze(frame,cfg).state,'晋升奖励界面')

    def test_cached_scale_and_startup_wait_for_stable_frame(self):
        stable = shot()
        # Resampling can break the extra left edge. The row then fits within
        # the normal calibration tolerance but is still measured in motion.
        direct = moving()
        direct[814:1070,368:387] = 0
        self.assertTrue(game_ui.detect(direct).matches(BOX))
        self.assertFalse(game_ui.cards_sliding(direct,game_ui.detect(direct),alias_only=True))
        for motion in [moving(),moving(9,5),moving(145,0),direct]:
            for mode in ['90','auto']:
                self.assertIsNone(game_ui.resolve(motion,mode,BOX))
                game_ui.active.set((90,1920))
                guard = game_ui.ScaleGuard(mode)
                self.assertTrue(guard.ready(stable,BOX,now=1))
                self.assertFalse(guard.ready(motion,BOX,now=1.01))
                self.assertFalse(guard.ready(motion,BOX,now=1.09))
                self.assertTrue(guard.ready(stable,BOX,now=1.18))
                self.assertEqual(game_ui.active.get(),(90,1920))
        with self.assertRaisesRegex(RuntimeError,'固定'):
            game_ui.resolve(motion,'100',BOX)
        with self.assertRaisesRegex(RuntimeError,'重新标定'):
            game_ui.resolve(stable,'auto',(145,*BOX[1:]))

    def test_stuck_animation_still_stops(self):
        game_ui.active.set((90,1920))
        guard = game_ui.ScaleGuard('auto')
        motion = moving()
        for i in range(11):
            self.assertFalse(guard.ready(motion,BOX,now=i*.08))
        with self.assertRaisesRegex(RuntimeError,'停稳'):
            guard.ready(motion,BOX,now=1.)

    def test_missing_geometry_does_not_bypass_the_next_measured_frame(self):
        game_ui.active.set((90,1920))
        guard = game_ui.ScaleGuard('auto')
        guard.ready(shot()*0,BOX,now=1.)
        self.assertFalse(guard.ready(moving(),BOX,now=1.01))
        self.assertTrue(guard.ready(shot(),BOX,now=1.08))


if __name__=='__main__':
    unittest.main()
