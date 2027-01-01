"""Synthetic client screenshots. No desktop, live backend or input."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2

import coin_probe
import core
import game_ui
import regions
import screen_panel
import screen_test
from test_regions217 import scene


WIDTHS = (960, 1280, 1600, 1920, 2560, 3840)


def shot(percent=90, card_dx=0, freeze_dy=0, freeze_dx=0):
    rgb = scene(percent)
    if card_dx:
        rgb[840:,card_dx:] = rgb[840:,:-card_dx].copy()
    x = round(1920-412*percent/90) + freeze_dx
    y = round(1080-376*percent/90) + freeze_dy
    anchor = cv2.resize(coin_probe._anchor(), None, fx=percent/90, fy=percent/90)
    rgb[y:y+anchor.shape[0],x:x+anchor.shape[1]] = anchor[:,:,None]
    return rgb


def resized(rgb, width):
    return cv2.resize(rgb, (width,width*9//16), interpolation=cv2.INTER_AREA)


class ShopTransition(unittest.TestCase):
    def test_measured_offsets_at_both_ui_scales(self):
        for percent in (90, 100):
            for moved in (False, True):
                rgb = shot(percent, 24 if moved else 0, 15 if moved else 0)
                for width in WIDTHS:
                    with self.subTest(percent=percent, moved=moved, width=width):
                        frame = resized(rgb, width)
                        ev = game_ui.detect(frame)
                        self.assertEqual(ev.percent, percent)
                        token = game_ui.active.set(game_ui.profile('auto', ev))
                        try:
                            score, box = coin_probe.freeze_match(frame)
                        finally:
                            game_ui.active.reset(token)
                        self.assertGreaterEqual(score, .78)
                        self.assertEqual(screen_test._shop_opening(ev, box, score, len(frame)),
                                         moved and percent == 90)

    def test_independent_offsets_and_unverified_anchor(self):
        for dx, dy, fx in ((24,0,0), (0,15,0), (24,15,7), (24,5,0), (2,1,0)):
            rgb = shot(90, dx, dy, fx)
            score, box = coin_probe.freeze_match(rgb)
            self.assertGreaterEqual(score, .78)
            self.assertFalse(screen_test._shop_opening(game_ui.detect(rgb), box, score, len(rgb)))
        ev = game_ui.detect(shot(90,24,15))
        self.assertFalse(screen_test._shop_opening(ev, (1508,719,1695,764), .779, 1080))
        self.assertFalse(screen_test._shop_opening(ev, None, 1., 1080))

    def test_fractional_vertical_offset_at_900p(self):
        ev = game_ui.Evidence(90, {90:.9,100:.3}, 309, 218.6*1600/1920, 1600)
        self.assertTrue(screen_test._shop_opening(ev, (1257,589,1412,626), .95, 900))
        self.assertFalse(screen_test._shop_opening(ev, (1257,587,1412,624), .95, 900))

    def test_edges_still_required(self):
        for kind in ('gray', 'blue', 'badge', 'left', 'ends'):
            rgb = shot()
            if kind in ('gray', 'blue', 'badge'):
                rgb[694:760,1704:1898] = dict(gray=(154,154,154), blue=(70,187,242),
                                               badge=(27,30,38))[kind]
                if kind == 'badge':
                    rgb[672:692,1744:1868] = (255,207,28)
            else:
                for x in ((1704,1870) if kind == 'ends' else (1704,)):
                    rgb[694:760,x:x+28] = (60,60,60)
                    rgb[722:730,x:x+28] = (255,207,28)
            for width in WIDTHS:
                with self.subTest(kind=kind, width=width):
                    self.assertIsNone(regions.locate_button(resized(rgb,width), regions.REFERENCE[3]))

    def test_manual_correction_uses_pixels_and_keeps_saved_points(self):
        cfg = core.ClickerConfig(game_ui_mode='auto', relative_to_window=True,
                                 click_x=1801, click_y=742, calibration_size=[1920,1080])
        self.enterContext(patch('screen_test._bench'))
        self.enterContext(patch('screen_test.regions.predict', return_value={
            0: (regions.REFERENCE[0], .9), 3: (regions.REFERENCE[3], .89)}))
        for moving in (False, True):
            for disabled in (False, True):
                rgb = shot(90, 24 if moving else 0, 15 if moving else 0)
                if disabled:
                    rgb[694:760,1704:1898] = (154,154,154)
                elif moving:
                    rgb[709:775,1704:1898] = rgb[694:760,1704:1898].copy()
                    rgb[694:709,1704:1898] = 0
                res = screen_test.analyze(rgb, cfg)
                panel = SimpleNamespace(closed=False, busy=False, editing=False, result=res, source=rgb)
                self.assertEqual(screen_panel.Panel.can_edit(panel), not moving)
                self.assertEqual(res.state, '商店未确认' if moving else '普通商店')
                self.assertEqual(screen_test.SHOP_OPENING in res.warnings, moving)
                self.assertEqual(sum(m.lane == 'card' for m in res.marks), 6)
                refresh = next(m for m in res.marks if m.text.startswith('刷新'))
                self.assertEqual(refresh.color, screen_test.AMBER if disabled else screen_test.BLUE)
                self.assertEqual(res.refresh_point, (1801,742))
                self.assertEqual((cfg.click_x,cfg.click_y), (1801,742))


if __name__ == '__main__':
    unittest.main()
