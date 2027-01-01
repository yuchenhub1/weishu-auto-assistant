"""Bound the observation of a static rank badge. All frames are in memory."""
import unittest
from unittest.mock import Mock

import numpy as np

import coin_passive
from test_coin_vision import builtins


class CoinObservation218(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = builtins()

    def frame(self, step, *, shift=0, glow=False, centre=False):
        img = np.full((127,586,3),(202,185,171),np.uint8)
        # Slight flicker at the foot of the badge keeps the whole area from
        # being a pixel-identical still. The blue stripe itself stays fixed.
        x = 38+shift
        img[51:77,x:x+7] = (36,154,222)
        img[72:82,48:60] = (172+step%2*16,166+step%2*16,145)
        if glow:
            img[51:65,52:65] = (255,248,186)
        if centre:
            img[49:73,54:61] = (36,154,222)
        return img

    def run_scan(self, frames, **opts):
        capture = Mock(side_effect=frames)
        result = coin_passive.scan(capture,self.templates,.70,lambda _:False,**opts)
        return result,capture.call_count

    def test_static_side_marker_limits_retries_without_clearing(self):
        result,count = self.run_scan([self.frame(i) for i in range(8)])
        self.assertEqual(count,3)
        self.assertEqual(result.uncertain,{0})
        self.assertNotIn(0,result.empty)
        self.assertFalse(result.points)

    def test_two_matching_frames_can_hide_a_late_coin(self):
        clear = self.frame(0)
        clear[38:94,28:84] = self.templates[-1].rgb
        result,count = self.run_scan([self.frame(0),self.frame(1),clear,clear])
        self.assertEqual(count,4)
        self.assertEqual(len(result.points),1)
        self.assertNotIn(0,result.empty)

    def test_moving_marker_and_glare_keep_full_observation(self):
        for opts in ({'glow':True},{'centre':True},{'shift':15}):
            with self.subTest(condition=opts):
                result,count = self.run_scan([self.frame(i,**opts) for i in range(8)])
                self.assertEqual(count,8)
                self.assertEqual(result.uncertain,{0})
        result,count = self.run_scan([self.frame(i,shift=i%2*2) for i in range(8)])
        self.assertEqual(count,8)
        self.assertIn(0,result.uncertain)

    def test_never_shorten_release_or_visible_coin_scan(self):
        frames = [self.frame(i) for i in range(8)]
        result,count = self.run_scan(frames,selected=0)
        self.assertEqual(count,8)
        self.assertIn(0,result.uncertain)
        for frame in frames:
            frame[38:94,145:201] = self.templates[-1].rgb
        result,count = self.run_scan(frames)
        self.assertEqual(count,8)
        self.assertEqual([x*5//586 for x,_,_ in result.points],[1])
        self.assertIn(0,result.uncertain)

    def test_history_is_per_scan_and_stop_still_interrupts(self):
        frames = [self.frame(i) for i in range(8)]
        self.assertEqual(self.run_scan(frames)[1],3)
        capture = Mock(side_effect=frames)
        with self.assertRaises(InterruptedError):
            coin_passive.scan(capture,self.templates,.70,Mock(side_effect=[False,True]))
        self.assertEqual(capture.call_count,2)


class CoinShopGuard218(unittest.TestCase):
    """A stable crop alone cannot prove the board is in its shop position."""

    def setUp(self):
        from test_last_coin import LastCoin
        self.f = LastCoin()
        self.f.setUp()

    def assert_no_input(self):
        self.assertFalse(self.f.b.moves or self.f.b.clicks)
        self.f.e._fund_guard.coin.assert_not_called()

    def test_missing_shop_blocks_even_with_two_coin_hits(self):
        self.f.b.normal[704:749,1508:1695] = 0
        with self.assertRaisesRegex(RuntimeError,'商店'):
            self.f.run_drag()
        self.assert_no_input()

    def test_detail_fade_in_while_freeze_is_still_visible(self):
        import coin_feedback
        import coin_probe
        import shop_recovery
        image = self.f.b.normal
        label = shop_recovery._anchor('attack')
        h,w = label.shape
        image[430:430+h,145:145+w] = label[:,:,None]
        self.assertTrue(coin_probe.shop_visible(image))
        self.assertFalse(any(coin_feedback.interaction(image)))
        self.assertEqual(shop_recovery.state(image),'unknown')
        with self.assertRaises(RuntimeError):
            self.f.run_drag()
        self.assert_no_input()

    def test_focus_loss_during_final_full_frame_cancels_before_drag(self):
        def read(box):
            rgb = self.f.visible(box)
            if box==(0,0,1920,1080):
                self.f.b.active = False
            return rgb
        self.f.b.grab = read
        with self.assertRaisesRegex(RuntimeError,'失焦'):
            self.f.run_drag()
        self.assert_no_input()

    def test_shifted_freeze_at_100_percent_without_detail(self):
        import cv2
        import coin_probe
        import game_ui
        image = self.f.b.normal
        image[704:749,1508:1695] = 0
        anchor = cv2.resize(coin_probe._anchor(),None,fx=100/90,fy=100/90)
        h,w = anchor.shape
        image[645:645+h,1450:1450+w] = anchor[:,:,None]
        token = game_ui.active.set((100,1920))
        try:
            self.assertTrue(self.f.run_drag())
        finally:
            game_ui.active.reset(token)
        self.assertEqual(len(self.f.b.moves),1)
        self.assertFalse(self.f.b.clicks)
        self.f.e._fund_guard.coin.assert_called_once()


if __name__ == '__main__':
    unittest.main()
