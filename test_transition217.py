"""Offline input vetoes during a reward reveal or a slow third-card capture."""
import unittest
from unittest.mock import Mock, patch
import numpy as np
import core
import test_shot217


def strip(height, hue):
    source=test_shot217.RewardScreens.shot(height,hue)
    return source[round(height*800/1080):round(height*1079/1080),
                  round(height*362/1080):round(height*1674/1080)]


class Transition(unittest.TestCase):
    def setUp(self):
        self.flash=strip(1080,48)
        self.steady=strip(1080,77)
        self.region=(362,800,1312,279)
        self.cfg=core.ClickerConfig(target_window='test',foreground_only=True,
            region_left=362,region_top=800,region_width=1312,region_height=279,
            click_x=1800,click_y=724,relative_to_window=True,
            reward_auto_sell=False,reward_confirm_delay_ms=0)
        b=self.b=Mock()
        b.client_origin.return_value=(0,0)
        b.client_size.return_value=(1920,1080)
        b.cursor_pos.return_value=(150,250)
        b.is_foreground.return_value=True
        self.e=core.Engine(self.cfg,b)
        self.e._stop_event.wait=Mock(return_value=False)

    def handle(self):
        return self.e._handle_reward_screen(self.cfg,self.flash,self.region,[])

    def test_flash_waits_until_two_strict_rows(self):
        empty=np.zeros_like(self.flash)
        self.b.grab.side_effect=[self.steady,self.flash,self.steady,self.steady,empty]
        observed=[]
        self.b.click.side_effect=lambda x,y:observed.append((self.b.grab.call_count,y))
        self.assertTrue(self.handle())
        self.assertEqual(len(observed),2)
        self.assertTrue(all(n==4 and 800<y<1080 for n,y in observed))

    def test_flash_timeout_does_not_select(self):
        self.b.grab.return_value=self.flash
        with self.assertRaisesRegex(core.RewardSaleInterrupted,'未连续确认'):
            self.handle()
        self.assertEqual(self.b.grab.call_count,12)
        self.b.click.assert_not_called()
        self.b.key_tap.assert_not_called()

    def test_stop_aborts_before_grab(self):
        self.e._stop_event.set()
        self.assertTrue(self.handle())
        self.b.grab.assert_not_called()
        self.b.click.assert_not_called()

    def test_focus_loss(self):
        self.b.is_foreground.return_value=False
        with self.assertRaisesRegex(core.RewardSaleInterrupted,'失焦'):
            self.handle()
        self.b.click.assert_not_called()

    def test_move_cancels_wait(self):
        self.b.client_origin.return_value=(120,12)
        with self.assertRaisesRegex(core.RewardSaleInterrupted,'窗口变化'):
            self.handle()
        self.b.click.assert_not_called()

    def test_native_low_res_strict_centres(self):
        centres=core.find_reward_option_centers(strip(720,77))
        self.assertEqual(len(centres),3)
        for (x,y),expected in zip(centres,(507,653,799)):
            self.assertLessEqual(abs(x-expected),2)
            self.assertLessEqual(abs(y-21),2)
        self.assertFalse(core.find_reward_option_centers(strip(720,48)))
        self.assertTrue(core.reward_pending(strip(720,48)))

    def test_late_purchase_requires_same_slot_and_price(self):
        raw=np.zeros_like(self.steady)
        candidate=core.MatchResult(.93,200,120)
        def valid(rgb):
            return self.e._same_purchase(rgb,rgb,candidate,None,.85,3,True)
        with patch('core.match_purchase',return_value=candidate) as match,patch(
                'shop_prices.price',return_value=3) as price:
            self.assertFalse(valid(self.flash))
            self.assertFalse(valid(self.steady))
            match.assert_not_called()
            self.assertTrue(valid(raw))
            price.return_value=4
            self.assertFalse(valid(raw))
            price.return_value=3
            for score,x,y in [(.8,200,120),(.98,420,120),(.94,200,200)]:
                match.return_value=core.MatchResult(score,x,y)
                self.assertFalse(valid(raw))
