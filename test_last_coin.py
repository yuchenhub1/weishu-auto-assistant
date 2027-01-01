"""Timing and false-empty regressions for ordinary coin drags, without game input."""
import unittest
from unittest.mock import Mock, patch
import test_catalog


class LastCoin(unittest.TestCase):
    def setUp(self):
        case=test_catalog.CatalogTest()
        case.setUp()
        self.b, self.e, self.cfg = case.b, case.e, case.cfg
        self.refs=test_catalog.builtins()
        self.b.coins={1}
        self.b.normal[542:669,786:1372]=[202,185,171]
        self.waited=[]
        self.frames=0
        self.logs=[]
        self.e._log=self.logs.append
        self.e._fund_guard.coin=Mock()
        self.e._stop_event.wait=self.wait
        self.b.grab_shop=self.shop
        self.grab=self.b.grab
        self.b.grab=self.visible

    def wait(self,t):
        if self.b.moves:
            self.waited.append(t)
        return self.e._stop_event.is_set()

    def visible(self,rect):
        img=self.grab(rect).copy()
        if self.b.state=='normal':
            x,y,w,h=rect
            for i in self.b.coins:
                l,t=786+56+117*i-28-x,580-y
                if 0<=l<=w-56 and 0<=t<=h-56:
                    img[t:t+56,l:l+56]=self.refs[-1].rgb
        return img

    def shop(self,rect):
        self.frames+=1
        return self.visible(rect)

    def run_drag(self):
        return self.e._use_equipment_coins(self.cfg,self.refs,700,685,Mock(),economy=True)

    def test_immediate_clear(self):
        self.assertTrue(self.run_drag())
        self.assertAlmostEqual(sum(self.waited),.51)
        self.assertEqual(self.frames,2)
        self.assertFalse(self.b.clicks)
        self.e._fund_guard.coin.assert_called_once()

    def test_delayed_normal_restarts_confirmation(self):
        def animation(rect):
            rgb=self.shop(rect)
            if self.frames in (1,3):
                rgb[:]=0
            return rgb
        self.b.grab_shop=animation
        self.assertTrue(self.run_drag())
        self.assertEqual(self.frames,5)
        self.assertFalse(self.b.clicks)

    def test_coin_returns_on_second_check(self):
        def reappear(rect):
            if self.frames==1:
                self.b.coins={1}
            return self.shop(rect)
        self.b.grab_shop=reappear
        self.assertTrue(self.run_drag())
        self.assertEqual([slot for slot,_ in self.b.moves],[1,1])
        self.e._fund_guard.coin.assert_called_once()
        self.assertFalse(self.b.clicks)

    def test_hidden_needs_two_credits(self):
        self.cfg.money_region_left,self.cfg.money_region_top=1788,808
        self.cfg.money_region_width,self.cfg.money_region_height=44,26
        self.e._coin_digits=Mock()
        self.b.normal[542:669,786:1372]=[65,65,65]
        readings=[(35,.97),(37,.96),None,(37,.95),(37,.96)]
        with patch('core.read_money_amount',side_effect=readings):
            self.assertTrue(self.run_drag())
        self.assertEqual(self.frames,4)
        self.e._fund_guard.coin.assert_called_once()
        self.assertFalse(self.b.clicks)

    def test_no_recovered_shop_no_sale(self):
        self.b.normal[704:749,1508:1695]=0
        with self.assertRaisesRegex(RuntimeError,'商店未恢复'):
            self.run_drag()
        self.e._fund_guard.coin.assert_not_called()

    def test_focus_loss(self):
        def lose_focus(rect):
            self.b.active=False
            return self.shop(rect)
        self.b.grab_shop=lose_focus
        with self.assertRaisesRegex(RuntimeError,'失焦'):
            self.run_drag()
        self.e._fund_guard.coin.assert_not_called()

    def test_f9_stops_wait(self):
        def stop(rect):
            self.e._stop_event.set()
            return self.shop(rect)
        self.b.grab_shop=stop
        self.assertFalse(self.run_drag())
        self.e._fund_guard.coin.assert_not_called()

    def test_last_of_three_only(self):
        self.b.coins={0,1,4}
        self.assertTrue(self.run_drag())
        self.assertEqual(len(self.b.moves),3)
        self.assertEqual(self.frames,2)
        self.assertEqual(self.e._fund_guard.coin.call_count,3)
        self.assertFalse(self.b.clicks)
