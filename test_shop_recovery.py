import unittest
from unittest.mock import Mock,patch
from collections import Counter
from types import SimpleNamespace
import numpy as np
import shop_recovery as sr
from test_v212 import Shop,settings


class ShopRecovery(unittest.TestCase):
    def setUp(self):
        self.shop=Shop()
        self.e=Mock()
        self.e.session.stats=Counter()
        self.e.backend=self.shop
        self.e._reward_guard.return_value=True
        self.e._stop_event.wait.return_value=False
        self.cfg=settings()
        self.rect=self.cfg.region_tuple()
        self.rec=sr.Recovery()
        self.shop.click=Mock()

    def ready(self):
        return self.rec.ready(self.e,self.cfg,self.shop.layout,self.shop.grab(self.rect),self.rect)

    def collapsed(self):
        rgb=self.shop.frame
        rgb[:]=0
        tile=sr._anchor('expand')
        rgb[1005:1042,1753:1852,1:]=tile[:,:,None]

    def test_shop_recovers_only_once(self):
        original=self.shop.frame.copy()
        self.collapsed()
        self.assertFalse(self.ready())
        self.shop.click.assert_called_once_with(1801,1015)
        self.shop.frame=original
        self.assertTrue(self.ready())
        self.assertEqual(self.e.session.stats['恢复'],1)

    def test_detail_uses_blank_without_keys(self):
        self.collapsed()
        self.shop.frame[457:480,171:251]=sr._anchor('attack')[:,:,None]
        self.assertFalse(self.ready())
        self.shop.click.assert_called_once_with(1517,940)
        self.assertFalse(self.shop.keys)

    def test_never_click_drag_or_unknown(self):
        self.collapsed()
        with patch.object(sr.coin_feedback,'check',return_value=(True,True)):
            self.assertFalse(self.ready())
        self.shop.frame[:]=100
        for _ in range(16):
            self.assertFalse(self.ready())
        with self.assertRaisesRegex(RuntimeError,'持续'):
            self.ready()
        self.shop.click.assert_not_called()

    def test_reward_or_lost_focus_cannot_trigger_recovery(self):
        self.collapsed()
        with patch('core.find_reward_option_centers',return_value=[(1,2)]):
            self.assertFalse(self.ready())
        self.e._reward_guard.side_effect=[True,True,False]
        self.assertFalse(self.ready())
        self.shop.click.assert_not_called()

    def test_bounded_failures(self):
        self.collapsed()
        with patch('shop_recovery.monotonic') as clock:
            for i in (1,2):
                clock.return_value=i
                self.assertFalse(self.ready())
            clock.return_value=3
            with self.assertRaisesRegex(RuntimeError,'两次'):
                self.ready()
        self.assertEqual(self.shop.click.call_count,2)

    def test_unchanged_refresh(self):
        with patch('shop_recovery.monotonic') as clock:
            for n in range(3):
                clock.return_value=n*5
                self.assertTrue(self.ready())
                self.rec.refreshed()
                self.assertFalse(self.ready())
            clock.return_value=15
            with self.assertRaisesRegex(RuntimeError,'未变'):
                self.ready()

    def test_changed_refresh(self):
        self.assertTrue(self.ready())
        self.rec.refreshed()
        self.shop.frame[880:1040,605:740]=255
        with patch('shop_recovery.monotonic',return_value=10) as tick:
            self.assertFalse(self.ready())
            tick.return_value=10.05
            self.assertTrue(self.ready())
        self.assertEqual(self.rec._tries,0)
