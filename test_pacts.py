"""Pact counter and simulated horizontal scrolling. No real input backend."""
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

import cv2
import numpy as np
import coin_probe
import core
import pacts
from reward_bench import Layout


TOP = {'精准':363, '炎':744, '维多利亚':864, '灵巧':984, '奥术':999, '远见':999}
SECOND = {'投资人':135}


def strips():
    # Two player-provided HUD strips, preserving native position and clipping.
    bars=np.zeros((2,120,1920,3),np.uint8)
    with np.load(Path(__file__).parent/'tests/pacts215.npz',allow_pickle=False) as z:
        bars[:,:,544:1360]=z['bars']
    return bars


class PactReader(unittest.TestCase):
    def test_real_counters_and_truncated_last_label(self):
        a,b=strips()
        self.assertEqual(pacts.read(a),TOP)
        self.assertEqual(pacts.read(b),SECOND)
        self.assertNotIn("投资人",pacts.read(a))

    def test_scaled_partial_reads_never_invent_values(self):
        for bar,truth in zip(strips(),(TOP,SECOND)):
            for scale in (.667,.75,4/3,2):
                result=pacts.read(cv2.resize(bar,None,fx=scale,fy=scale))
                self.assertLessEqual(result.items(),truth.items())
                if scale>=1:
                    self.assertEqual(result,truth)

    def test_missing_disc_or_digits_is_unknown(self):
        a,b=strips()
        a[:60]=0
        self.assertEqual(pacts.read(a),{})
        b[60:86]=0
        self.assertEqual(pacts.read(b),{})
        self.assertIsNone(pacts.number(np.zeros((22,56,3),np.uint8)))
        self.assertIsNone(pacts.number(np.zeros((21,55,3),np.uint8)))

    def test_goal_requires_repeat_and_keeps_remaining_targets(self):
        state=pacts.Progress({'远见':999,'奥术':999})
        self.assertEqual(state.weight('逻各斯'),2)
        self.assertFalse(state.observe({'远见':999,'奥术':999}))
        self.assertEqual(state.values,{})
        self.assertFalse(state.observe({'远见':999,'奥术':700}))
        self.assertEqual(state.weight('逻各斯'),1)
        self.assertEqual(state.weight('霜叶'),0)
        self.assertFalse(state.observe({'远见':900,'奥术':700}))
        self.assertFalse(state.observe({'远见':900}))
        self.assertEqual(state.values,{'远见':999,'奥术':700})
        self.assertEqual(state.missing,1)
        self.assertFalse(state.observe({'奥术':999}))
        self.assertEqual(state.missing,0)
        self.assertTrue(state.observe({'奥术':999}))
        self.assertEqual(state.weight('逻各斯'),0)
        self.assertFalse(pacts.Progress({}).observe({}))


class Pages:
    def __init__(self):
        first,other=strips()
        # Simulate a 3-icon move at the page boundary. The newly visible labels
        # are copied from the second real strip, not drawn as synthetic text.
        second=np.zeros_like(first)
        second[:,544:1030]=first[:,868:1354]
        second[:,1030:1246]=other[:,852:1068]
        self.pages=(first,second)
        self.current=0
        self.drags=[]
        self.full=np.zeros((1080,1920,3),np.uint8)
        self.layout=Layout((30,42),(1920,1080))

    def grab(self,box):
        if box==(30,42,1920,1080):
            return self.full
        if box==(30,112,1920,120):
            return self.pages[self.current]
        raise AssertionError(f'Unexpected capture outside shop/strip: {box}')

    def drag(self,x,y,x2,y2,**kw):
        if y!=157 or y2!=157 or not 640<=x<=1340 or not 640<=x2<=1340:
            raise AssertionError('drag outside the pact strip')
        self.drags.append(x2-x)
        self.current=int(x2<x)

    def click(self,*a):
        raise AssertionError('scanning cannot purchase, sell or refresh')

    key_tap=click


class PactScroll(unittest.TestCase):
    def setUp(self):
        self.b=Pages()
        self.engine=Mock(backend=self.b)
        self.engine._reward_guard.return_value=True
        self.engine._stop_event.wait.return_value=False
        self.cfg=core.ClickerConfig(region_left=361,region_top=800,region_width=1313,region_height=279)
        self.shop=self.enterContext(patch.object(coin_probe,'shop_visible',return_value=True))
        self.detail=self.enterContext(patch.object(coin_probe,'detail_visible',return_value=False))
        self.reward=self.enterContext(patch.object(core,'find_reward_option_centers',return_value=[]))

    def run_scan(self,*names):
        result=pacts.scan(self.engine,self.cfg,self.b.layout,set(names))
        self.engine._read_money.assert_not_called()
        return result

    def test_visible_needs_no_drag(self):
        self.assertEqual(self.run_scan('远见','炎'),TOP)
        self.assertEqual(self.b.drags,[])

    def test_hidden_page_and_restore(self):
        result=self.run_scan('投资人','奥术')
        self.assertEqual(result,TOP|SECOND)
        self.assertEqual(self.b.current,0)
        self.assertLess(self.b.drags[0],0)
        self.assertGreater(self.b.drags[-1],0)

    def test_missing_pact_scan_is_bounded(self):
        self.assertNotIn('叙拉古',self.run_scan('叙拉古'))
        self.assertLessEqual(len(self.b.drags),7*3)
        self.assertEqual(self.b.current,0)

    def test_interrupted_or_unfocused(self):
        self.engine._reward_guard.return_value=False
        with self.assertRaises(InterruptedError):
            self.run_scan('投资人')
        self.engine._reward_guard.return_value=True
        self.engine._stop_event.wait.return_value=True
        with self.assertRaises(InterruptedError):
            self.run_scan('投资人')
        self.assertFalse(self.b.drags)

    def test_no_drag_from_unknown_screen(self):
        for gate,bad,good in ((self.shop,False,True),(self.detail,True,False),
                              (self.reward,[(0,0)]*3,[])):
            gate.return_value=bad
            with self.assertRaises(RuntimeError):
                self.run_scan('投资人')
            gate.return_value=good
        self.b.pages[0][:]=0
        with self.assertRaises(RuntimeError):
            self.run_scan('远见')
        self.assertEqual(self.b.drags,[])

    def test_changing_pact_count_is_not_accepted(self):
        with patch.object(pacts,'read',side_effect=[{'远见':995},{'远见':999}]):
            self.assertNotIn('远见',self.run_scan())
