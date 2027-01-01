"""End-to-end drag decisions with a virtual clock and recorded indicator templates."""
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import core
import test_last_coin
import test_reward
from test_flow import snapshot


class FastDrag(unittest.TestCase):
    def setUp(self):
        f=test_last_coin.LastCoin()
        f.setUp()
        self.case=f
        self.b=f.b
        self.cfg=f.cfg
        self.cfg.coin_fast_drag=True
        self.calls=[]
        self.b.grab_shop=f.visible
        self.real=self.b.drag
        def drag(*a,**kw):
            self.calls.append(kw)
            self.real(*a,**kw)
        self.b.drag=drag

    def test_toggle_preserves_saved_timings(self):
        self.assertTrue(self.cfg.clone().coin_fast_drag)
        self.assertFalse(core.ClickerConfig.from_dict({}).coin_fast_drag)
        self.assertTrue(self.case.run_drag())
        self.assertAlmostEqual(sum(self.case.waited),.32)
        self.assertEqual(len(self.calls),1)
        params=self.calls[0]
        self.assertEqual([params[k] for k in ('hold_ms','steps','step_ms','settle_ms','release_hold_ms')],[85,8,15,40,75])
        self.assertIs(params['stop_event'],self.case.e._stop_event)
        self.assertEqual(params['target_window'],'game')
        self.assertTrue(params['fast_adjust'])
        self.assertEqual(self.cfg.coin_after_drag_ms,350)
        self.assertFalse(self.b.clicks)

    def test_five_in_sequence(self):
        self.b.coins=set(range(5))
        self.assertTrue(self.case.run_drag())
        self.assertEqual(sorted(i for i,_ in self.b.moves),list(range(5)))
        self.assertFalse(self.b.clicks)
        self.assertEqual(self.case.e._fund_guard.coin.call_count,5)
        self.assertTrue(all(c['fast_adjust'] for c in self.calls))

    def test_slow_release_never_double_drags(self):
        def delayed(*args,**kw):
            self.calls.append(kw)
            self.real(*args,**kw)
            self.b.coins={1}
        self.b.drag=delayed
        def read(box):
            if sum(self.case.waited)>.33:self.b.coins.clear()
            return self.case.visible(box)
        self.b.grab_shop=read
        self.assertTrue(self.case.run_drag())
        self.assertEqual(len(self.calls),1)
        self.case.e._fund_guard.coin.assert_called_once()

    def test_failure_falls_back_for_same_coin(self):
        def missed(*args,**kw):
            self.calls.append(kw)
            self.real(*args,**kw)
            if len(self.calls)==1:self.b.coins={1}
        self.b.drag=missed
        self.assertTrue(self.case.run_drag())
        self.assertEqual(len(self.calls),2)
        self.assertNotIn('fast_adjust',self.calls[-1])
        self.assertEqual(self.calls[-1]['steps'],self.cfg.coin_drag_steps)
        self.case.e._fund_guard.coin.assert_called_once()

    def test_shift_and_occlusion_do_not_credit(self):
        def changed(*args,**kw):
            self.real(*args,**kw)
            self.b.coins={3}
        self.b.drag=changed
        with self.assertRaisesRegex(RuntimeError,'格位'):
            self.case.run_drag()
        self.case.e._fund_guard.coin.assert_not_called()

    def test_uncertain_last_slot_without_credit_blocks_sale(self):
        self.b.normal[542:669,786:1372]=[150,150,150]
        with self.assertRaisesRegex(RuntimeError,'未确认空格或到账'):
            self.case.run_drag()
        self.case.e._fund_guard.coin.assert_not_called()
        self.assertFalse(self.b.clicks)

    def test_stop_in_win32_backend(self):
        self.b.drag=Mock(side_effect=InterruptedError())
        self.assertFalse(self.case.run_drag())
        self.case.e._fund_guard.coin.assert_not_called()

    def test_incomplete_grab(self):
        self.b.grab_shop=lambda rect:self.case.visible(rect)[:-1]
        with self.assertRaisesRegex(RuntimeError,'截图不完整'):
            self.case.run_drag()
        self.assertFalse(self.calls)

    def test_moved_before_drop(self):
        def move(*args,**kw):
            self.b.client_origin=lambda _:(3,10)
            self.real(*args,**kw)
        self.b.drag=move
        with self.assertRaisesRegex(RuntimeError,'窗口变化'):
            self.case.run_drag()
        self.assertFalse(self.b.moves)


class MergeCapture(unittest.TestCase):
    def setUp(self):
        c=test_reward.Workflow()
        c.setUp()
        self.cfg=c.cfg
        self.e=c.engine
        self.layout=Mock()
        self.e._reward_guard=Mock(return_value=True)
        self.e._reward_layout=Mock(return_value=self.layout)
        self.row=snapshot({1:2,4:2,8:5})
        self.masked=snapshot({1:2,4:2,8:5})
        self.masked.empty-= {3}
        self.e.session=SimpleNamespace(row=self.row,slots={1:'甲',4:'甲',8:'乙'},bound=True,names=['甲','乙'])

    def test_reuse_pre_click_frame_only(self):
        self.e._remember_purchase(self.cfg,0,self.row,self.layout)
        self.assertIs(self.e._purchase.initial,self.row)
        self.layout.capture.assert_not_called()

    def test_third_copy_needs_complete_pre_click_row(self):
        self.layout.capture.side_effect=[self.masked,self.row]
        self.e._remember_purchase(self.cfg,0,self.masked,self.layout)
        self.assertIs(self.e._purchase.initial,self.row)
        self.assertEqual(self.layout.capture.call_count,2)

    def test_unknown_slot_aborts_before_input(self):
        self.layout.capture.return_value=self.masked
        with self.assertRaisesRegex(RuntimeError,'遮挡'):
            self.e._remember_purchase(self.cfg,0,self.masked,self.layout)
        self.assertIsNone(self.e._purchase)
        self.assertEqual(self.layout.capture.call_count,2)

