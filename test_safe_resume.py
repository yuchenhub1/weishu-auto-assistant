"""Read-only rechecks on synthetic frames. No game capture or OS input."""
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import coin_probe
import core
import game_ui
import run_session
import safe_resume
import shop_recovery
import viewport
from front_library import Match
from test_coin_feedback import fixture
from test_funds214 import T, render
from test_regions217 import scene
from test_reward import scene as bench_scene
from test_v212 import Shop, settings


SHOP = '持续无法确认商店，已停止。请检查拖动、弹窗或游戏状态。'
FUNDS = '连续无法读取资金，已停止。请检查资金数字区域。'
BENCH = '备战区格位不稳定，已停止。'
SCALE = '游戏 UI 变化后无法确认六卡边界。请重新截图检查商店标定。'


class SafeResume(unittest.TestCase):
    def setUp(self):
        cfg = self.cfg = settings()
        cfg.strategy = {'recovery': True}
        cfg.money_region_width, cfg.money_region_height = 45, 23
        cfg.game_ui_mode = 'auto'
        token = game_ui.active.set((90,1920))
        self.addCleanup(game_ui.active.reset, token)
        self.ui = game_ui.ScaleGuard('auto')
        b = self.b = Shop()
        self.layout = b.layout
        b.held = {2:0}
        b.frame = scene(90)
        b.frame[704:749,1508:1695] = coin_probe._anchor()[:,:,None]
        b.frame[806:833,1788:1833] = render(35)
        b.frame[579:759,280:1498] = bench_scene(b.held)
        b.grab_shop = Mock(side_effect=lambda _: b.frame.copy())
        b.click = b.key_tap = b.drag = b.move_cursor = Mock(side_effect=AssertionError('input'))
        e = self.e = core.Engine(cfg, b)
        e._stop_event.wait = Mock(side_effect=lambda _: e._stop_event.is_set())
        e.front_library = Mock()
        e.front_library.match.return_value = Match('A',7,15,.8)
        e._fund_guard.balance = 35
        s = self.s = e.session = run_session.Session(e,cfg,[0],[0],['A'],{})
        s.record_initial(b.layout.capture(b).recognize(e.front_library))
        s.protected.add(2)
        e.front_library.match.reset_mock()
        self.assertTrue(s.recovery._watch(e, shop_recovery._signature(b.grab(cfg.region_tuple()))))
        self.safe = safe_resume.Checkpoint(e,cfg,T,self.ui)
        self.safe.mark(self.layout)

    def tearDown(self):
        self.b.click.assert_not_called()

    def recover(self, reason=SHOP):
        return self.safe.recover(self.layout,RuntimeError(reason))

    def test_two_independent_reads_no_session_or_balance_reset(self):
        row = self.s.row
        funds = self.e._fund_guard
        self.s.refreshes = 5
        self.ui._next = 80.
        with patch.object(core,'read_funds',wraps=core.read_funds) as read:
            self.assertTrue(self.recover(FUNDS))
        self.assertEqual(read.call_count,2)
        self.assertIsNot(read.call_args_list[0].args[0],read.call_args_list[1].args[0])
        self.assertEqual(self.b.grab_shop.call_count,2)
        self.assertEqual(self.e.front_library.match.call_count,2)
        self.assertIs(self.s,self.e.session)
        self.assertIs(row,self.s.row)
        self.assertIs(funds,self.e._fund_guard)
        self.assertEqual(funds.balance,35)
        self.assertEqual(self.s.protected,{2})
        self.assertEqual(self.s.refreshes,5)
        self.assertEqual(self.s.stats['恢复'],1)
        self.assertTrue(self.s.recovery._settling)
        self.assertEqual(self.ui._next,0.)

    def test_interrupted_streak_restarts_all_checks(self):
        frames = [self.b.frame.copy() for _ in range(6)]
        frames[1][:] = 0
        frames[3][806:833,1788:1833] = 0
        self.b.grab_shop.side_effect = frames
        self.assertTrue(self.recover(BENCH))
        self.assertEqual(self.b.grab_shop.call_count,6)

    def test_partial_scale_vanishes_then_reappears(self):
        blank = self.b.frame.copy()
        blank[850:,361:1674] = 0
        self.b.grab_shop.side_effect = [blank,self.b.frame.copy(),self.b.frame.copy()]
        self.assertTrue(self.recover(SCALE))
        self.assertEqual(self.b.grab_shop.call_count,3)

    def test_one_buffer_cannot_cast_two_votes(self):
        self.b.grab_shop.side_effect = lambda _: self.b.frame
        self.assertFalse(self.recover())
        self.assertFalse(self.s.stats['恢复'])

    def test_disabled_or_missing_baseline_never_captures(self):
        self.cfg.strategy['recovery'] = False
        self.assertFalse(self.recover())
        self.cfg.strategy['recovery'] = True
        self.safe.invalidate()
        self.assertFalse(self.recover())
        self.b.grab_shop.assert_not_called()

    def test_exhaustion_cannot_retry_without_a_new_checkpoint(self):
        self.b.frame[:] = 0
        self.assertFalse(self.recover())
        self.assertFalse(self.recover())
        self.assertEqual(self.b.grab_shop.call_count,6)
        self.assertEqual(self.e._stop_event.wait.call_count,6)

    def test_run_cap_survives_new_checkpoints(self):
        for _ in range(3):
            self.safe.mark(self.layout)
            self.assertTrue(self.recover())
        self.safe.mark(self.layout)
        self.assertFalse(self.recover())
        self.assertEqual(self.s.stats['恢复'],3)

    def test_no_transactions_focus_or_balance_errors(self):
        for err in (RuntimeError('购买后未找到晋升选项，停止以免误卖。'),
                    RuntimeError('资金异常跳变，已停止。'),RuntimeError('投放未确认'),
                    RuntimeError('备战区与购买和出售记录不符，可能发生手动调整，暂停清仓和购买。'),
                    RuntimeError('未确认原格变空，已停止，不重复出售。'),
                    RuntimeError('商店连续三次刷新后卡面未变，已停止。请检查冻结、资金和刷新坐标。'),
                    core.RewardSaleInterrupted(SHOP), ValueError(FUNDS), RuntimeError(SHOP+'其他')):
            self.assertFalse(self.safe.recover(self.layout,err))
        self.b.grab_shop.assert_not_called()

    def test_busy_flags_never_probe_even_for_matching_diagnostics(self):
        for obj, key, value in (
                (self.s,'pending',0),(self.s,'promotion',(0,2)),(self.s,'selling',0),
                (self.s,'new_slot',2),
                (self.s,'merge_candidate',()),(self.s,'_prepared_purchase',()),
                (self.s.planner,'pending',0),(self.s,'last_attempt',True),
                (self.e,'_episode',object()),(self.s.recovery,'_corrections',1),
                (self.s.recovery,'_tries',1),(self.s.recovery,'_after_correction',123.),
                (self.s.recovery,'_candidate',object()),(self.e._fund_guard,'_candidate',(35,.9)),
                (self.e._fund_guard,'_failures',1),(self.e._fund_guard,'_high',2),
                (self.e,'_purchase',SimpleNamespace(layout=self.layout,valid=lambda _:True))):
            self.safe.mark(self.layout)
            with self.subTest(key=key), patch.object(obj,key,value):
                self.assertFalse(self.recover())
        self.safe.mark(self.layout)
        with patch.object(self.e,'_cycle',SimpleNamespace(coins_settled=True),create=True):
            self.assertFalse(self.recover())
        self.safe.mark(self.layout)
        self.s.recovery.refreshed()
        self.assertFalse(self.recover())
        self.b.grab_shop.assert_not_called()

    def test_lost_focus_or_moved_or_resized_during_capture(self):
        for attr, value in (('active',False),('client_origin',lambda _: (3,0)),
                            ('client_size',lambda _: (1280,720))):
            old = getattr(self.b,attr)
            def change(_):
                setattr(self.b,attr,value)
                return self.b.frame.copy()
            self.safe.mark(self.layout)
            self.b.grab_shop.side_effect = change
            self.assertFalse(self.recover())
            setattr(self.b,attr,old)
        self.assertEqual(self.b.grab_shop.call_count,3)

    def test_stop_during_second_capture(self):
        def capture(_):
            if self.b.grab_shop.call_count==2:
                self.e.request_stop()
            return self.b.frame.copy()
        self.b.grab_shop.side_effect = capture
        self.assertFalse(self.recover())
        self.assertFalse(self.s.stats['恢复'])

    def test_wrong_name_or_identity_or_weak_match(self):
        for hit in (Match('B',7,18,.8),Match('A',9,15,.8),Match('A',7,4,.8)):
            self.safe.mark(self.layout)
            self.e.front_library.match.return_value = hit
            self.assertFalse(self.recover())
        self.assertEqual(self.s.slots,{2:'A'})
        self.assertEqual(self.s._models,{2:7})

    def test_replaced_session_or_changed_protection_rejected(self):
        with patch.object(self.e,'session',Mock()):
            self.assertFalse(self.recover())
        self.safe.mark(self.layout)
        self.s.protected.clear()
        self.assertFalse(self.recover())
        self.b.grab_shop.assert_not_called()

    def test_unknown_income_and_transaction_allowance_are_not_balance_evidence(self):
        self.b.frame[806:833,1788:1833] = render(36)
        self.assertFalse(self.recover(FUNDS))
        self.safe.mark(self.layout)
        self.e._fund_guard.coin()
        self.assertFalse(self.recover(FUNDS))
        self.assertEqual(self.b.grab_shop.call_count,1)
        self.assertEqual(self.e._fund_guard.balance,35)

    def test_completed_refresh_does_not_spend_or_relearn(self):
        self.e._fund_guard.refresh()
        self.b.frame[806:833,1788:1833] = render(34)
        self.assertFalse(self.recover(FUNDS))
        self.b.grab_shop.assert_not_called()
        self.s.recovery.deal += 1
        self.safe.mark(self.layout)
        self.assertTrue(self.recover(FUNDS))
        self.assertEqual(self.e._fund_guard.balance,35)
        self.assertEqual(self.e._fund_guard._low,-1)

    def test_completed_purchase_keeps_authorizations_without_rerecording(self):
        self.s.new_slot = 2
        self.s.purchased_slots.add(2)
        self.s.ordinary.add(2)
        self.safe.mark(self.layout)
        self.assertTrue(self.recover())
        self.assertEqual((self.s.new_slot,self.s.purchased_slots,self.s.ordinary,self.s.protected),
                         (2,{2},{2},{2}))

    def test_reward_or_coin_ui_veto(self):
        with patch.object(core,'reward_pending',return_value=True):
            self.assertFalse(self.recover())
        self.safe.mark(self.layout)
        with patch('coin_feedback.interaction',return_value=(True,False,True)):
            self.assertFalse(self.recover())
        self.assertEqual(self.b.grab_shop.call_count,2)

    def test_changed_deal_and_wrong_ui_are_not_auto_accepted(self):
        self.b.frame[825:1060,379:540] = 250
        self.assertFalse(self.recover())
        self.safe.mark(self.layout)
        self.b.frame[800:,:] = scene(100)[800:,:]
        self.assertFalse(self.recover())
        self.assertEqual(game_ui.active.get(),(90,1920))

    def test_same_title_other_window_or_process_never_authorizes(self):
        native = Mock()
        native.find_window.return_value = 55
        native.user32.GetForegroundWindow.return_value = 55
        native.foreground_pid.return_value = 77
        self.safe.native, self.safe.owner = native,(55,77)
        native.foreground_pid.return_value = 88
        self.assertFalse(self.recover())
        native.foreground_pid.return_value = 77
        self.safe.mark(self.layout)
        native.user32.GetForegroundWindow.return_value = 66
        self.assertFalse(self.recover())
        self.b.grab_shop.assert_not_called()

    def test_slow_observation_cannot_reopen_the_loop(self):
        with patch('safe_resume.monotonic',side_effect=[0.,.12,3.1]):
            self.assertFalse(self.recover())
        self.assertEqual(self.b.grab_shop.call_count,1)
        self.assertFalse(self.s.stats['恢复'])

    def test_failed_frame_and_prior_both_veto_without_becoming_votes(self):
        for prior in (True,False):
            self.safe.mark(self.layout)
            frame = viewport.Frame(self.b,self.layout)
            frame.prior = viewport.Frame(self.b,self.layout)
            (frame.prior if prior else frame).rgb = fixture(True,True)
            self.b.grab_shop.reset_mock()
            self.assertFalse(self.safe.recover(self.layout,RuntimeError(SHOP),frame))
            self.b.grab_shop.assert_not_called()
        self.safe.mark(self.layout)
        frame = viewport.Frame(self.b,self.layout)
        frame.prior = viewport.Frame(self.b,self.layout)
        self.b.grab_shop.reset_mock()
        self.assertTrue(self.safe.recover(self.layout,RuntimeError(FUNDS),frame))
        self.assertEqual(self.b.grab_shop.call_count,2)

    def test_old_pixels_from_either_frame_cannot_count_as_a_fresh_capture(self):
        for prior in (True,False):
            self.safe.mark(self.layout)
            frame = viewport.Frame(self.b,self.layout)
            frame.prior = viewport.Frame(self.b,self.layout)
            stale = (frame.prior if prior else frame).rgb
            self.b.grab_shop.side_effect = [self.b.frame.copy(),stale.view()]
            self.assertFalse(self.safe.recover(self.layout,RuntimeError(BENCH),frame))
            self.b.grab_shop.side_effect = lambda _: self.b.frame.copy()

    def test_selected_unit_is_not_a_temporary_obstruction(self):
        frame = viewport.Frame(self.b,self.layout)
        attack = shop_recovery._anchor('attack')
        h,w = attack.shape
        frame.rgb[430:430+h,145:145+w] = attack[:,:,None]
        self.assertEqual(shop_recovery.state(frame.rgb),'unknown')
        self.b.grab_shop.reset_mock()
        self.assertFalse(self.safe.recover(self.layout,RuntimeError(SHOP),frame))
        self.b.grab_shop.assert_not_called()
        self.safe.mark(self.layout)
        self.b.grab_shop.side_effect = [self.b.frame.copy(),frame.rgb]
        self.assertFalse(self.recover())
        self.assertEqual(self.b.grab_shop.call_count,2)

    def test_pending_or_new_fund_action_during_second_capture_vetoes(self):
        for obj,key,value in ((self.s,'pending',0),(self.s,'selling',0),
                              (self.s,'_prepared_purchase',()),(self.s,'promotion',(0,2)),
                              (self.e._fund_guard,'_high',6),(self.e._fund_guard,'balance',36)):
            self.safe = safe_resume.Checkpoint(self.e,self.cfg,T,self.ui)
            self.safe.mark(self.layout)
            before = getattr(obj,key)
            def capture(_):
                if self.b.grab_shop.call_count == 2:
                    setattr(obj,key,value)
                return self.b.frame.copy()
            self.b.grab_shop.reset_mock()
            self.b.grab_shop.side_effect = capture
            self.assertFalse(self.recover())
            self.assertEqual(self.b.grab_shop.call_count,2)
            setattr(obj,key,before)
        self.assertFalse(self.s.stats['恢复'])

    def test_idle_loop_discards_failure_and_rechecks_before_selection(self):
        engine = core.Engine(self.cfg,self.b)
        sessions = []
        ready = shop_recovery.Recovery.ready
        def observe(recovery,e,*args):
            sessions.append(e.session)
            if len(sessions)==2:
                raise RuntimeError(SHOP)
            return ready(recovery,e,*args)
        def done(*args,**kwargs):
            engine.request_stop('复测结束')
            return core.MatchResult(),None
        tpl = core.TemplateImage('A',np.zeros((24,24,3),np.uint8))
        library = MagicMock(names=['A'],views=[0],gameplay=None)
        library.match.return_value = Match('A',7,15,.8)
        now = 0.
        def wait(seconds):
            nonlocal now
            now += max(.002,seconds)
            if now>4:
                raise RuntimeError('模拟观察超时')
            return engine._stop_event.is_set()
        engine._stop_event.wait = wait
        with patch.object(core.front_library,'load',return_value=library), \
             patch.object(core,'load_templates',return_value=[tpl]*3), \
             patch.object(core,'load_body_template',return_value=SimpleNamespace(model_index=None)), \
             patch('sale_identity.preload',return_value=3), \
             patch.object(shop_recovery.Recovery,'ready',observe), \
             patch.object(run_session.Session,'choose',side_effect=done) as select, \
             patch.object(shop_recovery,'monotonic',lambda:now):
            engine.run()
        self.assertFalse(engine.state.last_error,engine.state.last_error)
        self.assertGreaterEqual(len(sessions),4)
        self.assertTrue(all(s is engine.session for s in sessions))
        self.assertEqual(engine.session.stats['恢复'],1)
        self.assertEqual(engine.session.slots,{2:'A'})
        self.assertGreaterEqual(self.b.grab_shop.call_count,6)
        select.assert_called_once()
