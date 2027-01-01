"""Deterministic speed profiles with a fake clock and synthetic shop rows."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from adaptive_speed import Controller, MODES
from shop_recovery import Recovery
import core
from test_refresh217 import Replay


class Profiles(unittest.TestCase):
    def test_manual_is_unchanged_and_fixed_profiles_do_not_drift(self):
        self.assertEqual(Controller().mode, 'manual')
        self.assertEqual(Controller('old-setting').mode, 'manual')
        for mode in ('manual', 'fast', 'standard', 'safe'):
            with self.subTest(mode=mode):
                controller = Controller(mode)
                for _ in range(12):
                    controller.anomaly('未确认')
                    controller.observe('refresh', .1)
                self.assertEqual(controller.level, mode)
                self.assertEqual(controller.label, MODES[mode])
                for kind, value in [('refresh', .140), ('detect', .080), ('purchase', .301),
                                    ('coin', .350), ('settle', .035)]:
                    self.assertGreaterEqual(controller.delay(kind, value), value)
                    if mode == 'manual':
                        self.assertEqual(controller.delay(kind, value), value)

    def test_no_profile_trims_user_limits(self):
        for kind in ('refresh', 'detect', 'purchase', 'coin', 'settle'):
            for base in (0., .01, .14, .45, 2., 60.):
                fast, standard, safe = (Controller(m).delay(kind, base)
                                        for m in ('fast', 'standard', 'safe'))
                self.assertTrue(base <= fast < standard < safe)
                self.assertEqual(Controller('auto').delay(kind, base), standard)

    def test_two_slow_responses_then_eight_healthy_for_each_step(self):
        messages = []
        controller = Controller('auto', messages.append)
        controller.observe('purchase', 1.1)
        self.assertEqual(controller.level, 'standard')
        controller.observe('coin', 1.2)
        self.assertEqual(controller.level, 'safe')
        for initial, target in [('safe', 'standard'), ('standard', 'fast')]:
            for _ in range(7):
                controller.observe('refresh', .12)
            self.assertEqual(controller.level, initial)
            controller.observe('coin', .35)
            self.assertEqual(controller.level, target)
        controller.anomaly('核验失败')
        self.assertEqual(controller.level, 'fast')
        controller.observe('refresh', .4)
        self.assertEqual(controller.level, 'standard')
        self.assertEqual(len(messages), 4)
        self.assertIn('保守', messages[0])
        controller.reset()
        self.assertEqual(controller.level, 'standard')
        self.assertFalse(controller._recent)

    def test_slow_purchases_are_not_hidden_by_fast_refreshes(self):
        controller = Controller('auto')
        controller.observe('purchase', .9)
        for _ in range(5):
            controller.observe('refresh', .08)
        controller.observe('purchase', .95)
        self.assertEqual(controller.level, 'safe')

    def test_normal_responses_select_standard_not_fast(self):
        controller = Controller('auto')
        for _ in range(8):
            controller.observe('refresh', .21)
        self.assertEqual(controller.level, 'standard')
        for _ in range(8):
            controller.observe('refresh', .1)
        self.assertEqual(controller.level, 'fast')
        for _ in range(3):
            controller.observe('purchase', .60)
        self.assertEqual(controller.level, 'standard')

    def test_bad_timers_and_user_coin_hold_do_not_signal_lag(self):
        controller = Controller('auto')
        for elapsed in (0., -1., float('inf'), float('nan')):
            controller.observe('refresh', elapsed)
        self.assertFalse(controller._recent)
        for _ in range(8):
            controller.observe('coin', 2.18, waited=2.)
        self.assertEqual(controller.level, 'fast')


class ShopTiming(unittest.TestCase):
    def test_auto_relearns_after_sudden_speedup(self):
        a = np.zeros((36, 120), np.uint8)
        for mode in ('manual', 'auto'):
            recovery = Recovery(Controller(mode))
            with patch('shop_recovery.monotonic', return_value=1.) as now:
                self.assertTrue(recovery._watch(None, a))
                recovery._arrival = .52
                recovery.refreshed()
                now.return_value += .10
                self.assertFalse(recovery._watch(None, a+120))
                now.return_value += .05
                self.assertTrue(recovery._watch(None, a+120))
                if mode == 'auto':
                    self.assertIsNone(recovery._arrival)
                else:
                    self.assertAlmostEqual(recovery._arrival, .10)

    def test_confirmed_deals_only_and_no_learning_across_pause(self):
        speed = Controller('auto')
        recovery = Recovery(speed)
        a = np.zeros((36, 120), np.uint8)
        b = a+120
        with patch('shop_recovery.monotonic', return_value=1.) as now:
            self.assertTrue(recovery._watch(None, a))
            for row in (b, a):
                recovery.refreshed()
                now.return_value += .35
                self.assertFalse(recovery._watch(None, row))
                now.return_value += .036
                self.assertFalse(recovery._watch(None, row))
                self.assertEqual(speed.level, 'standard')
                now.return_value += .011
                self.assertTrue(recovery._watch(None, row))
            self.assertEqual(speed.level, 'safe')
            recovery.refreshed()
            now.return_value += 2.
            recovery.resumed()
            self.assertFalse(recovery._watch(None, b))
            now.return_value += .050
            self.assertFalse(recovery._watch(None, b))
            now.return_value += .011
            self.assertTrue(recovery._watch(None, b))
            self.assertFalse(speed._recent)

    def test_frozen_shop_slows_down_without_waiving_retry_limit(self):
        speed = Controller('auto')
        recovery = Recovery(speed)
        api = Mock()
        row = np.zeros((36, 120), np.uint8)
        with patch('shop_recovery.monotonic', return_value=1.) as now:
            self.assertTrue(recovery._watch(api, row))
            for _ in range(2):
                recovery.refreshed()
                now.return_value += 1.26
                self.assertFalse(recovery._watch(api, row))
                now.return_value += 3.25
                self.assertTrue(recovery._watch(api, row))
            self.assertEqual(speed.level, 'safe')
            self.assertEqual(recovery.deal, 0)
            recovery.refreshed()
            now.return_value += 4.51
            with self.assertRaisesRegex(RuntimeError, '三次'):
                recovery._watch(api, row)

    def test_early_capture_resets_lead_in_every_profile(self):
        for mode, fraction in [('manual', .8), ('standard', .8), ('fast', .9), ('safe', 0.)]:
            recovery = Recovery(Controller(mode))
            recovery.final_capture(.009, False)
            recovery.final_capture(.008, False)
            self.assertAlmostEqual(recovery.capture_lead, fraction*.008)
            recovery.final_capture(.001, True)
            self.assertEqual(recovery.capture_lead, 0.)
            self.assertGreaterEqual(recovery._stability_period(), .035)


class EngineTiming(unittest.TestCase):
    def test_engine_profiles_respect_deadline_and_independent_shop_capture(self):
        intervals = {}
        for mode in ('manual', 'fast', 'standard', 'safe'):
            api = Replay(.040, .008)
            api.cfg.strategy = {'speed_mode': mode}
            api.limit = 5
            api.run()
            timings = np.diff(api.refresh)
            self.assertGreaterEqual(min(timings), .140 - 1e-8)
            self.assertEqual(api.refresh, [t for t,w in api.captures if w == 1313])
            self.assertEqual(api.engine.speed.level, mode)
            intervals[mode] = np.median(timings)
        self.assertLess(intervals['fast'], intervals['manual'])
        self.assertLess(intervals['manual'], intervals['standard'])
        self.assertLess(intervals['standard'], intervals['safe'])

    def test_engine_auto_transitions_and_steady_recovery(self):
        api = Replay(.040, .008)
        api.cfg.strategy = {'speed_mode': 'auto'}
        api.limit = 30
        click = api.click
        levels = []
        def record(x,y):
            levels.append(api.engine.speed.level)
            api.lag = .530 if 8 <= len(api.refresh) < 12 else .040
            click(x,y)
        api.click = record
        api.run()
        self.assertIs(api.engine.speed, api.engine.session.recovery.speed)
        self.assertEqual(levels, ['standard']*8 + ['fast']*2 + ['standard']*2 +
                         ['safe']*8 + ['standard']*8 + ['fast']*2)
        self.assertGreaterEqual(min(np.diff(api.refresh)), .140 - 1e-8)
        self.assertEqual(api.refresh, [t for t,w in api.captures if w == 1313])

    def test_confirmed_purchases_slow_down_without_recapturing_old_slot(self):
        from test_reward import scene
        api = Replay()
        api.cfg.strategy = {'speed_mode': 'auto'}
        api.cfg.template_kind = ['operator']
        api.held = {9:9}
        api.limit = 5
        left,top,w,h = api.layout.bounds()
        def draw():
            api.frame[top:top+h,left:left+w] = scene(api.held)
        draw()
        click,grab = api.click,api.grab
        stalled = set()
        def purchase(x,y):
            click(x,y)
            if y > 800 and len(api.clicks)%2 == 0:
                api.held[len(api.clicks)//2] = 0
                draw()
        def observe(box):
            n = len(api.clicks)
            if box == api.layout.bounds() and n in (2,4) and n not in stalled:
                stalled.add(n)
                api.wait(.62)
            return grab(box)
        def match(shot,*args):
            for x in (95,315):
                if shot[150,x,0]:
                    return core.MatchResult(.99,x,150,0,24,24)
            return core.MatchResult()
        api.click,api.grab = purchase,observe
        api.run(match)
        self.assertEqual(api.clicks, [(468,962)]*2 + [(688,962)]*2 + [(1797,725)])
        self.assertEqual(api.engine.session.stats['购买'], 2)
        self.assertEqual(api.engine.speed.level, 'safe')

    def test_mid_batch_coin_slowdown_rechecks_before_third_drag(self):
        from test_last_coin import LastCoin
        case = LastCoin()
        case.setUp()
        case.cfg.strategy = {'speed_mode': 'auto'}
        case.cfg.coin_fast_drag = True
        case.b.coins = {0,1,4}
        case.e = core.Engine(case.cfg,case.b)
        case.e._adjust_coin_target_after_zoom = Mock(return_value=(765,705))
        case.b.drag = Mock(wraps=case.b.drag)
        now = [1.]
        waits = []
        def wait(delay):
            waits.append(delay)
            now[0] += delay + (.71 if abs(delay-.19)<1e-6 else 0.)
            return False
        case.e._stop_event.wait = wait
        with patch('time.perf_counter', lambda:now[0]):
            self.assertTrue(case.run_drag())
        self.assertEqual(case.e.speed.level, 'safe')
        self.assertEqual([c.kwargs.get('fast_adjust',False)
                          for c in case.b.drag.call_args_list], [True,True,False])
        self.assertTrue(any(abs(t-.45)<1e-6 for t in waits))
        self.assertFalse(case.b.coins or case.b.clicks)
