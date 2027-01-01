"""Delayed server replies. All clocks, clients and inputs are simulated."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import core
import shop_recovery
import test_reward
from test_cycle_model218 import Table
from test_refresh217 import Replay
import test_v212


class Clock:
    def __init__(self, engine):
        self.engine = engine
        engine._stop_event.wait = self.wait
        self.now = 0.
        self.after = lambda: None

    def wait(self, delay):
        self.now += delay
        self.after()
        return self.engine._stop_event.is_set()


def purchase(delay, callback=None):
    t = Table()
    t.step(40)
    t.prepare(1)
    clock = Clock(t.e)

    def render():
        if clock.now >= delay:
            t.b.held[5] = 1
        if callback:
            callback(t, clock.now)

    clock.after = render
    with patch('time.perf_counter', lambda: clock.now):
        t.s.buy(1, t.layout, t.region)
    return t, clock.now


def sale(delay, cleanup=False, callback=None):
    t = Table()
    t.step(40)
    t.buy(1, 5)
    clock = Clock(t.e)
    # The panel closes immediately but the operator hasn't yet left the bench.
    def tap(key):
        t.b.keys.append(key)
        t.b.selected = None
        clock.now = 0.

        def render():
            if clock.now >= delay:
                t.b.held.pop(5, None)
            if callback:
                callback(t, clock.now)
        clock.after = render

    t.b.key_tap = tap
    with patch('time.perf_counter', lambda: clock.now):
        if cleanup:
            t.step(19)
        else:
            t.sell(1, 5)
    return t, clock.now


def reward_sale(delay):
    case = test_reward.Workflow()
    case.setUp()
    clock = Clock(case.engine)
    case.b.sold = False

    def tap(key):
        case.b.keys.append(key)
        clock.now = 0.
        clock.after = lambda: setattr(case.b, 'sold', clock.now >= delay)

    case.b.key_tap = tap
    with patch('time.perf_counter', lambda: clock.now):
        case.handle()
    return case, clock.now


class FeedbackTests(TestCase):
    def test_ordinary_purchase_late_but_confirmed_twice(self):
        t, elapsed = purchase(2.1)
        self.assertEqual(t.s.stats['购买'], 1)
        self.assertEqual(t.s.new_slot, 5)
        self.assertIsNone(t.s.pending)
        self.assertGreater(elapsed, 2.1)
        self.assertFalse(t.b.clicks or t.b.keys)

    def test_delayed_sale_receipt_all_paths(self):
        for cleanup in (False, True):
            with self.subTest(cleanup=cleanup):
                t, elapsed = sale(2.25, cleanup)
                self.assertEqual(t.s.stats['出售'], 1)
                self.assertEqual(t.b.keys, [88])
                self.assertEqual(t.b.clicks, [5])
                self.assertGreater(elapsed, 2.25)
        case, elapsed = reward_sale(2.25)
        self.assertEqual(case.b.keys, [88])
        self.assertGreater(elapsed, 2.25)
        self.assertIn('确认奖励已卖出', case.logs[-1])

    def test_timeout_preserves_pending_purchase_and_no_extra_tap(self):
        seen = []
        with self.assertRaisesRegex(RuntimeError, '未确认购入'):
            purchase(10, lambda t, now: seen.append((t, now)))
        t, elapsed = seen[-1]
        self.assertLess(elapsed, 3.2)
        self.assertEqual(t.s.pending, 1)
        self.assertFalse(t.s.stats['购买'] or t.b.clicks or t.b.keys)
        for cleanup in (False, True):
            for late in ('never', 'moved'):
                with self.subTest(cleanup=cleanup, late=late):
                    def interrupt(t, now):
                        seen.append((t, now))
                        if late == 'moved' and now >= 2:
                            t.b.held[3] = 0
                    with self.assertRaisesRegex(RuntimeError, '不重复'):
                        sale(10 if late == 'never' else 2, cleanup, interrupt)
                    t, elapsed = seen[-1]
                    self.assertLess(elapsed, 3.6)
                    self.assertEqual(t.b.keys, [88])
                    self.assertEqual(t.b.clicks, [5])
                    self.assertFalse(t.s.stats['出售'])

    def test_late_loss_of_focus_or_stop_never_confirms(self):
        def stop(t, now):
            if now >= 1.6:
                t.e.request_stop()

        t, elapsed = purchase(1.6, stop)
        self.assertTrue(t.e._stop_event.is_set())
        self.assertLess(elapsed, 1.8)
        self.assertFalse(t.s.stats['购买'])
        self.assertIsNotNone(t.s.pending)
        seen = []

        def lose_focus(t, now):
            seen.append(t)
            if now >= 2.05:
                t.b.active = False

        with self.assertRaisesRegex(RuntimeError, '前台|焦点|失焦'):
            sale(2., True, lose_focus)
        self.assertEqual(seen[-1].b.keys, [88])
        self.assertFalse(seen[-1].s.stats['出售'])

    def test_ordinary_path_still_uses_original_delays(self):
        self.assertAlmostEqual(purchase(.05)[1], .190)
        self.assertAlmostEqual(sale(.05)[1], .490)
        self.assertAlmostEqual(sale(.05, True)[1], .490)
        self.assertAlmostEqual(reward_sale(.05)[1], .490)

    def test_frozen_or_slow_shop_never_retries_early(self):
        for lag in (1.31, 2.1, 2.95, 4.3):
            with self.subTest(lag=lag):
                api = Replay(lag)
                api.limit = 2
                api.run()
                self.assertEqual(len(api.refresh), 2)
                self.assertGreaterEqual(api.refresh[1]-api.refresh[0], lag+.035-1e-8)

    def test_detected_debit_blocks_duplicate_and_requires_a_stable_new_row(self):
        for lag in (4.8, 6.1, 20.):
            with self.subTest(lag=lag):
                api = Replay(lag)
                api.cfg.money_templates = test_v212.settings().money_templates
                api.limit = 2
                api.engine._read_money = lambda *_: (39 if api.refresh else 40, .99)
                if lag > 6.5:
                    with self.assertRaisesRegex(AssertionError, '资金已减少'):
                        api.run()
                    self.assertEqual(len(api.refresh), 1)
                    self.assertLess(api.now - api.refresh[0], 6.75)
                else:
                    api.run()
                    self.assertEqual(len(api.refresh), 2)
                    self.assertGreaterEqual(api.refresh[1]-api.refresh[0], lag+.035-1e-8)

    def test_frozen_shop_without_charge_stops_after_three_attempts(self):
        api = Replay(20., .065)
        api.cfg.money_templates = test_v212.settings().money_templates
        # Keep one frozen row. Replay would normally flip to the next row
        # after the second refresh, even when that request was never received.
        grab = api.grab
        def frozen(rect):
            image = grab(rect)
            if rect[2] == 1920:
                image[800:1079,361:1674] = 60
            else:
                image[:] = 60
            return image
        api.grab = frozen
        api.engine._read_money = lambda *_: (40, .99)
        with self.assertRaisesRegex(AssertionError, '三次'):
            api.run()
        self.assertEqual(len(api.refresh), 3)
        self.assertTrue(all(dt >= 4.5 for dt in np.diff(api.refresh)))

    def test_debit_at_balance_boundary_waits_before_cleanup(self):
        api = Replay(5.2)
        api.cfg = api.engine.config = test_v212.settings()
        api.cfg.game_ui_mode = 'off'
        api.engine._read_money = lambda *_: (19 if api.refresh else 20, .99)
        api.limit = 2
        clears = []
        def clear(group):
            clears.append((group, api.now-api.refresh[0]))
            return True
        templates = [core.TemplateImage(n, np.zeros((24,24,3), np.uint8))
                     for n in api.cfg.templates]
        with (patch('time.perf_counter', api.clock),
              patch('shop_recovery.monotonic', api.clock),
              patch('core.front_library.load', return_value=None),
              patch('core.load_templates', return_value=templates),
              patch('core.load_body_template', return_value=SimpleNamespace(model_index=None)),
              patch('sale_identity.preload', return_value=0),
              patch('core.reward_pending', return_value=False),
              patch('core.find_reward_option_centers', return_value=[]),
              patch('shop_recovery.state', return_value='normal'),
              patch('run_session.Session.reconcile'),
              patch('fund_cycle.Cycle.clear', side_effect=clear),
              patch('core.best_match', return_value=core.MatchResult())):
            api.engine.run()
        self.assertFalse(api.engine.state.last_error, api.engine.state.last_error)
        self.assertEqual(len(clears), 1)
        self.assertEqual(clears[0][0], 'stack')
        self.assertGreaterEqual(clears[0][1], api.lag+.035)
        self.assertEqual(len(api.refresh), 2)

    def test_deal_arrives_during_final_retry_capture(self):
        # After a timeout the row is allowed back through the normal checks.
        # A late replacement before the retry click must still clear purchased slots.
        api = Replay()
        rec = shop_recovery.Recovery()
        start = np.zeros((36, 120), np.uint8)
        changed = start + 140
        with patch('shop_recovery.monotonic', api.clock):
            self.assertTrue(rec._watch(api.engine, start))
            rec.refreshed()
            api.wait(4.7)
            self.assertTrue(rec._watch(api.engine, start))
            self.assertFalse(rec.still_current(np.repeat(changed[..., None], 3, axis=2)))
            self.assertFalse(rec._watch(api.engine, changed))
            self.assertEqual(rec.deal, 0)
            api.wait(.04)
            self.assertTrue(rec._watch(api.engine, changed))
            self.assertEqual(rec.deal, 1)
            self.assertEqual(rec._tries, 0)

    def test_back_to_old_row_for_one_frame_cannot_trigger_retry(self):
        api = Replay()
        rec = shop_recovery.Recovery()
        start = np.zeros((36, 120), np.uint8)
        changed = start + 140
        with patch('shop_recovery.monotonic', api.clock):
            self.assertTrue(rec._watch(api.engine, start))
            rec.refreshed()
            api.wait(4.48)
            self.assertFalse(rec._watch(api.engine, changed))
            api.wait(.04)
            self.assertFalse(rec._watch(api.engine, start))
            api.wait(.04)
            self.assertFalse(rec._watch(api.engine, changed))
            api.wait(.04)
            self.assertTrue(rec._watch(api.engine, changed))
            self.assertEqual(rec.deal, 1)

    def test_timeout_purchase_does_not_count_as_new_deal(self):
        api = Replay()
        rec = shop_recovery.Recovery()
        row = np.zeros((36, 120), np.uint8)
        with patch('shop_recovery.monotonic', api.clock):
            self.assertTrue(rec._watch(api.engine, row))
            rec.refreshed()
            api.wait(4.7)
            self.assertTrue(rec._watch(api.engine, row))
            rec.purchasing()
            self.assertTrue(rec._watch(api.engine, row+140))
            self.assertEqual(rec.deal, 0)

    def test_late_anonymous_addition_does_not_get_cleanup_rights(self):
        seen = []
        def conceal(t, now):
            if now >= 2.:
                from test_flow import snapshot
                row = snapshot(t.b.held)
                row.hits.pop(5, None)
                t.e._recognize_bench = lambda *_: row
                seen.append(t)

        with self.assertRaisesRegex(RuntimeError, '未确认购入'):
            purchase(2., conceal)
        self.assertFalse(seen[-1].s.ordinary)
        self.assertFalse(seen[-1].s.stats['购买'])

    def test_slow_vision_does_not_stack_extra_retries(self):
        import sale_wait
        now = [0.]
        with patch('time.perf_counter', lambda: now[0]):
            observed = []
            for delay in sale_wait.feedback_delays(10):
                observed.append(delay)
                now[0] += delay + .21
        self.assertEqual(observed, [.12] * 10)
