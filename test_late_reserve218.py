"""No screen or input access. The simulated shop and balance can update independently."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import core
import shop_recovery
from fund_guard import FundGuard
from test_refresh217 import Replay
from test_v212 import settings


def shop(initial=20, debit=.240, lag=.040, reserve=19):
    api = Replay(lag)
    api.cfg.money_templates = settings().money_templates
    api.cfg.strategy['reserve'] = reserve
    api.limit = 4

    def read(source, *args):
        when = getattr(source, 'captured_at', None)
        if when is None:
            api.now += api.capture
            when = api.now
        debits = sum(when - click >= debit for click in api.refresh)
        return initial - debits, .99
    return api, read


class ReserveTests(TestCase):
    def test_late_debit_never_spends_the_reserve(self):
        for headroom in (1, 2, 3):
            for delay in (.08, .12, .16, .24, .40, .75, 1.2):
                with self.subTest(headroom=headroom, delay=delay):
                    api, read = shop(19 + headroom, delay)
                    with patch('core.read_funds', side_effect=read):
                        api.run()
                    self.assertEqual(len(api.refresh), headroom)
                    self.assertEqual(api.engine._fund_guard.balance, 19)
                    self.assertIn('已到资金保留下限', api.engine.state.stop_reason)

    def test_unconfirmed_at_the_boundary_stops_without_repeating(self):
        api, read = shop(debit=20.)
        with patch('core.read_funds', side_effect=read):
            with self.assertRaisesRegex(AssertionError, '保护保留资金'):
                api.run()
        self.assertEqual(len(api.refresh), 1)
        self.assertLess(api.now-api.refresh[0], 3.)

    def test_reserve_never_treats_a_purchase_as_payment_for_an_earlier_refresh(self):
        f = FundGuard()
        def confirm(n):
            self.assertIsNone(f.check((n, .98)))
            self.assertEqual(f.check((n, .99)), (n, .98))
        confirm(24)
        f.refresh(reserve=19)
        confirm(24)
        self.assertFalse(f.risks_reserve(24, 19, 4))
        self.assertTrue(f.risks_reserve(24, 19, 5))
        self.assertFalse(f.risks_reserve(24, 0, 5))
        f.purchase(4)
        confirm(20)
        self.assertTrue(f.risks_reserve(20, 19, 1))
        self.assertFalse(f.risks_reserve(20, 19, 0))
        confirm(19)
        self.assertFalse(f.risks_reserve(19, 19, 0))

    def test_unresolved_clicks_do_not_authorize_large_ocr_jumps(self):
        f = FundGuard()
        f.check((30, .99))
        f.check((30, .99))
        for _ in range(4):
            f.refresh(reserve=19)
            self.assertIsNone(f.check((30, .99)))
            self.assertEqual(f.check((30, .99))[0], 30)
        with self.assertRaisesRegex(RuntimeError, '资金异常跳变'):
            for _ in range(9):
                f.check((25, .99))
        self.assertEqual(f.balance, 30)

    def test_delayed_batch_is_counted_once_only_after_confirmation(self):
        for headroom in (2, 3):
            for delay in (.16, .5, 1.2):
                with self.subTest(headroom=headroom, delay=delay):
                    api, _ = shop(19 + headroom)
                    def read(source, *args):
                        when = getattr(source, 'captured_at', None)
                        if when is None:
                            api.now += api.capture
                            when = api.now
                        paid = (len(api.refresh) >= headroom
                                and when - api.refresh[headroom-1] >= delay)
                        return (19 if paid else 19 + headroom), .99
                    with patch('core.read_funds', side_effect=read):
                        api.run()
                    self.assertEqual(len(api.refresh), headroom)
                    self.assertEqual(api.engine._fund_guard.balance, 19)
                    self.assertIn('已到资金保留下限', api.engine.state.stop_reason)

    def test_backlog_needs_three_consecutive_votes_and_expires_only_on_new_activity(self):
        f = FundGuard()
        def confirm(n):
            self.assertIsNone(f.check((n, .98)))
            self.assertEqual(f.check((n, .99)), (n, .98))
        clock = [0.]
        with patch('time.perf_counter', lambda: clock[0]):
            confirm(25)
            for _ in range(3):
                f.refresh(reserve=19)
                confirm(25)
            self.assertIsNone(f.check((22, .99)))
            self.assertIsNone(f.check((22, .97)))
            self.assertEqual(f.balance, 25)
            self.assertIsNone(f.check(None))
            self.assertIsNone(f.check((22, .99)))
            self.assertIsNone(f.check((22, .97)))
            self.assertEqual(f.check((22, .99)), (22, .97))
            self.assertFalse(f.risks_reserve(22, 19, 3))
            for _ in range(6):
                f.refresh(reserve=19)
                confirm(22)
                self.assertTrue(f.risks_reserve(22, 19, 3))
                f.purchase(1)
                clock[0] += 1
                confirm(21)
                self.assertTrue(f.risks_reserve(21, 19, 2))
                clock[0] += 4
                self.assertEqual(f.check((21, .99)), (21, .99))
                self.assertTrue(f.risks_reserve(21, 19, 2))
                f.sale()
                confirm(22)
                self.assertFalse(f.risks_reserve(22, 19, 3))

    def test_close_price_does_not_buy_using_the_old_balance(self):
        api, read = shop(initial=21, debit=.4)
        api.limit = 3
        def match(shot, *args):
            return (core.MatchResult(.99, 95, 150, 0, 24, 24)
                    if len(api.refresh) == 1 else core.MatchResult())
        with (patch('core.read_funds', side_effect=read),
              patch('shop_prices.price', return_value=2),
              patch('shop_slots.alternatives', return_value=[])):
            api.run(match)
        self.assertEqual(api.clicks, [(1797, 725)] * 2)
        self.assertGreaterEqual(api.refresh[1]-api.refresh[0], .4)

    def test_normal_headroom_does_not_wait_for_a_late_or_free_refresh(self):
        runs = []
        for delay in (.08, 20.):
            api, read = shop(initial=40, debit=delay)
            with patch('core.read_funds', side_effect=read):
                api.run()
            runs.append(api.refresh)
        self.assertEqual(*runs)

    def test_f9_during_hold_is_observed_before_any_new_action(self):
        api, read = shop(debit=20.)
        def wait(delay):
            if api.refresh and delay == .09:
                api.engine.request_stop('during hold')
            return api.wait(delay)
        api.engine._stop_event.wait = wait
        with patch('core.read_funds', side_effect=read):
            api.run()
        self.assertEqual(len(api.clicks), 1)
        self.assertEqual(api.engine.state.stop_reason, 'during hold')


class LateRetryTests(TestCase):
    def test_missing_middle_vote_on_a_debit_cannot_release_retry(self):
        api, _ = shop(initial=40, lag=5.5, reserve=0)
        api.limit = 2
        replies = iter([(39, .99), None, (39, .99)])
        def read(*args):
            return next(replies, (39, .99)) if api.refresh else (40, .99)
        with patch('core.read_funds', side_effect=read):
            api.run()
        self.assertEqual(len(api.refresh), 2)
        self.assertGreaterEqual(api.refresh[1]-api.refresh[0], 5.535)

    def test_persistent_missing_debit_with_a_baseline_is_not_a_free_retry(self):
        api, _ = shop(initial=40, lag=20., reserve=0)
        def read(*args):
            return None if api.refresh else (40, .99)
        with patch('core.read_funds', side_effect=read):
            with self.assertRaisesRegex(AssertionError, '无法确认资金'):
                api.run()
        self.assertEqual(len(api.refresh), 1)

    def test_missing_baseline_does_not_enable_mandatory_funds(self):
        for digits in (False, True):
            api, _ = shop(lag=5.2, reserve=0)
            api.limit = 2
            if not digits:
                api.cfg.money_templates = []
            with patch('core.read_funds', return_value=None):
                api.run()
            self.assertEqual(len(api.refresh), 2)
            self.assertGreaterEqual(api.refresh[1]-api.refresh[0], 4.5)
            self.assertLess(api.refresh[1]-api.refresh[0], 5.2)

    def trial(self):
        api = Replay()
        self.enterContext(patch('shop_recovery.monotonic', api.clock))
        rec = shop_recovery.Recovery()
        start = np.zeros((36, 120), np.uint8)
        self.assertTrue(rec._watch(api.engine, start))
        rec.refreshed(40)
        return api, rec, start, start+140

    def test_repeated_retry_bounces_cannot_extend_one_click_indefinitely(self):
        for final_only in (True, False):
            api, rec, start, changed = self.trial()
            for _ in range(3):
                api.wait(4.6)
                self.assertTrue(rec._watch(api.engine, start))
                if final_only:
                    self.assertFalse(rec.still_current(np.repeat(changed[..., None], 3, axis=2)))
                else:
                    self.assertFalse(rec._watch(api.engine, changed))
                api.wait(.01)
                self.assertFalse(rec._watch(api.engine, start))
            api.wait(4.6)
            with self.assertRaisesRegex(RuntimeError, '多次变化'):
                rec._watch(api.engine, start)
            self.assertEqual((rec.deal, rec._tries), (0, 1))

    def test_recovery_after_interruption_needs_two_new_matching_samples(self):
        api, rec, start, changed = self.trial()
        api.wait(4.6)
        self.assertTrue(rec._watch(api.engine, start))
        self.assertFalse(rec._watch(api.engine, changed))
        api.wait(70.)
        rec.resumed()
        self.assertFalse(rec._watch(api.engine, changed))
        api.wait(.036)
        self.assertTrue(rec._watch(api.engine, changed))
        self.assertEqual(rec.deal, 1)
        rec.refreshed(39)
        self.assertEqual(rec._retry_conflicts, 0)
        self.assertFalse(rec.retry_needs_balance)
