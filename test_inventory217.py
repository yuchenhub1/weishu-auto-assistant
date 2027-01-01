"""Offline inventory provenance and early purchase evidence."""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import fund_cycle
import reward_flow as flow
import run_session
import test_v212
from test_flow import snapshot


class Inventory217(unittest.TestCase):
    def setUp(self):
        case = test_v212.Funds()
        case.setUp()
        self.cfg, self.engine, self.cycle, self.shop = case.cfg, case.e, case.c, case.b
        self.layout = self.shop.layout
        self.region = self.cfg.region_tuple()

    def start(self, row, initial=False):
        self.cfg.strategy = {'initial': initial}
        self.s = self.engine.session = run_session.Session(
            self.engine, self.cfg, range(3), range(3), ['1','2','3'], {})
        self.s.record_initial(row)

    def test_only_explicit_opt_in_allows_original_target_cleanup(self):
        for initial in (False, True):
            with self.subTest(initial=initial):
                self.shop.held = {3: 2, 9: 9}
                self.start(snapshot(self.shop.held), initial)
                self.s.verify = Mock()
                self.engine._recognize_bench = lambda layout: snapshot(self.shop.held)
                self.cycle.identify = lambda row, group: {3: 1} if 3 in row.occupied else {}
                self.cycle.mode = fund_cycle.STACK
                self.cycle.update(19)
                self.assertEqual(self.shop.clicks, [3] if initial else [])
                self.assertEqual(self.shop.keys, [88] if initial else [])
                self.assertNotIn(9, self.s.ordinary)

    def test_replacement_cannot_inherit_old_cleanup_rights(self):
        self.start(snapshot({1: 1, 5: 2}), True)
        self.s.record(snapshot({1: 2, 5: 1}))
        self.assertFalse(self.s.ordinary)
        self.assertEqual(self.s.count(), {0: 0, 1: 0, 2: 0})
        self.s.record(snapshot({1: 1, 5: 2}))
        self.assertFalse(self.s.ordinary)

    def test_name_does_not_mask_changed_model_across_a_missed_frame(self):
        self.start(snapshot({1: 1, 5: 2}), True)
        missed = snapshot({1: 1, 5: 2})
        missed.hits.pop(5)
        self.s.record(missed)
        self.assertEqual(self.s.ordinary, {1, 5})
        changed = snapshot({1: 1, 5: 2})
        changed.hits[5] = replace(changed.hits[5], id=84)
        self.s.record(changed)
        self.assertEqual(self.s.ordinary, {1})

    def test_unrecognized_startup_card_stays_protected_when_identified_later(self):
        first = snapshot({4: 2})
        first.hits.clear()
        self.start(first, True)
        self.s.record(snapshot({4: 2}))
        self.assertFalse(self.s.ordinary)
        self.s.record(snapshot({6: 2}))
        self.assertFalse(self.s.ordinary)

    def test_only_first_snapshot_can_grant_startup_authorization(self):
        self.start(snapshot({0: 1}), True)
        self.s.record_initial(snapshot({0: 1, 1: 2}))
        self.assertEqual(self.s.ordinary, {0})

    def test_same_name_replacement_before_cleanup_aborts_without_input(self):
        self.shop.held = {3: 2, 9: 9}
        self.start(snapshot(self.shop.held), True)
        changed = snapshot(self.shop.held)
        changed.hits[3] = replace(changed.hits[3], id=72)
        self.cycle.identify = lambda row, group: {3: 1} if 3 in row.occupied else {}
        self.engine._recognize_bench = Mock(return_value=changed)
        self.s.verify = Mock()
        self.cycle.mode = fund_cycle.STACK
        with self.assertRaisesRegex(RuntimeError, '备战区'):
            self.cycle.update(19)
        self.assertFalse(self.shop.clicks or self.shop.keys)
        self.assertEqual(self.cycle.mode, fund_cycle.STACK)

    def test_new_reward_cannot_authorize_the_existing_slot(self):
        first = snapshot({1: 1})
        self.start(first)
        with self.assertRaisesRegex(RuntimeError, '奖励'):
            self.s.reward(first, snapshot({1: 1, 2: 2}), 1, False)
        self.assertFalse(self.s.ordinary or self.s.stats)

    def prepare(self, old, new, j=1):
        self.start(snapshot(old))
        history = self.engine._purchase = flow.Purchase(self.layout, snapshot(old))
        self.s.prepare_purchase(j, history)
        history.observe(snapshot(old))
        history.observe(snapshot(new))
        return history

    def test_early_receipt_uses_latest_history_and_one_independent_capture(self):
        for original in ({0: 1}, {0: 1, 7: 2}):
            with self.subTest(original=original):
                changed = {**original, 5: 2}
                history = self.prepare(original, changed)
                self.engine._recognize_bench = Mock(side_effect=lambda *_: snapshot(changed))
                self.s.buy(1, self.layout, self.region)
                self.assertEqual(self.engine._recognize_bench.call_count, 1)
                self.assertIsNot(self.s.row, history.frames[-1])
                self.assertEqual(self.s.ordinary, {5})
                self.assertEqual(self.s.stats['购买'], 1)
                self.assertIsNone(self.s.pending)

    def test_weak_stale_or_moved_early_receipt_requires_normal_confirmation(self):
        for problem in ('wrong-slot', 'weak', 'expired', 'foreign', 'ambiguous', 'other-model', 'same-image'):
            with self.subTest(problem=problem):
                new = {0: 1, 5: 2}
                history = self.prepare({0: 1}, new)
                early = history.frames[-1]
                live = snapshot(new)
                if problem=='wrong-slot':
                    history.frames[-1] = snapshot({0: 1, 7: 2})
                elif problem=='weak':
                    early.hits.pop(5)
                elif problem=='expired':
                    history.started -= 7
                elif problem=='foreign':
                    self.engine._purchase = replace(history)
                elif problem=='ambiguous':
                    early.empty -= {6}
                elif problem=='other-model':
                    early.hits[5] = replace(early.hits[5], id=78)
                else:
                    live = early
                self.engine._recognize_bench = Mock(side_effect=[live, snapshot(new)])
                self.s.buy(1, self.layout, self.region)
                self.assertEqual(self.engine._recognize_bench.call_count, 2)
                self.assertEqual(self.s.ordinary, {5})

    def test_third_copy_and_reward_interrupt_cannot_use_early_receipt(self):
        for old, pending in (({2: 2, 6: 2}, [False, False, True]), ({2: 1}, [True])):
            with self.subTest(old=old):
                changed = {**old, 5: 2}
                self.prepare(old, changed)
                self.engine._recognize_bench = Mock(side_effect=lambda *_: snapshot(changed))
                with patch('core.reward_pending', side_effect=pending):
                    self.s.buy(1, self.layout, self.region)
                self.assertEqual(self.s.pending, 1)
                self.assertFalse(self.s.stats or self.s.ordinary)
                self.assertIsNone(self.s.new_slot)

    def test_one_early_receipt_cannot_establish_purchase_on_its_own(self):
        self.prepare({0: 1}, {0: 1, 5: 2})
        self.engine._recognize_bench = Mock(side_effect=lambda *_: snapshot({0: 1}))
        with self.assertRaisesRegex(RuntimeError, '未确认购入'):
            self.s.buy(1, self.layout, self.region)
        self.assertFalse(self.s.stats or self.s.ordinary)
        self.assertIsNone(self.s.new_slot)

    def test_observation_timing_with_real_capture_path_and_mock_backend(self):
        # Exercise the same unclassified crops and post-click observations as
        # Engine.run. Only the backend, clock waits and name detector are fakes.
        del self.engine._recognize_bench
        for visible_early, expected_ms in ((True, 225), (False, 320)):
            with self.subTest(visible_early=visible_early):
                self.shop.held = {0: 1}
                self.start(snapshot(self.shop.held))
                self.engine.front_library = Mock()
                self.engine.front_library.match.return_value = snapshot({5: 2}).hits[5]
                wait = self.engine._stop_event.wait
                wait.reset_mock()
                self.engine._remember_purchase(self.cfg, 1, self.layout.capture(self.shop), self.layout)
                history = self.engine._purchase
                self.s.prepare_purchase(1, history)
                self.engine._observe_purchase(self.cfg, .045)
                if visible_early:
                    self.shop.held[5] = 2
                self.engine._observe_purchase(self.cfg, .085)
                self.shop.held[5] = 2
                self.s.buy(1, self.layout, self.region)
                self.assertEqual(self.s.ordinary, {5})
                self.assertEqual(self.engine.front_library.match.call_count, 2)
                self.assertFalse(any(frame.hits for frame in history.frames))
                self.assertAlmostEqual(1000 * sum(c.args[0] for c in wait.call_args_list), expected_ms)
                self.assertFalse(self.shop.clicks or self.shop.keys)

    def test_stop_during_live_capture_prevents_early_receipt(self):
        new = {0: 1, 5: 2}
        self.prepare({0: 1}, new)
        def stop(*args):
            self.engine.request_stop()
            return snapshot(new)
        self.engine._recognize_bench = stop
        self.s.buy(1, self.layout, self.region)
        self.assertFalse(self.s.stats or self.s.ordinary)
