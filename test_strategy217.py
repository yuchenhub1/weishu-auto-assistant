"""Offline strategy and inventory regressions. No game or desktop backend."""
import unittest
from unittest.mock import Mock, patch

import core
import fund_cycle as fc
import reward_bench as bench
import run_session
import test_v212
from fund_guard import FundGuard
from test_flow import snapshot


class Strategy217(unittest.TestCase):
    def setUp(self):
        case = test_v212.Funds()
        case.setUp()
        self.cfg, self.engine, self.cycle, self.shop = case.cfg, case.e, case.c, case.b

    def session(self, names=('1', '2', '3')):
        session = run_session.Session(self.engine, self.cfg, range(3), range(3), names, {})
        self.engine.session = session
        return session

    def test_initial_permission_does_not_include_unassigned_or_other_cards(self):
        self.cfg.strategy = {'initial': True}
        self.cfg.template_roles[2] = 'none'
        session = self.session()
        row = snapshot({0: 1, 2: 2, 3: 3, 4: 7, 5: 7})
        session.stable = Mock(return_value=row)
        session.reconcile(self.shop.layout)
        self.assertEqual(session.ordinary, {0, 2})
        with self.assertRaisesRegex(RuntimeError, '旧格'):
            session.reward(row, snapshot({0: 1, 2: 2, 3: 3, 4: 7}), 4, True)
        self.assertFalse(session.elites)

    def test_old_card_hidden_at_reward_cannot_become_a_new_reward(self):
        session = self.session()
        initial = snapshot({0: 1, 6: 2})
        session.record(initial)
        hidden = snapshot({0: 1})
        with self.assertRaisesRegex(RuntimeError, '备战区'):
            session.reward(hidden, snapshot({0: 1, 6: 2}), 6, False)
        self.assertFalse(session.ordinary or session.stats)
        self.assertIs(session.row, initial)

    def test_protected_third_copy_still_blocks_transition_sales(self):
        self.cycle.mode = fc.STACK
        self.shop.held = {0: 1, 1: 1, 2: 1}
        session = self.session(('A', 'B', 'C'))
        session.record(self.shop.layout.capture(self.shop))
        session.slots = {0: 'B', 1: 'B', 2: 'B'}
        session.ordinary = {2}
        session.verify = Mock()
        with self.assertRaisesRegex(RuntimeError, '合成'):
            self.cycle.update(19)
        self.assertFalse(self.shop.clicks or self.shop.keys)
        self.assertEqual(self.cycle.mode, fc.STACK)

    def test_same_occupancy_with_changed_identity_blocks_cleanup(self):
        self.shop.held = {0: 1, 9: 9}
        frames = iter((snapshot(self.shop.held), snapshot({0: 1, 9: 8})))
        self.engine._recognize_bench = lambda layout: next(frames, layout.capture(self.shop))
        with self.assertRaisesRegex(RuntimeError, '余牌识别'):
            self.cycle.update(19)
        self.assertFalse(self.shop.clicks or self.shop.keys)

    def test_other_slot_replaced_during_sale_prevents_second_sale(self):
        self.shop.held = {0: 1, 1: 1, 9: 9}
        sell = self.shop.key_tap
        grab = self.shop.grab
        def changed_frame(box):
            frame = grab(box)
            if box == self.shop.layout.bounds() and self.shop.held[9] == 8:
                x = bench.BADGES[9] - bench.LEFT
                # The shop fixture draws identical sprites regardless of ID.
                # Change only the body, leaving its badge and position intact.
                frame[54:164, x+5:x+72] = 255 - frame[54:164, x+5:x+72]
            return frame
        def replace(vk):
            sell(vk)
            self.shop.held[9] = 8
        self.shop.grab = changed_frame
        self.shop.key_tap = replace
        with self.assertRaisesRegex(RuntimeError, '格位变化'):
            self.cycle.update(19)
        self.assertEqual(self.shop.keys, [88])
        self.assertEqual(self.shop.held, {0: 1, 9: 8})

    def test_disabled_cycle_does_not_exempt_old_economic_roles_from_targets(self):
        self.cfg.fund_cycle = False
        self.cfg.strategy = {'targets': {'奥术': 999}, 'priority': '诗怀雅'}
        session = self.session(('诗怀雅', '逻各斯', '黍'))
        self.assertEqual(session.filter(range(3)), [1])
        self.assertEqual(session.priority(0), 0)

    def test_new_crossing_can_try_a_last_purchase_again(self):
        session = self.session()
        session.last_attempt = True
        self.cycle.mode = fc.ECON
        self.assertFalse(self.cycle.update(None))
        self.assertTrue(session.last_attempt)
        # The previous purchase brought the balance back to the closed interval.
        self.assertTrue(self.cycle.update(90))
        self.assertFalse(session.last_attempt)
        self.assertEqual(self.cycle.mode, fc.ECON)

    def test_malformed_readings_are_never_money_or_confirmation_votes(self):
        guard = FundGuard()
        for invalid in ((True, .95), (1, True), (1, None), (1,)):
            self.assertIsNone(guard.check((1, .95)))
            self.assertIsNone(guard.check(invalid))
            self.assertIsNone(guard.balance)

    def test_bad_funds_never_clear_or_settle_coins(self):
        guard = self.engine._fund_guard
        guard.check((89, .96))
        guard.check((89, .96))
        guard.refresh()
        self.cycle.mode = fc.ECON
        self.cycle.coin_templates = ['coin']
        self.cycle.settle_coins = Mock()
        self.engine._read_money.side_effect = lambda *_: guard.check((99, .96))
        with self.assertRaisesRegex(RuntimeError, '资金异常跳变'):
            for _ in range(9):
                self.cycle.update(self.cycle.read())
        self.assertEqual(guard.balance, 89)
        self.cycle.settle_coins.assert_not_called()
        self.assertFalse(self.shop.clicks or self.shop.keys)

    def test_pair_rank_and_affordability_are_applied_together(self):
        self.cfg.template_roles = [fc.ECON, fc.ECON, fc.STACK]
        self.cfg.strategy = {'priority': '1,2', 'reserve': 15}
        session = self.session()
        def strongest(shot, group, *args, **kwargs):
            return core.MatchResult(template_index=0, score=.98, x=group[0], y=12)
        with patch('core.best_match', side_effect=strongest), \
             patch('shop_prices.price', side_effect=lambda shot, x: (1, 3)[x]):
            first, _ = session.choose(None, [0, 1], [0, 1], {1: 2}, False, 18)
            second, _ = session.choose(None, [0, 1], [0, 1], {1: 2}, False, 17)
            full, _ = session.choose(None, [0, 1], [0, 1], {1: 2}, True, 17)
        self.assertEqual((first.template_index, second.template_index, full.template_index), (1, 0, -1))

    def test_preprocessing_only_shared_within_the_same_screenshot(self):
        session = self.session()
        session.reserve = 15
        visits = []
        def match(shot, group, prepared):
            visits.append(prepared)
            if group == [0]:
                return core.MatchResult()
            return core.MatchResult(template_index=0, score=.98, x=group[0])
        with patch('core.best_match', side_effect=match), \
             patch('shop_prices.price', side_effect=lambda shot, x: (0, 5, 1)[x]):
            for frame in ('one', 'two'):
                result, _ = session.choose(frame, [0, 1, 2], range(3), {0: 2, 1: 1}, False, 16)
                self.assertEqual(result.template_index, 2)
        self.assertEqual(len(visits), 8)
        self.assertTrue(all(v is visits[0] for v in visits[:4]))
        self.assertTrue(all(v is visits[4] for v in visits[4:]))
        self.assertIsNot(visits[0], visits[4])
