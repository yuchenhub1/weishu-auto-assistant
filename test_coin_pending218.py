"""Delayed coin release, stale credits and interruption. No system inputs or sleeps."""
import unittest
from unittest.mock import patch

import coin_credit
import test_coin_credit217
import test_last_coin


class SimulatedLag:
    """The fake shop can update its equipment and balance independently."""

    def __init__(self, count, *, fast=True, settlement=False, visible=True, reveal_empty=True):
        self.elapsed = 0
        self.when = []
        self.stop_ms = self.lose_focus_ms = self.corner_ms = None
        self.delay_ms = 0
        self.settlement = settlement
        if settlement:
            f = test_coin_credit217.SettlementCredit()
            f.setUp()
            self.b, self.e, self.cfg = f.b, f.e, f.cfg
            self.b.normal[542:669,786:1372] = [202,185,171]
            grab = self.b.grab

            def show(rect):
                image = grab(rect).copy()
                if self.b.state == 'normal':
                    x,y,w,h = rect
                    for i in self.b.coins:
                        l,t = 786+56+117*i-28-x,580-y
                        if 0 <= l <= w-56 and 0 <= t <= h-56:
                            image[t:t+56,l:l+56] = f.refs[-1].rgb
                return image
            if visible:
                self.b.grab = show
            else:
                self.b.normal[542:669,786:1372] = [65,65,65]
                if reveal_empty:
                    # The initial pass sees five obstructed cells. After the first
                    # panel closes, only genuinely empty cells become visible.
                    # Persistently hidden cells are a separate safety test below.
                    click = self.b.click
                    def reveal(x,y):
                        was_panel = self.b.state == 'panel'
                        click(x,y)
                        if was_panel and self.b.state == 'normal':
                            for slot in set(range(5)) - self.b.coins:
                                left = 786 + 117*slot
                                self.b.normal[542:669,left:left+117] = [202,185,171]
                    self.b.click = reveal
        else:
            f = test_last_coin.LastCoin()
            f.setUp()
            self.b, self.e, self.cfg = f.b, f.e, f.cfg
            self.cfg.money_region_left,self.cfg.money_region_top = 1788,808
            self.cfg.money_region_width,self.cfg.money_region_height = 44,26
        self.e._coin_digits = object()
        self.f = f
        self.cfg.coin_fast_drag = fast
        self.b.coins = set(range(count))
        self.b.cursor_pos = lambda: (0,0) if self.due(self.corner_ms) else (120,190)
        self.e._stop_event.wait = self.wait
        self.drag = self.b.drag
        self.b.drag = self.release
        self.income = lambda: 91+len(self.when)

    def due(self, t):
        return bool(self.when and t is not None and self.elapsed >= t)

    def wait(self, seconds):
        if self.when:
            self.elapsed += round(seconds*1000)
            if self.elapsed-self.when[-1][1] >= self.delay_ms:
                self.b.coins.discard(self.when[-1][0])
            if self.due(self.stop_ms):
                self.e._stop_event.set()
            if self.due(self.lose_focus_ms):
                self.b.active = False
        return self.e._stop_event.is_set()

    def release(self, *args, **kwargs):
        self.drag(*args, **kwargs)
        slot = self.b.moves[-1][0]
        self.when.append((slot,self.elapsed))
        if self.delay_ms:
            self.b.coins.add(slot)

    def read(self, *_args):
        value = self.income()
        return (value,.99) if value is not None else None

    def run(self):
        with patch('core.read_money_amount',side_effect=self.read):
            if self.settlement:
                return self.f.settle(self.read)
            return self.f.run_drag()


class PendingCoins(unittest.TestCase):
    def test_rolling_first_coin_does_not_look_like_two_independent_coins(self):
        receipt = coin_credit.Credit(92,after_unit=True)
        for value in (93,93,92,93,92,93,93):
            self.assertFalse(receipt.observe(value))
        self.assertFalse(receipt.observe(94))
        self.assertTrue(receipt.observe(94))
        receipt.reset()
        for value in (92,92,93):
            self.assertFalse(receipt.observe(value))
        self.assertTrue(receipt.observe(93))

    def test_rolling_credit_during_failed_second_drop(self):
        self.check_late_credit(False,rolling=True)

    def test_payment_precedes_very_late_visual_update(self):
        sim = SimulatedLag(1)
        sim.delay_ms = 2700
        self.assertTrue(sim.run())
        self.assertEqual(len(sim.b.moves),1)
        sim.e._fund_guard.coin.assert_called_once()

    def test_late_release_does_not_repeat_drag(self):
        for fast, settlement in ((True,False),(False,False),(True,True)):
            with self.subTest(fast=fast,settlement=settlement):
                sim = SimulatedLag(1,fast=fast,settlement=settlement)
                sim.delay_ms = 1280
                self.assertTrue(sim.run())
                self.assertEqual(len(sim.b.moves),1)
                self.assertFalse(sim.b.clicks)
                sim.e._fund_guard.coin.assert_called_once()

    def test_five_delayed_coins_consumed_once(self):
        sim = SimulatedLag(5)
        sim.delay_ms = 720
        sim.income = lambda: 91+len(sim.when)-int(sim.elapsed < sim.when[-1][1]+720) if sim.when else 91
        self.assertTrue(sim.run())
        self.assertCountEqual([i for i,_ in sim.b.moves],range(5))
        self.assertFalse(sim.b.clicks)
        self.assertEqual(sim.e._fund_guard.coin.call_count,5)

    def test_credit_alone_never_justifies_retry_or_success(self):
        sim = SimulatedLag(1)
        sim.delay_ms = 10000
        with self.assertRaisesRegex(RuntimeError, '资金|到账'):
            sim.run()
        self.assertEqual(len(sim.b.moves),1)
        sim.e._fund_guard.coin.assert_not_called()

    def check_late_credit(self, settlement, *, rolling=False):
        sim = SimulatedLag(2,settlement=settlement)
        release = sim.b.drag

        def obscure(*args, **kwargs):
            release(*args,**kwargs)
            if len(sim.when)==2:
                sim.b.normal[542:669,786:1372] = [65,65,65]

        sim.b.drag = obscure
        # The first coin credits +1 either immediately or only after the
        # next drag. A rolling +2 contributes another unit at that point.
        sim.income = lambda: 91+int(rolling and bool(sim.when))+int(len(sim.when)==2)
        with self.assertRaisesRegex(RuntimeError, '到账'):
            sim.run()
        self.assertEqual(len(sim.b.moves),2)
        sim.e._fund_guard.coin.assert_called_once()

    def test_previous_credit_cannot_pay_for_obscured_next_coin(self):
        self.check_late_credit(False)

    def test_previous_credit_during_switch_cannot_pay_for_obscured_next_coin(self):
        self.check_late_credit(True)

    def test_missing_remaining_slot_before_second_drag_blocks_sale(self):
        sim = SimulatedLag(2,fast=False)
        sim.e._fund_guard.coin.side_effect = sim.b.coins.clear
        with self.assertRaisesRegex(RuntimeError,'剩余金币格位'):
            sim.run()
        self.assertEqual(len(sim.b.moves),1)
        sim.e._fund_guard.coin.assert_called_once()

    def test_non_cycle_policy_needs_credit_when_selected_slot_was_covered(self):
        sim = SimulatedLag(2)
        sim.b.normal[542:669,786:1372] = [65,65,65]
        sim.income = lambda: 91
        with patch('core.read_money_amount',side_effect=sim.read):
            with self.assertRaisesRegex(RuntimeError,'到账'):
                sim.e._use_equipment_coins(sim.cfg,sim.f.refs,700,685,object(),economy=False)
        self.assertEqual(len(sim.b.moves),1)
        sim.e._fund_guard.coin.assert_not_called()

    def test_missing_final_credit_has_one_bounded_timeout(self):
        sim = SimulatedLag(1)
        sim.b.normal[542:669,786:1372] = [65,65,65]
        sim.income = lambda: 91
        with self.assertRaisesRegex(RuntimeError,'到账'):
            sim.run()
        self.assertEqual(len(sim.b.moves),1)
        self.assertLess(sim.elapsed,2500)
        sim.e._fund_guard.coin.assert_not_called()

    def test_each_obscured_coin_can_use_its_own_credit(self):
        sim = SimulatedLag(2)
        sim.b.normal[542:669,786:1372] = [65,65,65]
        sim.income = lambda: 91+len(sim.when)-int(sim.elapsed < sim.when[-1][1]+1350) if sim.when else 91
        self.assertTrue(sim.run())
        self.assertEqual(len(sim.b.moves),2)
        self.assertEqual(sim.e._fund_guard.coin.call_count,2)

    def test_hidden_settlement_waits_for_late_credit_once(self):
        sim = SimulatedLag(1,settlement=True,visible=False)
        sim.income = lambda: 91+int(sim.elapsed>=1550)
        self.assertTrue(sim.run())
        self.assertEqual(len(sim.b.moves),1)
        self.assertEqual(len(sim.b.clicks),6)
        sim.e._fund_guard.coin.assert_called_once()

    def test_hidden_settlement_without_credit_never_sells(self):
        sim = SimulatedLag(1,settlement=True,visible=False)
        sim.income = lambda: 91
        with self.assertRaisesRegex(RuntimeError, '到账'):
            sim.run()
        self.assertEqual(len(sim.b.moves),1)
        sim.e._fund_guard.coin.assert_not_called()
        self.assertLess(sim.elapsed,3000)

    def test_one_panel_and_four_unresponsive_hidden_cells_block_sale(self):
        sim = SimulatedLag(1,settlement=True,visible=False,reveal_empty=False)
        with self.assertRaisesRegex(RuntimeError, '第 2 格单击无响应'):
            sim.run()
        self.assertEqual(len(sim.b.clicks),3)
        self.assertFalse(sim.b.moves)
        sim.e._fund_guard.coin.assert_not_called()

    def test_interrupts_while_waiting_do_not_send_another_input(self):
        for when in ('stop_ms','corner_ms','lose_focus_ms'):
            with self.subTest(when=when):
                sim = SimulatedLag(1)
                sim.delay_ms = 1650
                setattr(sim,when,680)
                if when=='lose_focus_ms':
                    with self.assertRaisesRegex(RuntimeError,'失焦'):
                        sim.run()
                else:
                    self.assertFalse(sim.run())
                self.assertEqual(len(sim.b.moves),1)
                self.assertLess(sim.elapsed,900)
                sim.e._fund_guard.coin.assert_not_called()

    def test_five_cleared_without_extra_wait(self):
        sim = SimulatedLag(5)
        self.assertTrue(sim.run())
        self.assertEqual(sim.elapsed,5*(160+80)+80)
        self.assertEqual(sim.e._fund_guard.coin.call_count,5)
        self.assertFalse(sim.b.clicks)


if __name__=='__main__':
    unittest.main()
