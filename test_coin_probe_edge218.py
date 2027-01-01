"""Regression tests for a single settlement pass. Only the in-memory backend runs."""
import unittest

import numpy as np

import coin_decision
import coin_probe
import shop_recovery
import test_catalog


class ProbeEdge218(unittest.TestCase):
    def setUp(self):
        self.case = test_catalog.CatalogTest()
        self.case.setUp()
        self.b = self.case.b

    def show_range(self):
        marker = shop_recovery._anchor('attack')
        h,w = marker.shape
        self.b.normal[430:430+h,145:145+w] = marker[:,:,None]
        self.assertTrue(coin_probe.shop_visible(self.b.normal))
        self.assertFalse(coin_probe.detail_visible(self.b.normal))

    def test_transition_cannot_start_a_pass(self):
        self.show_range()
        with self.assertRaisesRegex(RuntimeError,'正常商店'):
            self.case.probe()
        self.assertFalse(self.b.clicks)

    def test_transition_cannot_click_or_look_like_return_to_shop(self):
        probe = self.case.probe()
        self.show_range()
        with self.assertRaisesRegex(RuntimeError,'商店状态已变化'):
            probe.test(1)
        with self.assertRaisesRegex(RuntimeError,'回到原商店'):
            probe.ready()
        self.assertFalse(self.b.clicks or self.b.moves)

    def test_operator_selected_instead_of_hidden_coin_blocks_settlement(self):
        self.b.coins = {1}
        self.b.panel[:] = 0
        marker = coin_probe._skill()
        h,w = marker.shape
        self.b.panel[520:520+h,60:60+w] = marker[:,:,None]
        with self.assertRaisesRegex(RuntimeError,'干员详情'):
            self.case.settle()
        self.assertEqual(self.b.coins,{1})
        self.assertFalse(self.b.moves)
        self.assertEqual(len(self.b.clicks),2)

    def test_duplicate_request_does_not_reopen_an_empty_or_confirmed_slot(self):
        probe = self.case.probe()
        for slot in (0,1):
            probe.test(slot)
            with self.assertRaisesRegex(RuntimeError,'未重复核验'):
                probe.test(slot)
        self.assertEqual(len([y for _,y in self.b.clicks if y<669]),2)
        # A genuinely new pass gets an independent record.
        self.case.probe().test(0)
        self.assertEqual(len([y for _,y in self.b.clicks if y<669]),3)

    def test_click_that_raised_cannot_be_retried_in_this_pass(self):
        probe = self.case.probe()
        issue = self.b.click
        def interrupted(x,y):
            issue(x,y)
            raise InterruptedError()
        self.b.click = interrupted
        with self.assertRaises(InterruptedError):
            probe.test(0)
        with self.assertRaisesRegex(RuntimeError,'未重复核验'):
            probe.test(0)
        self.assertEqual(len(self.b.clicks),1)

    def test_truncated_strip_cannot_pass_as_five_empty_cells(self):
        clean = np.full((127,586,3),(202,185,171),np.uint8)
        for pair in ((clean,clean[:,:512]),(clean[:,:256],clean[:,:256]),
                     (clean,clean[:,:,0]),(None,clean),(clean,None)):
            with self.assertRaisesRegex(RuntimeError,'未判定空格'):
                coin_decision.scan(iter(pair).__next__,[],.70,lambda _:False)
        result = coin_decision.scan(lambda:clean,[],.70,lambda _:False)
        self.assertEqual([d.status for d in result],['empty']*5)


if __name__ == '__main__':
    unittest.main()
