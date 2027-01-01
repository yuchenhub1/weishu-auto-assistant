"""Economic settlement and coin income tests. All inputs use simulated windows."""
import unittest
from unittest.mock import Mock, patch

import coin_credit
import coin_decision
import core
import fund_cycle
import run_session
import sale_identity
import test_catalog
import test_last_coin
import test_v212


class CreditEvidence(unittest.TestCase):
    def test_credit_is_consecutive_and_identical(self):
        credit=coin_credit.Credit(35)
        for value in (36,37,36,None,36,35,38,34,36,True,36,36.0,36):
            self.assertFalse(credit.observe(value))
        self.assertTrue(credit.observe(36))
        credit.reset()
        self.assertFalse(credit.observe(37))
        self.assertTrue(credit.observe(37))

    def test_malformed_balances_never_credit(self):
        for base,value in ((True,2),(None,1),(0,True),(-1,1),(9999,10000),(35,'36')):
            credit=coin_credit.Credit(base)
            self.assertFalse(credit.observe(value))
            self.assertFalse(credit.observe(value))


class OrdinaryCoin(unittest.TestCase):
    def setUp(self):
        f=self.case=test_last_coin.LastCoin()
        f.setUp()
        f.cfg.money_region_left,f.cfg.money_region_top=1788,808
        f.cfg.money_region_width,f.cfg.money_region_height=44,26
        f.e._coin_digits=Mock()
        f.b.normal[542:669,786:1372]=[65,65,65]

    def test_occluded_after_named_coin_and_one_credit(self):
        f=self.case
        with patch('core.read_money_amount',side_effect=[(n,.96) for n in (35,36,37,36,36)]):
            self.assertTrue(f.run_drag())
        self.assertEqual(f.frames,4)
        self.assertFalse(f.b.clicks)
        f.e._fund_guard.coin.assert_called_once()

    def test_drag_without_identity_callback_cannot_credit(self):
        f=self.case
        f.b.drag=Mock(side_effect=lambda *a,**kw:f.b.coins.clear())
        with patch('core.read_money_amount',side_effect=[(n,.96) for n in (35,36,36)]):
            with self.assertRaises(RuntimeError):
                f.run_drag()
        f.e._fund_guard.coin.assert_not_called()

    def test_first_obscured_slot_needs_its_own_credit(self):
        f=self.case
        f.b.coins={1,4}
        with patch('core.read_money_amount',side_effect=[(n,.96) for n in (35,36,36,36,38,38)]):
            self.assertTrue(f.run_drag())
        self.assertEqual(f.e._fund_guard.coin.call_count,2)
        self.assertEqual(f.frames,4)
        self.assertFalse(f.b.clicks)

    def test_rendered_one_credit_with_real_digit_reader(self):
        from test_funds214 import render,T
        f=self.case
        f.cfg.money_region_width,f.cfg.money_region_height=45,23
        f.e._coin_digits=T
        f.b.normal[806:833,1788:1833]=render(35)
        drag=f.b.drag
        def consume(*a,**kw):
            drag(*a,**kw)
            f.b.normal[806:833,1788:1833]=render(36)
        f.b.drag=consume
        self.assertTrue(f.run_drag())
        self.assertEqual(f.frames,2)
        f.e._fund_guard.coin.assert_called_once()


class SettlementCredit(unittest.TestCase):
    def setUp(self):
        f=test_catalog.CatalogTest()
        f.setUp()
        self.b,self.e,self.cfg=f.b,f.e,f.cfg
        self.cfg.money_region_left,self.cfg.money_region_top=1788,808
        self.cfg.money_region_width,self.cfg.money_region_height=44,26
        self.e._fund_guard.balance=91
        self.e._fund_guard.coin=Mock()
        self.refs=test_catalog.builtins()
        self.c=fund_cycle.Cycle(self.e,self.cfg,[],[],[],Mock(),{},self.refs)
        self.c.bodies={0:Mock()}
        self.layout=Mock()
        self.layout.target.return_value=(700,685)

    def settle(self,read):
        with patch('core.read_funds',side_effect=read):
            return self.c.settle_coins(self.layout,{0:0})

    def test_mixed_one_and_two_per_coin(self):
        self.b.coins={1,3,4}
        self.assertTrue(self.settle(lambda *_:([91,92,94,95][len(self.b.moves)],.99)))
        self.assertEqual([i for i,_ in self.b.moves],[4,3,1])
        self.assertEqual(self.e._fund_guard.coin.call_count,3)
        self.assertEqual(self.e._fund_guard.balance,91)
        self.assertEqual(len([y for x,y in self.b.clicks if y<669]),5)

    def test_visible_before_hidden_uses_per_coin_balance(self):
        slots=[coin_decision.Decision('empty',None,'') for _ in range(5)]
        slots[4]=coin_decision.Decision('coin',(525,60,.96),'')
        slots[1]=coin_decision.Decision('check',None,'遮挡')
        with patch('coin_decision.scan',return_value=slots) as scan:
            self.assertTrue(self.settle(lambda *_:([91,92,93][len(self.b.moves)],.99)))
        scan.assert_called_once()
        self.assertEqual([i for i,_ in self.b.moves],[4,1])
        self.assertEqual(len(self.b.clicks),2)

    def test_one_then_two_cannot_count_as_stable(self):
        with self.assertRaisesRegex(RuntimeError,'到账'):
            self.settle([(n,.99) for n in (92,93)*5])
        self.e._fund_guard.coin.assert_not_called()
        self.assertEqual(len(self.b.moves),1)

    def test_returning_coin_blocks_credit(self):
        def reappear(*_):
            left=786+56+117*4-28
            self.b.normal[580:636,left:left+56]=self.refs[-1].rgb
            return 92,.99
        with self.assertRaisesRegex(RuntimeError,'再次出现'):
            self.settle(reappear)
        self.e._fund_guard.coin.assert_not_called()
        self.assertEqual(len(self.b.moves),1)

    def test_focus_loss_during_ocr_blocks_credit(self):
        def lose_focus(*_):
            self.b.active=False
            return 92,.99
        with self.assertRaisesRegex(RuntimeError,'失焦'):
            self.settle(lose_focus)
        self.e._fund_guard.coin.assert_not_called()
        self.assertEqual(len(self.b.moves),1)


class FinalSale(unittest.TestCase):
    def setUp(self):
        f=test_v212.Funds()
        f.setUp()
        self.e,self.c,self.b=f.e,f.c,f.b
        self.b.held={1:0,3:1,9:9}
        self.c.mode=fund_cycle.ECON
        self.c.coin_templates=[Mock()]
        self.c.settle_coins=Mock(return_value=True)
        self.e._read_money.return_value=(91,.98)
        self.s=self.e.session=run_session.Session(self.e,f.cfg,[0,1,2],[0,1,2],['A','B','C'],{})
        self.s.row=self.b.layout.capture(self.b)
        self.s.slots={1:'A',3:'B',9:'未知'}
        self.s.ordinary={3}
        self.s.elites={1}
        self.s.promotion=(0,1)
        self.s.selling=0

    def before_sale(self):
        return self.c.before_sale(self.b.layout,0,1)

    def test_final_elite_settled_once_through_transition(self):
        self.assertTrue(self.before_sale())
        self.c.settle_coins.assert_called_once_with(self.b.layout,{1:0})
        self.assertFalse(self.b.clicks or self.b.keys)
        self.b.held.pop(1)
        self.s.sold(1,self.b.layout.capture(self.b))
        self.c.update(91)
        self.assertEqual(self.c.mode,fund_cycle.STACK)
        self.c.settle_coins.assert_called_once()
        self.assertFalse(self.b.clicks or self.b.keys)

    def test_new_ordinary_sale_before_switch(self):
        self.s.elites.clear()
        self.s.ordinary.add(1)
        self.s.promotion=None
        self.s.new_slot=1
        self.assertTrue(self.before_sale())
        self.c.settle_coins.assert_called_once_with(self.b.layout,{1:0})

    def test_existing_outgoing_target_and_reverse_do_not_precheck(self):
        self.s.ordinary.add(0)
        self.s.slots[0]='A'
        self.assertTrue(self.before_sale())
        self.s.ordinary.remove(0)
        self.c.mode=fund_cycle.STACK
        self.assertTrue(self.before_sale())
        self.e._read_money.assert_not_called()
        self.c.settle_coins.assert_not_called()

    def test_under_threshold_never_assumes_sale_proceeds(self):
        self.e._read_money.return_value=(90,.97)
        self.assertTrue(self.before_sale())
        self.c.settle_coins.assert_not_called()

    def test_recheck_failure_blocks_last_sale(self):
        self.e._read_money.side_effect=[(91,.97),(90,.98)]
        with self.assertRaisesRegex(RuntimeError,'资金读数'):
            self.before_sale()
        self.c.settle_coins.assert_not_called()
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_changed_identity_blocks_before_probe(self):
        self.c.identify=lambda *_:{1:2}
        with self.assertRaisesRegex(RuntimeError,'未通过'):
            self.before_sale()
        self.c.settle_coins.assert_not_called()
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_old_slot_never_becomes_a_target(self):
        self.s.promotion=None
        with self.assertRaisesRegex(RuntimeError,'记录不符'):
            self.before_sale()
        self.c.settle_coins.assert_not_called()

    def test_unknown_name_cannot_authorize_last_target(self):
        self.s.slots[1]=self.s.names[0]='未知'
        with self.assertRaisesRegex(RuntimeError,'记录不符'):
            self.before_sale()
        self.c.settle_coins.assert_not_called()

    def test_interrupted_settlement_blocks_sale(self):
        self.c.settle_coins.return_value=False
        self.assertFalse(self.before_sale())
        self.assertFalse(self.c.coins_settled)
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_sale_relocates_the_target_after_settlement(self):
        self.e._cycle=self.c
        self.e._use_equipment_coins=Mock(return_value=True)
        self.e._handle_reward_screen=Mock(return_value=False)
        x,y=self.b.layout.target(1)
        left,top,_,_=self.c.cfg.bench_region_tuple()
        body=core.BodyMatch(16,20,x-left,y-top+180)
        order=[]
        def find(*_):
            order.append('locate')
            return body
        self.c.settle_coins.side_effect=lambda *_:order.append('settle') or True
        with patch.object(core,'find_body_match',side_effect=find), patch.object(
                sale_identity,'inspect',return_value=sale_identity.Result('A',.99)) as identity:
            self.assertTrue(self.e._sell_new_operator(self.c.cfg,self.c.bodies[0],use_coins=True))
        self.assertEqual(order,['locate','settle','locate'])
        self.assertGreaterEqual(identity.call_count,2)
        self.assertEqual(self.b.clicks,[1])
        self.assertEqual(self.b.keys,[88])
        self.c.update(91)
        self.c.settle_coins.assert_called_once()

    def test_relocated_to_another_slot_blocks_sale(self):
        self.e._cycle=self.c
        self.e._handle_reward_screen=Mock(return_value=False)
        left,top,_,_=self.c.cfg.bench_region_tuple()
        poses=[core.BodyMatch(16,20,x-left,y-top+180) for x,y in map(self.b.layout.target,(1,3))]
        with patch.object(core,'find_body_match',side_effect=poses):
            with self.assertRaisesRegex(RuntimeError,'格位'):
                self.e._sell_new_operator(self.c.cfg,self.c.bodies[0],use_coins=False)
        self.c.settle_coins.assert_called_once()
        self.assertFalse(self.b.clicks or self.b.keys)
