"""v2.12.0 multi-round offline inventory and transaction model.

No live window or input APIs. The in-memory board is the source of truth.
Vision boundaries use the existing deterministic test fixtures. Transactions,
promotion recognition, selection checks, ledger updates and switching are real.
"""
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import core
import fund_cycle as fc
import reward_bench as bench
import reward_flow as flow
import run_session
import test_v212
import test_reward
from test_flow import snapshot


class Table:
    def __init__(self, *, initial=False, protected=(), sell_rewards=True, old=None):
        case = test_v212.Funds()
        case.setUp()
        self.e,self.b,self.c,self.cfg = case.e,case.b,case.c,case.cfg
        self.layout=self.b.layout
        cfg=self.cfg
        cfg.strategy={'initial':initial, 'protected_slots':list(protected), 'samples':False}
        cfg.reward_auto_sell=sell_rewards
        cfg.reward_confirm_delay_ms=0
        cfg.sell_after_select_ms=1100
        cfg.region_left,cfg.region_top,cfg.region_width,cfg.region_height=250,740,1600,340
        self.region=cfg.region_tuple()
        cfg.validate()
        self.e.config=cfg.clone()
        self.b.held={9:9, **(old or {})}
        self.e._cycle=self.c
        self.s=self.e.session=run_session.Session(self.e,cfg,range(3),range(3),['0','1','2'],{})
        self.s.record_initial(snapshot(self.b.held))
        self.e._recognize_bench=lambda *_: snapshot(self.b.held)
        self.e._use_equipment_coins=Mock(return_value=True)
        self.reward=test_reward.Backend().reward
        self.claim=None
        self.reward_clicks=0
        self.events=[]
        self.logs=[]
        self.e._log=self.logs.append
        self._click,self._grab,self._tap=self.b.click,self.b.grab,self.b.key_tap
        self.b.grab,self.b.click,self.b.key_tap=self.grab,self.click,self.tap

    def grab(self,box):
        if self.claim is not None and box==self.region:
            return self.reward.copy()
        return self._grab(box)

    def click(self,x,y):
        if self.claim is not None:
            self.reward_clicks+=1
            if self.reward_clicks==2:
                self.b.held=self.claim
                self.claim=None
            return
        self._click(x,y)

    def tap(self,key):
        slot=self.b.selected
        if slot in self.s.protected:
            raise AssertionError(f'protected slot {slot+1} was sold')
        self.events.append(('sell',slot,self.b.held[slot]))
        self._tap(key)

    def name(self,_):
        return SimpleNamespace(name=str(self.b.held.get(self.b.selected,'')))

    def step(self,amount,*,reread=None):
        self.e._read_money.side_effect=None
        self.e._read_money.return_value=(amount if reread is None else reread,.97)
        old=self.c.mode
        with patch('sale_identity.inspect',side_effect=self.name):
            usable=self.c.update(amount)
        if self.c.mode!=old:
            self.e._purchase=None
        return usable

    def prepare(self,j):
        assert j in self.c.allowed()
        self.e._purchase=flow.Purchase(self.layout,snapshot(self.b.held))
        self.s.prepare_purchase(j,self.e._purchase)
        self.s.selling=j

    def buy(self,j,slot):
        assert slot not in self.b.held
        self.prepare(j)
        self.b.held[slot]=j
        self.s.buy(j,self.layout,self.region)
        assert self.s.pending is None and self.s.new_slot==slot
        self.s.selling=None
        self.events.append(('buy',slot,j))

    def promote(self,j,destination,reward,*,sell_elite=True,stale=False):
        self.prepare(j)
        if stale:self.e._purchase.started-=30
        pair=[i for i,n in self.b.held.items() if n==j]
        assert len(pair)==2
        for i in pair:del self.b.held[i]
        assert destination not in self.b.held
        self.b.held[destination]=j
        pos,name=reward
        assert pos not in self.b.held
        self.claim={**self.b.held,pos:name}
        self.reward_clicks=0
        self.s.buy(j,self.layout,self.region)
        assert self.s.pending==j
        with patch('sale_identity.inspect',side_effect=self.name):
            if not self.e._handle_reward_screen(self.cfg,self.reward,self.region,[]):
                raise AssertionError('reward screen not handled')
        assert self.reward_clicks==2
        assert self.s.promotion==(j,destination)
        self.s.selling=j
        if sell_elite:self.sell(j,destination)
        self.s.promotion=self.s.selling=None

    def sell(self,j,slot):
        self.s.selling=j
        x,y=self.layout.target(slot)
        left,top,_,_=self.cfg.bench_region_tuple()
        def match(image,*_):
            h,w=image.shape[:2]
            if w<300:return core.BodyMatch(20,20,w//2,h//2)
            return core.BodyMatch(20,20,x-left,y-top+180)
        with patch('sale_identity.inspect',side_effect=self.name), patch('core.find_body_match',side_effect=match):
            if not self.e._sell_new_operator(self.cfg,self.c.bodies[j]):
                raise AssertionError('sale stopped')
        self.s.selling=None


class Model(unittest.TestCase):
    def test_hysteresis_exhaustive(self):
        for low,high in ((1,2),(20,90),(9997,9999)):
            for start,amount in product((None,fc.STACK,fc.ECON),range(10000)):
                want=fc.ECON if amount<low else fc.STACK if amount>high else start or fc.STACK
                self.assertEqual(fc.phase(start,amount,low,high),want)
            self.assertIsNone(fc.phase(None,None,low,high))

    def test_six_rounds_with_ordinary_leftovers(self):
        t=Table()
        self.assertFalse(t.step(20))
        self.assertEqual(t.c.mode,fc.STACK)
        for n in range(6):
            for group,j,boundary,cross in ((fc.STACK,1,20,19),(fc.ECON,0,90,91)):
                self.assertEqual(t.c.mode,group)
                t.buy(j,0)
                t.buy(j,6)
                if j==1:t.buy(2,3)
                before=dict(t.b.held)
                self.assertTrue(t.step(boundary))
                self.assertFalse(t.step(cross,reread=boundary))
                self.assertFalse(t.step(None))
                self.assertEqual(t.b.held,before)
                self.assertFalse(t.step(cross))
                self.assertEqual(t.s.ordinary,set())
                self.assertEqual(t.s.purchased_slots,set())
                self.assertEqual(t.b.held,{9:9})
                self.assertEqual(t.s.stats['购买'],t.s.stats['出售'])
                self.assertEqual(t.s.stats['出售'],len(t.b.keys))
            self.assertEqual(t.s.stats['切换'],2*(n+1))
        self.assertEqual(len(t.b.keys),30)

    def test_three_rounds_of_real_reward_and_elite_sales(self):
        t=Table()
        t.step(50)
        for _ in range(3):
            for j,money in ((1,19),(0,91)):
                t.buy(j,0)
                t.buy(j,4)
                t.promote(j,3,(7,8))
                self.assertEqual(t.b.held,{9:9})
                self.assertEqual(t.events[-2:],[('sell',7,8),('sell',3,j)])
                self.assertFalse(t.s.elites or t.s.ordinary or t.s.purchased_slots)
                t.step(money)
        self.assertEqual([t.s.stats[k] for k in ('购买','合成','奖励','奖励出售','出售','切换')],
                         [18,6,6,6,12,6])

    def test_opt_in_and_manual_protection_matrix(self):
        for initial,mask in product((False,True),range(4)):
            protected=[1+pos for pos in (0,1) if (1<<pos)&mask]
            t=Table(initial=initial,protected=protected,old={0:1,1:1})
            t.step(19)
            self.assertEqual(t.b.clicks,[p for p in (1,0) if initial and p+1 not in protected])
            self.assertTrue(9 in t.b.held)

    def test_reward_elite_switch_settings_matrix(self):
        for initial,sell_reward,sell_elite,protect_pair,protect_reward in product((False,True),repeat=5):
            opts=(initial,sell_reward,sell_elite,protect_pair,protect_reward)
            with self.subTest(options=opts):
                p=([1] if protect_pair else [])+([8] if protect_reward else [])
                t=Table(initial=initial,sell_rewards=sell_reward,protected=p,old={0:1,4:1})
                t.step(50)
                t.promote(1,3,(7,8),sell_elite=sell_elite)
                self.assertEqual(3 in t.b.held,protect_pair or not sell_elite)
                self.assertEqual(7 in t.b.held,protect_reward or not sell_reward)
                self.assertEqual(t.s.stats['合成'],1)
                self.assertIsNone(t.s.promotion)
                self.assertIsNone(t.s.pending)
                before=dict(t.b.held)
                t.step(19)
                self.assertEqual(t.b.held,before)

    def test_failed_sale_is_not_repeated(self):
        t=Table()
        t.step(50)
        t.buy(1,3)
        t.b.sale=False
        history=t.e._purchase
        with self.assertRaisesRegex(RuntimeError,'不重复按键'):
            t.step(19)
        self.assertEqual(t.s.stats['出售'],0)
        self.assertEqual(t.b.keys,[88])
        self.assertEqual(t.c.mode,fc.STACK)
        self.assertIs(t.e._purchase,history)

    def test_stale_history_cannot_unlock_old_pair_through_engine(self):
        t=Table(old={0:1,4:1})
        t.step(50)
        with self.assertRaisesRegex(RuntimeError,'启动前'):
            t.promote(1,3,(7,8),stale=True)
        self.assertFalse(t.b.keys or t.b.clicks or t.s.purchased_slots)

    def test_missing_reread_retries_only_unsold_not_coin_settlement(self):
        t=Table()
        t.step(19)
        t.c.coin_templates=['coin']
        t.buy(0,4)
        t.e._read_money.side_effect=[(91,.99),(91,.99),None]
        self.assertFalse(t.c.update(91))
        self.assertFalse(t.b.keys)
        t.step(91)
        self.assertEqual(t.b.keys,[88])
        self.assertEqual(t.e._use_equipment_coins.call_count,1)


class Probes(unittest.TestCase):
    """Regressions for protected rewards, stale actions and unexpected inventory."""
    def test_reward_kept_after_switch_if_auto_sale_is_off(self):
        t=Table(sell_rewards=False)
        t.step(40)
        t.buy(1,0)
        t.buy(1,4)
        t.promote(1,3,(7,2))
        self.assertEqual(t.b.held,{7:2,9:9})
        self.assertEqual(t.s.kept_rewards,{7})
        self.assertTrue(t.e.bench_status[7].kept_reward)
        t.buy(2,5)
        t.step(19)
        self.assertEqual(t.b.held,{7:2,9:9},t.events)
        self.assertEqual(t.s.kept_rewards,{7})
        self.assertEqual(t.s.stats['奖励出售'],0)
        self.assertEqual(t.events[-1],('sell',5,2))

    def test_reward_retention_expires_on_merge_but_manual_protection_survives(self):
        for manual,sell_elite,destination in product((False,True),(False,True),(4,7)):
            with self.subTest(manual=manual,sell_elite=sell_elite,destination=destination):
                t=Table(sell_rewards=False,protected=[8] if manual else [])
                t.step(40)
                t.buy(1,0)
                t.buy(1,4)
                t.promote(1,3,(7,2))
                t.buy(2,5)
                t.promote(2,destination,(8,8),sell_elite=sell_elite)
                self.assertEqual(t.s.kept_rewards,{8})
                self.assertEqual(destination in t.s.elites,manual or not sell_elite)
                self.assertEqual(destination in t.s.protected,manual)
                self.assertEqual(t.s.stats['合成'],2)
                before=dict(t.b.held)
                t.step(19)
                self.assertEqual(t.b.held,before)

    def test_retained_economic_reward_does_not_receive_settlement_coins(self):
        t=Table(sell_rewards=False)
        t.step(19)
        t.buy(0,0)
        t.buy(0,4)
        t.promote(0,3,(7,0),sell_elite=False)
        t.c.coin_templates=['coin']
        t.step(91)
        self.assertEqual(t.b.held,{3:0,7:0,9:9})
        self.assertEqual(t.c.mode,fc.STACK)
        t.e._use_equipment_coins.assert_not_called()

    def test_changed_body_in_existing_slot_aborts_without_repeat(self):
        t=Table()
        t.step(50)
        t.buy(1,0)
        grab=t.b.grab
        def replace_other(box):
            image=grab(box)
            if box==t.layout.bounds() and t.b.keys:
                x=bench.BADGES[9]-bench.LEFT
                image[54:164,x+5:x+72]=255-image[54:164,x+5:x+72]
            return image
        t.b.grab=replace_other
        with self.assertRaisesRegex(RuntimeError,'备战|原格'):
            t.sell(1,0)
        self.assertEqual(t.s.stats['出售'],0)
        self.assertEqual(t.b.keys,[88])

    def test_unexpected_unit_added_during_elite_sale_aborts(self):
        t=Table()
        t.step(50)
        t.buy(1,0)
        t.buy(1,4)
        t.promote(1,3,(7,8),sell_elite=False)
        t.s.promotion=(1,3)
        tap=t.b.key_tap
        def surprise(key):
            tap(key)
            t.b.held[5]=2
        t.b.key_tap=surprise
        old_count=t.s.stats['出售']
        with self.assertRaisesRegex(RuntimeError,'备战|原格'):
            t.sell(1,3)
        self.assertEqual(t.s.stats['出售'],old_count)
        self.assertEqual(len(t.b.keys),old_count+1)

    def test_retry_after_transient_reward_signal_has_no_stale_promotion(self):
        t=Table()
        t.step(50)
        t.buy(1,0)
        t.buy(1,4)
        t.buy(2,7)
        grab=t.b.grab
        def flash(box):
            frame=grab(box)
            if len(t.b.keys)==2 and box==(*t.layout.origin,*t.layout.size):
                frame=frame.copy()
                x,y,w,h=t.region
                frame[y:y+h,x:x+w]=t.reward
                t.b.grab=grab
            return frame
        t.b.grab=flash
        self.assertFalse(t.step(19))
        self.assertEqual(t.b.held,{0:1,9:9})
        self.assertEqual(t.s.stats['出售'],2)
        self.assertIsNone(t.e._purchase)
        t.step(19)
        self.assertEqual(t.b.held,{9:9})
        self.assertEqual(t.b.keys,[88]*3)


if __name__=='__main__':
    unittest.main(verbosity=2)
