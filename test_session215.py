"""End-to-end transactions with injected inventory and name readings, no OS input."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import numpy as np
import core
import fund_cycle
import run_session
import reward_flow as flow
import test_reward
from test_flow import snapshot,selection_panel
from test_v212 import Shop,settings

def full_observation(api,grab,cfg):
    """The accelerated sale path checks the actual bench and shop in one frame."""
    w,h=api.layout.size
    rgb=np.zeros((h,w,3),np.uint8)
    shop=(cfg.region_left+api.layout.origin[0],cfg.region_top+api.layout.origin[1],
          cfg.region_width,cfg.region_height)
    for box in (api.layout.bounds(),shop):
        left,top,bw,bh=box
        x,y=left-api.layout.origin[0],top-api.layout.origin[1]
        rgb[y:y+bh,x:x+bw]=grab(box)
    return rgb

class SessionTests(unittest.TestCase):
    def setUp(self):
        self.cfg=settings()
        self.shop=Shop()
        self.e=core.Engine(self.cfg,self.shop)
        self.e._stop_event.wait=Mock(return_value=False)
        self.s=self.e.session=run_session.Session(self.e,self.cfg,[0,1,2],[0,1,2],['1','2','3'],{})
        self.row=snapshot({0:1,3:1,4:2,9:2})
        self.s.record(self.row)

    def test_initial_is_protected_and_promotion_is_not_a_pair(self):
        self.assertEqual(self.s.count(),{0:0,1:0,2:0})
        self.s.pending=0
        with self.assertRaisesRegex(RuntimeError,'启动前'):
            self.s.root_merge(snapshot({0:1,4:2,9:2}))
        self.s.ordinary={0,3,4,9}
        self.s.root_merge(snapshot({0:1,4:2,9:2}))
        self.assertEqual(self.s.count(),{0:0,1:2,2:0})
        self.assertEqual(self.s.elites,{0})
        self.s.sold(0,snapshot({4:2,9:2}))
        self.assertEqual(self.s.stats['合成'],1)
        self.assertEqual(self.s.stats['购买'],1)
        self.assertEqual(self.s.stats['出售'],1)
        self.assertEqual(self.s.elites,set())

    def test_protected_pair_purchase_and_reward_sale(self):
        case=test_reward.Workflow()
        case.setUp()
        api,e=case.b,case.engine
        s=e.session=run_session.Session(e,case.cfg,[0],[0],['1'],{})
        old={0:2,6:1,7:1,9:3}
        merged={0:2,7:1,9:3}
        s.record(snapshot(old))
        e._purchase=flow.Purchase(api.layout,snapshot(old))
        s.prepare_purchase(0,e._purchase)
        self.assertEqual(s.count()[0],0)
        self.assertFalse(s.ordinary)
        def data():
            return merged if len(api.clicks)<2 or api.keys else {**merged,4:4}
        def grab(box):
            if box==(*api.layout.origin,*api.layout.size):
                return full_observation(api,grab,case.cfg)
            if box==api.layout.bounds():
                raw=test_reward.scene(data())
                return selection_panel(raw) if len(api.clicks)==3 and not api.keys else raw
            return api.reward if len(api.clicks)<2 else api.shop
        api.grab=grab
        e._recognize_bench=lambda *args:snapshot(data())
        s.buy(0,api.layout,case.cfg.region_tuple())
        with patch('sale_identity.inspect',return_value=SimpleNamespace(name='4')):
            self.assertTrue(case.handle())
        self.assertEqual(s.promotion,(0,7))
        self.assertEqual(s.elites,{7})
        self.assertEqual(s.slots,{i:str(n) for i,n in merged.items()})
        self.assertFalse(s.ordinary)
        self.assertIsNone(s.merge_candidate)
        self.assertEqual(api.clicks[2:],[api.layout.target(4)])
        self.assertEqual(api.keys,[88])
        self.assertEqual([s.stats[k] for k in ('购买','合成','奖励','奖励出售')],[1]*4)

    def test_mixed_pair_can_merge_in_a_new_slot(self):
        self.s.ordinary={3}
        history=flow.Purchase(self.shop.layout,snapshot({0:1,3:1,4:2,9:2}))
        self.s.prepare_purchase(0,history)
        self.s.pending=0
        self.s.root_merge(snapshot({2:1,4:2,9:2}),history)
        self.assertEqual(self.s.promotion,(0,2))
        self.assertFalse(self.s.ordinary)
        self.assertEqual(self.s.elites,{2})

    def test_stale_or_mismatched_purchase_cannot_unlock_old_cards(self):
        history=flow.Purchase(self.shop.layout,self.row)
        self.s.prepare_purchase(0,history)
        self.s.pending=0
        after=snapshot({0:1,4:2,9:2})
        for h in (None,flow.Purchase(self.shop.layout,self.row)):
            with self.assertRaisesRegex(RuntimeError,'启动前'):
                self.s.root_merge(after,h)
        history.initial=snapshot({0:1,5:1,4:2,9:2})
        with self.assertRaisesRegex(RuntimeError,'启动前'):
            self.s.root_merge(after,history)
        self.assertFalse(self.s.ordinary or self.s.elites or self.s.stats)

    def test_no_unlock_for_reward_merge_or_known_elite(self):
        history=flow.Purchase(self.shop.layout,self.row)
        self.s.prepare_purchase(0,history)
        with self.assertRaisesRegex(RuntimeError,'旧格'):
            self.s.reward(self.row,snapshot({0:1,4:2,9:2}),0,True)
        self.s.elites.add(0)
        with self.assertRaisesRegex(RuntimeError,'未点击'):
            self.s.prepare_purchase(0,history)
        self.assertIsNone(self.s.merge_candidate)
        self.assertFalse(self.shop.keys or self.shop.clicks)

    def test_transient_third_not_booked_before_reward(self):
        self.s.prepare_purchase(0,flow.Purchase(self.shop.layout,self.row))
        self.e._recognize_bench=Mock(return_value=snapshot({0:1,3:1,4:2,9:2,7:1}))
        with patch('core.find_reward_option_centers',side_effect=[[],[],[(1,2)]]):
            self.s.buy(0,self.shop.layout,self.cfg.region_tuple())
        self.assertEqual(self.s.pending,0)
        self.assertIs(self.s.row,self.row)
        self.assertFalse(self.s.ordinary)

    def test_unknown_or_wrong_name_cannot_sell(self):
        for name in ('','琳琅诗怀雅'):
            with patch('sale_identity.inspect',return_value=SimpleNamespace(name=name)):
                with self.assertRaisesRegex(RuntimeError,'未出售'):
                    self.s.verify(self.shop.layout,'诗怀雅')
        self.assertFalse(self.shop.keys or self.shop.clicks)

    def test_purchase_then_unexpected_move(self):
        new=snapshot({0:1,3:1,4:2,9:2,6:3})
        self.e._recognize_bench=Mock(return_value=new)
        self.s.buy(2,self.shop.layout,self.cfg.region_tuple())
        self.assertEqual(self.s.count()[2],1)
        self.assertEqual(self.s.new_slot,6)
        self.s.stable=Mock(return_value=self.row)
        with self.assertRaisesRegex(RuntimeError,'记录不符'):
            self.s.reconcile(self.shop.layout)

    def test_purchase_no_effect_not_recorded(self):
        self.e._recognize_bench=Mock(return_value=self.row)
        with self.assertRaisesRegex(RuntimeError,'未确认购入'):
            self.s.buy(2,self.shop.layout,self.cfg.region_tuple())
        self.assertEqual(self.s.stats['购买'],0)

    def test_budget_and_free(self):
        self.s.reserve=15
        m=core.MatchResult(template_index=0,score=.94)
        self.s.planner.choose=Mock(return_value=m)
        with patch('shop_prices.price',return_value=3):
            self.assertEqual(self.s.choose(None,[],[0],{},False,17)[0].template_index,-1)
            self.assertEqual(self.s.choose(None,[],[0],{},False,18)[1],3)
        with patch('shop_prices.price',return_value=None):
            self.assertEqual(self.s.choose(None,[],[0],{},False,99)[0].template_index,-1)
        with patch('shop_prices.price',return_value=0):
            self.assertEqual(self.s.choose(None,[],[0],{},False,15)[1],0)

    def test_goal_filter_and_complete(self):
        self.cfg.strategy={'targets':{'奥术':999,'远见':999},'priority':'诗怀雅'}
        self.assertEqual(self.cfg.clone().strategy,self.cfg.strategy)
        s=run_session.Session(self.e,self.cfg,[0,1,2],[0,1,2],['诗怀雅','逻各斯','黍'],{})
        with patch('pacts.scan',return_value={'奥术':999,'远见':987}):
            self.assertTrue(s.scan(self.shop.layout))
        self.assertEqual(s.filter([0,1,2]),[0,1,2])
        s.progress.values={'远见':999,'奥术':987}
        self.assertEqual(s.filter([0,1,2]),[0,1])
        s.need_scan=True
        with patch('pacts.scan',return_value={'奥术':999}):
            s.scan(self.shop.layout)
        self.assertTrue(self.e._stop_event.is_set())

    def test_local_sample_retention_and_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(52):
                run_session.sample(tmp,'<script>',{'money':np.zeros((10,10,3),np.uint8)},{})
            files=list(Path(tmp).rglob('case-*.html'))
            self.assertEqual(len(files),50)
            self.assertNotIn('<script>',files[-1].read_text('utf8'))

    def test_three_nested_rewards(self):
        case=test_reward.Workflow()
        case.setUp()
        api=case.b
        e=case.engine
        session=e.session=run_session.Session(e,case.cfg,[],[],[],{})
        row={0:1,1:1,2:2,3:2}
        session.record(snapshot(row))
        session.ordinary=set(row)
        opts=[api.reward.copy() for _ in range(3)]
        for i in range(3):opts[i][95:,:,:]=(0,150,10)[i]
        def data():
            n,k=len(api.clicks),len(api.keys)
            if n<2:return row
            if n<4:return {1:1,2:2,3:2}
            if n<6:return {1:1,3:2}
            return [{1:1,3:2,4:3},{1:1,3:2},{1:1},{}][k]
        def grab(box):
            n,k=len(api.clicks),len(api.keys)
            if box==(*api.layout.origin,*api.layout.size):
                return full_observation(api,grab,case.cfg)
            if box==api.layout.bounds():
                raw=test_reward.scene(data())
                return selection_panel(raw) if n==7+k else raw
            return opts[n//2] if n<6 else api.shop
        api.grab=grab
        e._recognize_bench=lambda *a:snapshot(data())
        def identity(_):
            return SimpleNamespace(name=str(3-len(api.keys)))
        with patch('sale_identity.inspect',side_effect=identity):
            self.assertTrue(case.handle())
        self.assertEqual(api.keys,[88,88,88])
        self.assertEqual(api.clicks[-3:],[api.layout.target(i) for i in (4,3,1)])
        self.assertEqual(session.stats['奖励出售'],3)
        self.assertEqual(session.stats['合成'],2)
        self.assertEqual(session.slots,{})

    def test_liquidate_only_authorized_slots(self):
        from test_v212 import Funds
        case=Funds()
        case.setUp()
        s=case.e.session=run_session.Session(case.e,case.cfg,[0,1,2],[0,1,2],['A','B','C'],{})
        s.record(case.b.layout.capture(case.b))
        s.slots={0:'A',1:'A',3:'B',4:'B',6:'C',9:'未知'}
        s.ordinary={3,4}
        with patch('sale_identity.inspect',return_value=SimpleNamespace(name='B')):
            case.c.update(19)
        self.assertEqual(case.b.clicks,[4,3])
        self.assertEqual(case.b.keys,[88,88])
        self.assertEqual(s.stats['出售'],2)
        self.assertIn(6,case.b.held)
        self.assertFalse(s.ordinary)

    def test_liquidate_wrong_identity_blocks_key(self):
        from test_v212 import Funds
        case=Funds()
        case.setUp()
        s=case.e.session=run_session.Session(case.e,case.cfg,[0,1,2],[0,1,2],['A','B','C'],{})
        s.slots={4:'B'}
        s.ordinary={4}
        with patch('sale_identity.inspect',return_value=SimpleNamespace(name='A')):
            with self.assertRaisesRegex(RuntimeError,'姓名'):
                case.c.update(19)
        self.assertFalse(case.b.keys)
        self.assertEqual(s.stats['出售'],0)

    def test_funds_spike_cannot_trigger_sale(self):
        self.e.screen_geometry=Mock(return_value=(None,None,(0,0)))
        self.e._fund_guard.check((89,.88))
        self.e._fund_guard.check((89,.89))
        self.e._fund_guard.refresh()
        with patch('core.read_funds',return_value=(9,.95)):
            with self.assertRaisesRegex(RuntimeError,'资金异常跳变'):
                for _ in range(3):self.e._read_money(self.cfg,None)
        self.assertEqual(self.e._fund_guard.balance,89)
        self.assertFalse(self.shop.keys or self.shop.clicks)
