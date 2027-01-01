"""V2.15 regressions. No OS inputs or game connection."""
import unittest
from unittest.mock import Mock,patch
import numpy as np
import core, viewport, shop_recovery as sr, stack_cards, test_reward
from test_v212 import Shop,settings

class RefreshTests(unittest.TestCase):
    def test_single_observation_physical_mapping(self):
        api=Shop()
        api.grab=Mock(wraps=api.grab)
        view=viewport.Frame(api,api.layout)
        np.testing.assert_equal(view.grab((25,65,50,30)),api.frame[65:95,25:75])
        api.layout.capture(view)
        self.assertEqual(api.grab.call_count,1)
        with self.assertRaises(ValueError):
            view.grab((-1,0,10,10))

    def test_refresh_waits_for_two_observations_and_ignores_glow(self):
        rng=np.random.default_rng(2141)
        row=rng.integers(0,155,(36,120),dtype=np.uint8)
        shine=row.copy()
        shine[:,20:40]+=80
        flip=np.roll(row,7,axis=0)
        new=np.roll(row,21,axis=1)
        rec=sr.Recovery()
        engine=Mock()
        with patch('shop_recovery.monotonic',return_value=1) as now:
            self.assertTrue(rec._watch(engine,row))
            rec.refreshed()
            for t,sig in [(1.1,shine),(1.2,flip),(1.26,new),(1.28,new)]:
                now.return_value=t
                self.assertFalse(rec._watch(engine,sig))
            now.return_value=1.32
            self.assertTrue(rec._watch(engine,new))

    def test_funds_must_use_distinct_frames(self):
        api=Shop()
        cfg=settings()
        e=core.Engine(cfg,api)
        e._stop_event.wait=Mock(return_value=False)
        f=viewport.Frame(api,api.layout)
        p=f.prior=viewport.Frame(api,api.layout)
        with patch('core.read_funds',side_effect=[(39,.9),(39,.91)]) as read:
            self.assertEqual(e._read_money(cfg,None,f)[0],39)
            self.assertEqual([a.args[0] for a in read.call_args_list],[p,f])
            self.assertIsNone(f.prior)
        e._fund_guard.refresh()
        f.prior=viewport.Frame(api,api.layout)
        with patch('core.read_funds',side_effect=[(38,.99),None,None,None]):
            self.assertIsNone(e._read_money(cfg,None,f))
        self.assertEqual(e._fund_guard.balance,39)

    def test_target_arriving_during_fund_check_vetoes_refresh(self):
        api=Shop()
        cfg=settings()
        cfg.templates=[str(stack_cards.ROOT/(name+'.png')) for name in ('霜叶','忍冬','仇白')]
        cfg.template_names=['霜叶','忍冬','仇白']
        cfg.template_bodies=[str(stack_cards.ROOT/stack_cards.preload()[n][2]) for n in cfg.template_names]
        api.held={0:9}
        e=core.Engine(cfg,api)
        e._stop_event.wait=Mock(side_effect=lambda t:e._stop_event.is_set())
        calls=[]
        def read(*args):
            calls.append(1)
            if len(calls)==3:
                ref=core.purchase_template(core.load_template(cfg.templates[1])).rgb
                api.frame[948:948+ref.shape[0],806:806+ref.shape[1]]=ref
            return (39,.99)
        e._read_money=read
        def click(x,y):
            api.clicks.append((x,y))
            if len(api.clicks)>=2 or y<800:e.request_stop()
        api.click=click
        e.run()
        self.assertFalse(e.state.last_error,e.state.last_error)
        self.assertEqual(len(api.clicks),2)
        self.assertTrue(all(y>800 for x,y in api.clicks))

    def test_sale_pointer_moves_without_click_or_second_key(self):
        case=test_reward.Workflow()
        case.setUp()
        b=case.b
        b.sold=False
        b.cursor_pos=lambda:b.layout.target(3)
        def move(x,y):
            b.sold=True
        b.move_cursor=Mock(side_effect=move)
        self.assertTrue(case.handle())
        b.move_cursor.assert_called_once_with(*b.layout.point(1530,430))
        self.assertEqual(len(b.clicks),3)
        self.assertEqual(b.keys,[88])
        self.assertIn('确认奖励已卖出',case.logs[-1])

    def test_checked_empty_equipment_only_allows_confirmed_promotion(self):
        from test_catalog import CatalogTest,builtins
        c=CatalogTest()
        c.setUp()
        c.b.coins.clear()
        with self.assertRaisesRegex(RuntimeError,'没有找到'):
            c.e._use_equipment_coins(c.cfg,builtins(),700,685,None)
        self.assertTrue(c.e._use_equipment_coins(c.cfg,builtins(),700,685,None,promoted=True))
        self.assertFalse(c.b.moves)

    def test_confirmed_promotion_still_stops_on_failed_coin_drag(self):
        from test_catalog import CatalogTest,builtins
        c=CatalogTest()
        c.setUp()
        c.b.coins={1}
        c.b.normal[580:636,931:987]=builtins()[-1].rgb
        c.b.drag=Mock()
        with self.assertRaises(RuntimeError):
            c.e._use_equipment_coins(c.cfg,builtins(),700,685,None,promoted=True)
        self.assertTrue(c.b.drag.called)
        self.assertFalse(c.b.clicks)
        self.assertEqual(c.b.coins,{1})

    def test_scaled_cursor_only_moves_on_bench(self):
        api=Shop()
        api.client_size=lambda t:(1908,1073)
        api.move_cursor=Mock()
        cfg=settings()
        scaled=viewport.for_window(api,'game',(1920,1080))
        e=core.Engine(cfg,scaled)
        e._clear_sale_cursor(cfg,api.layout)
        api.move_cursor.assert_not_called()
        api.cursor_pos=lambda:scaled.physical(*api.layout.target(6))
        e._clear_sale_cursor(cfg,api.layout)
        api.move_cursor.assert_called_once_with(*scaled.physical(1530,430))
        api.active=False
        with self.assertRaises(core.RewardSaleInterrupted):
            e._clear_sale_cursor(cfg,api.layout)
        self.assertEqual(api.move_cursor.call_count,1)
