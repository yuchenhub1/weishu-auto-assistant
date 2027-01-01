"""Offline probes with a simulated window. No Windows input or live game."""
import unittest, tempfile, threading
from pathlib import Path
from unittest.mock import Mock,patch

import cv2
import numpy as np

import core, coin_probe, coin_temporal, prts_catalog, reward_bench
from test_coin_feedback import fixture
from test_coin_vision import builtins


def button():
    f=Path(__file__).parent/'assets'/'coin_feedback'/'destroy.png'
    return cv2.imdecode(np.fromfile(f,np.uint8),1)[:,:,::-1]


class Sim:
    def __init__(self):
        self.normal=np.full((1080,1920,3),150,np.uint8)
        self.normal[704:749,1508:1695]=coin_probe._anchor()[:,:,None]
        self.panel=fixture(True,False)
        btn=button()
        self.panel[470:470+btn.shape[0],900:900+btn.shape[1]]=btn
        self.dragging=fixture(True,True)
        self.state='normal'
        self.coins={1,4}
        self.clicks=[]
        self.moves=[]
        self.active=True
        self.stuck=False

    def cursor_pos(self):return (120,190)
    def client_size(self,_):return (1920,1080)
    def client_origin(self,_):return (0,0)
    def is_foreground(self,_):return self.active

    def grab(self,box):
        x,y,w,h=box
        return getattr(self,self.state)[y:y+h,x:x+w]

    def click(self,x,y):
        self.clicks.append((x,y))
        if self.state=='panel':
            assert (x,y)==(1517,940)
            if not self.stuck:self.state='normal'
        else:
            assert 786<=x<1372 and 542<=y<669
            self.selected=(x-786)*5//586
            if self.selected in self.coins:self.state='panel'

    def drag(self,x,y,tx,ty,**kw):
        self.state='dragging'
        actual=kw['adjust_target']()
        slot=(x-786)*5//586
        self.coins.remove(slot)
        self.moves.append((slot,actual))
        self.state='normal'


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.b=Sim()
        self.cfg=core.ClickerConfig(target_window='game',relative_to_window=True,
            click_x=1800,click_y=720,region_left=361,region_top=800,region_width=1313,
            region_height=279,coin_region_left=786,coin_region_top=542,coin_region_width=586,
            coin_region_height=127,coin_click_verify=True)
        self.e=core.Engine(self.cfg,self.b)
        self.e._stop_event.wait=Mock(side_effect=lambda t:self.e._stop_event.is_set())
        self.e._adjust_coin_target_after_zoom=Mock(return_value=(765,705))

    def probe(self):
        return coin_probe.Probe(self.b,self.cfg,self.e._stop_event,lambda text:None)

    def settle(self,body=True,credit=True):
        from fund_cycle import Cycle
        import coin_decision
        self.cfg.money_region_left,self.cfg.money_region_top=1788,808
        self.cfg.money_region_width,self.cfg.money_region_height=44,26
        self.cfg.coin_click_verify=False
        self.e._fund_guard.balance=91
        cycle=Cycle(self.e,self.cfg,[],[],[],Mock(),{},builtins())
        cycle.bodies={0:Mock()}
        layout=Mock()
        layout.target.return_value=(700,685)
        def balance(*args):
            return (91+2*len(self.b.moves) if credit else 91,.99)
        with patch('core.read_funds',side_effect=balance),patch('coin_decision.scan',wraps=coin_decision.scan) as scan:
            try:
                return cycle.settle_coins(layout,{0:0} if body else {})
            finally:
                self.assertEqual(scan.call_count,1)
                slots=[(x-786)*5//586 for x,y in self.b.clicks if y<669]
                self.assertEqual(len(slots),len(set(slots)))

    def test_all_five_hidden_one_pass(self):
        self.b.coins=set(range(5))
        self.assertTrue(self.settle())
        self.assertEqual([slot for slot,_ in self.b.moves],[4,3,2,1,0])
        self.assertEqual(len(self.b.clicks),10)
        self.assertFalse(self.b.coins)
        self.assertEqual(len({pos for _,pos in self.b.moves}),1)

    def test_credit_failure_never_reopens_slot(self):
        with self.assertRaisesRegex(RuntimeError,'到账'):
            self.settle(credit=False)
        self.assertEqual(len(self.b.moves),1)

    def test_no_bench_target_with_hidden_coins(self):
        with self.assertRaisesRegex(RuntimeError,'经济余牌'):
            self.settle(body=False)
        self.assertFalse(self.b.moves)

    def test_no_target_when_empty(self):
        self.b.coins.clear()
        self.assertTrue(self.settle(body=False))
        self.assertFalse(self.b.moves)

    def test_clean_slots_need_no_click(self):
        self.b.coins.clear()
        self.b.normal[542:669,786:1372]=[202,185,171]
        self.assertTrue(self.settle(body=False))
        self.assertFalse(self.b.clicks or self.b.moves)

    def test_no_probe_during_routine_sale(self):
        self.assertTrue(self.e._use_equipment_coins(self.cfg,builtins(),700,685,Mock(),economy=True))
        self.assertFalse(self.b.clicks or self.b.moves)

    def test_corner_stops_probe_before_another_input(self):
        self.b.coins={0,4}
        self.b.cursor_pos=lambda: (0,0) if self.b.clicks else (120,190)
        self.assertFalse(self.settle())
        self.assertTrue(self.e._stop_event.is_set())
        self.assertEqual(len(self.b.clicks),1)
        self.assertFalse(self.b.moves)

    def test_corner_stops_routine_drag_after_passive_read(self):
        self.b.normal[580:636,931:987]=builtins()[-1].rgb
        self.b.cursor_pos=lambda:(0,0)
        self.assertFalse(self.e._use_equipment_coins(self.cfg,builtins(),700,685,Mock(),economy=True))
        self.assertTrue(self.e._stop_event.is_set())
        self.assertFalse(self.b.clicks or self.b.moves)

    def test_two_occluded_coins_without_initial_hits(self):
        self.assertTrue(self.settle())
        self.assertEqual([x[0] for x in self.b.moves],[4,1])
        self.assertEqual(self.b.clicks.count((1517,940)),2)
        self.assertFalse(self.b.coins)
        self.assertEqual(self.b.state,'normal')

    def test_trash_without_name_not_coin(self):
        self.b.panel[:,:180]=0
        self.assertIsNone(self.probe().test(1))
        self.assertEqual(self.b.state,'normal')
        self.assertFalse(self.b.moves)

    def test_drag_never_counts_as_single_click(self):
        self.b.panel=self.b.dragging
        with self.assertRaisesRegex(RuntimeError,'拖动界面'):self.probe().test(1)
        self.assertEqual(len(self.b.clicks),1)

    def test_name_missing_during_drag(self):
        self.b.dragging[:,:180]=0
        with self.assertRaisesRegex(RuntimeError,'取消拖动'):
            self.settle()
        self.assertFalse(self.b.moves)

    def test_failed_exit_and_focus_loss(self):
        self.b.stuck=True
        with self.assertRaisesRegex(RuntimeError,'回到原商店'):self.probe().test(1)
        self.assertEqual(len(self.b.clicks),2)
        self.b.active=False
        with self.assertRaises(RuntimeError):self.probe()
        self.assertFalse(self.b.moves)

    def test_anchor_and_stop(self):
        self.b.normal[:]=0
        with self.assertRaises(RuntimeError):self.probe()
        self.e._stop_event.set()
        self.assertFalse(self.e._use_equipment_coins(self.cfg,builtins(),700,685,None))
        self.assertFalse(self.b.clicks)

    def test_multi_frame_ignores_single_match_and_scene_change(self):
        a=np.zeros((127,586,3),np.uint8)
        with patch.object(coin_temporal,'_read',side_effect=[{}, {1:(172,60,.99)}, {}]):
            self.assertFalse(coin_temporal.fuse([a,a,a],[]))
        with patch.object(coin_temporal,'_read',side_effect=[{}, {1:(172,60,.99)}, {1:(171,60,.99)}]):
            self.assertFalse(coin_temporal.fuse([a,a+128,a+128],[]))

    def test_export_and_bind(self):
        with tempfile.TemporaryDirectory() as tmp:
            i=next(i for i,r in enumerate(prts_catalog.entries()) if r['name']=='诗怀雅' and r['skin']=='默认')
            p=prts_catalog.export_body(i,tmp)
            self.assertEqual(p,prts_catalog.export_body(i,tmp))
            t=core.load_body_template(p)
            self.assertEqual(t.model_index,i)
            self.assertEqual(len(prts_catalog.poses(i)),3)

    def test_default_centres(self):
        board=reward_bench.Layout((14,22),(1920,1080))
        for i in range(10):
            x,y=board.target(i)
            self.assertEqual(board.sale_center(x-19,y-40),(x,y))
            self.assertEqual(y,702)
        with self.assertRaises(RuntimeError):board.sale_center(610,410)
