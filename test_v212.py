"""V2.12 offline tests. Input events are always captured by a mock backend."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from types import SimpleNamespace
import numpy as np

import coin_decision,coin_probe,core,fund_cycle as fc,reward_bench as rb,stack_cards
from test_reward import scene
from test_coin_vision import builtins


def settings():
    c=core.ClickerConfig(target_window='game',relative_to_window=True,foreground_only=True,
        click_x=1797,click_y=725,region_left=361,region_top=800,region_width=1313,region_height=279,
        bench_region_left=273,bench_region_top=589,bench_region_width=1230,bench_region_height=192,
        money_region_left=1788,money_region_top=808,money_region_width=44,money_region_height=26,
        fund_cycle=True,template_roles=['economy','stack','stack'],reward_enabled=True,hit_clicks=2,
        templates=['A','B','C'],template_names=['A','B','C'],template_bodies=['bodyA','bodyB','bodyC'],
        template_enabled=[True]*3,money_templates=[str(p) for p in sorted((Path(__file__).parent/'assets/money_digits').glob('*.png'))])
    return c


class Shop:
    def __init__(self):
        self.layout=rb.Layout((0,0),(1920,1080))
        self.held={0:0,1:0,3:1,4:1,6:2,9:9}
        self.keys=[]
        self.clicks=[]
        self.selected=None
        self.active=True
        self.sale=True
        self.panel=True
        self.frame=np.full((1080,1920,3),140,np.uint8)
        self.frame[704:749,1508:1695]=coin_probe._anchor()[:,:,None]
    def client_origin(self,title):return self.layout.origin
    def client_size(self,title):return self.layout.size
    def is_foreground(self,title):return self.active
    def cursor_pos(self):return (120,190)
    def grab(self,box):
        if box==self.layout.bounds():
            row=scene(self.held)
            if self.selected is not None and self.panel:
                row=np.roll(row,-180,axis=1)
                row[:,:350]//=3
            return row
        x,y,w,h=box
        return self.frame[y:y+h,x:x+w]
    def click(self,x,y):
        self.selected=next(i for i in self.held if self.layout.target(i)==(x,y))
        self.clicks.append(self.selected)
    def key_tap(self,vk):
        self.keys.append(vk)
        if self.sale:
            del self.held[self.selected]
            self.selected=None


class Funds(unittest.TestCase):
    def setUp(self):
        self.cfg=settings()
        self.b=Shop()
        self.e=core.Engine(self.cfg,self.b)
        self.e._stop_event.wait=Mock(side_effect=lambda s:self.e._stop_event.is_set())
        self.e._read_money=Mock(return_value=(19,.94))
        self.e._recognize_bench=lambda layout:layout.capture(self.b)
        self.c=fc.Cycle(self.e,self.cfg,[0,1,2],[],['A','B','C'],None,{i:SimpleNamespace(model_index=None) for i in range(3)})
        self.c.identify=lambda row,group:{i:j for i,j in self.b.held.items() if j<3 and self.c.roles[j]==group}

    def test_validation(self):
        self.cfg.clone().validate()
        for low,high in [(20,20),(40,20),(0,10)]:
            self.cfg.fund_low,self.cfg.fund_high=low,high
            with self.assertRaises(ValueError):self.cfg.validate()
        self.cfg.fund_low,self.cfg.fund_high=20,90
        self.cfg.template_roles=['stack']*3
        with self.assertRaises(ValueError):self.cfg.validate()

    def test_strict_bounds_and_middle(self):
        self.assertEqual(fc.phase(None,20,20,90),'stack')
        for money in (20,42,90):
            self.assertEqual(fc.phase(None,money,20,90),'stack')
            self.assertEqual(fc.phase('economy',money,20,90),'economy')
            self.assertEqual(fc.phase('stack',money,20,90),'stack')
        self.assertEqual(fc.phase('stack',19,20,90),'economy')
        self.assertEqual(fc.phase('economy',91,20,90),'stack')
        self.assertIsNone(fc.phase('stack',None,20,90))

    def test_both_transitions(self):
        self.e._read_money.return_value=(36,.97)
        self.assertFalse(self.c.update(36))
        self.assertTrue(self.c.update(20))
        self.assertEqual(self.c.allowed(),[1,2])
        self.assertFalse(self.b.keys)
        self.e._read_money.return_value=(19,.97)
        self.c.update(19)
        self.assertEqual(self.c.allowed(),[0])
        self.assertEqual(self.b.clicks,[6,4,3])
        self.assertEqual(self.b.held,{0:0,1:0,9:9})
        self.c.update(90)
        self.assertEqual(self.c.mode,'economy')
        self.e._read_money.return_value=(91,.98)
        self.c.update(91)
        self.assertEqual(self.c.allowed(),[1,2])
        self.assertEqual(self.b.held,{9:9})
        self.assertEqual(self.b.keys,[88]*5)

    def test_inconsistent_amount(self):
        self.c.mode='stack'
        self.assertFalse(self.c.update(None))
        self.assertFalse(self.c.update(18))
        self.assertEqual(self.c.mode,'stack')
        self.assertFalse(self.b.clicks)

    def test_promotion_pending(self):
        self.b.held[7]=1
        with self.assertRaisesRegex(RuntimeError,'合成'):self.c.update(19)
        self.assertFalse(self.b.keys)

    def test_reward_interrupts(self):
        with patch.object(core,'find_reward_option_centers',return_value=[(0,0)]*3):
            self.assertFalse(self.c.update(19))
        self.assertFalse(self.b.clicks)

    def test_wrong_panel(self):
        self.b.panel=False
        with self.assertRaisesRegex(RuntimeError,'选中'):self.c.update(19)
        self.assertFalse(self.b.keys)

    def test_no_duplicate_after_failure(self):
        self.b.sale=False
        with self.assertRaisesRegex(RuntimeError,'重复'):self.c.update(19)
        self.assertEqual(len(self.b.keys),1)

    def test_focus_loss(self):
        self.b.active=False
        with self.assertRaises(core.RewardSaleInterrupted):self.c.update(19)
        self.assertFalse(self.b.clicks)

    def test_disabled_defaults(self):
        old=core.ClickerConfig.from_dict({})
        self.assertFalse(old.fund_cycle)
        self.assertEqual((old.fund_low,old.fund_high),(20,90))


class EngineCycle(unittest.TestCase):
    def play(self,amounts,stop_after=6):
        c=settings()
        c.templates=[str(stack_cards.ROOT/(name+'.png')) for name in ('霜叶','锏','仇白')]
        c.template_names=['霜叶','锏','仇白']
        c.template_bodies=[str(stack_cards.ROOT/stack_cards.preload()[n][2]) for n in c.template_names]
        c.verify_delay_ms=0
        c.reward_auto_sell=False
        c.click_interval_ms=10
        b=Shop()
        b.held={0:9}
        for i,p in enumerate(c.templates):
            ref=core.purchase_template(core.load_template(p)).rgb
            x=361+7+i*219
            b.frame[940:940+ref.shape[0],x:x+ref.shape[1]]=ref
        e=core.Engine(c,b)
        e._stop_event.wait=Mock(side_effect=lambda t:e._stop_event.is_set())
        reads=iter(amounts)
        def read(*_):
            value=next(reads,None)
            return (value,.98) if value is not None else None
        e._read_money=read
        def click(x,y):
            b.clicks.append((x,y))
            if len(b.clicks)>=2:e.request_stop()
        b.click=click
        e.run()
        return b,e.state

    def test_buys_only_active_group(self):
        for amount,expected in [(19,0),(20,1),(60,1),(90,1),(91,1)]:
            b,state=self.play([amount]*10)
            self.assertFalse(state.last_error,state.last_error)
            self.assertEqual(len(b.clicks),2)
            self.assertTrue(all((x-361)//219==expected or (expected==1 and (x-361)//219==2) for x,y in b.clicks))

    def test_drop_during_verification(self):
        b,state=self.play([30,30,30,19]+[19]*10)
        self.assertFalse(state.last_error,state.last_error)
        self.assertTrue(all((x-361)//219==0 for x,y in b.clicks))
        self.assertEqual(len(b.clicks),2)

    def test_unreadable_pauses_everything(self):
        b,state=self.play([])
        self.assertFalse(b.clicks)
        self.assertIn('读取资金',state.last_error)


class Presets(unittest.TestCase):
    def test_all_preloaded(self):
        from prts_catalog import entries,model_index
        self.assertEqual(len(stack_cards.preload()),15)
        with tempfile.TemporaryDirectory() as tmp:
            for n in stack_cards.NAMES:
                p,b=stack_cards.install(n,tmp)
                self.assertEqual(entries()[model_index(b)]['name'],n)
                t=core.load_template(p)
                image=np.zeros((279,1313,3),np.uint8)
                image[60:60+t.height,318:318+t.width]=t.rgb
                self.assertEqual(core.best_match(image,[t]).center,(318+t.width//2,60+t.height//2))

    def test_clean_empty_and_unstable(self):
        clean=np.full((127,586,3),[202,185,171],np.uint8)
        blocked=clean.copy()
        blocked[45:91,30:75]=25
        blocked[50:80,155:185]=[255,244,192]
        refs=builtins()
        d=coin_decision.scan(lambda:clean,refs,.7,lambda x:False)
        self.assertEqual([r.status for r in d],['empty']*5)
        it=iter([clean,blocked])
        d=coin_decision.scan(lambda:next(it),refs,.7,lambda x:False)
        self.assertEqual([r.status for r in d],['check','check','empty','empty','empty'])

if __name__=='__main__':unittest.main()
