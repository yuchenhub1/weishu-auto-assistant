"""Fund-cycle equipment policy. Fake inputs only."""
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import fund_cycle as fc
from test_v212 import settings
import test_v212


class CoinPolicy(unittest.TestCase):
    def test_restore_per_card_settings_after_disabling_switch(self):
        cfg=settings()
        cfg.template_use_coins=[True,True,True]
        cfg.template_enabled=[True,False,True]
        cfg.template_roles=[fc.ECON,fc.STACK,fc.STACK]
        self.assertEqual(cfg.use_coins_template_indices(),[0])
        cfg.fund_cycle=False
        self.assertEqual(cfg.use_coins_template_indices(),[0,2])
        self.assertEqual(cfg.template_use_coins,[True,True,True])

    def test_stack_old_flag_does_not_require_coin_region(self):
        cfg=settings()
        cfg.template_use_coins=[False,True,True]
        cfg.template_elite_sell=[True,True,True]
        self.assertIsNone(cfg.coin_region_tuple())
        self.assertFalse(cfg.coin_templates)
        cfg.validate()
        self.assertEqual(cfg.use_coins_template_indices(),[])

    def test_role_reassignment_uses_current_group(self):
        cfg=settings()
        cfg.template_roles=[fc.STACK,'none',fc.ECON]
        cfg.template_use_coins=[True,True,True]
        self.assertEqual(cfg.use_coins_template_indices(),[2])
        cfg.template_enabled=[True,False,False]
        self.assertFalse(cfg.use_coins_template_indices())

class Settlement(unittest.TestCase):
    def setUp(self):
        f=test_v212.Funds()
        f.setUp()
        self.f=f
        self.c=f.c
        self.c.coin_templates=[Mock()]
        self.c.settle_coins=Mock(return_value=True)
        self.c.mode=fc.ECON
        self.f.e._read_money.return_value=(91,.95)

    def test_one_check_before_economy_cleanup(self):
        self.c.settle_coins.side_effect=lambda *_:not self.f.b.keys
        self.c.update(91)
        self.assertEqual(self.c.mode,fc.STACK)
        self.assertEqual(self.f.b.clicks,[1,0])
        self.assertEqual(self.f.b.keys,[88,88])
        for v in (92,80,45,20):
            self.assertTrue(self.c.update(v))
        self.c.settle_coins.assert_called_once()

    def test_no_scan_at_startup_or_reverse_transition(self):
        self.c.mode=None
        self.c.update(91)
        self.assertEqual(self.c.mode,fc.STACK)
        self.f.e._read_money.return_value=(19,.95)
        self.c.update(19)
        self.assertEqual(self.c.mode,fc.ECON)
        self.c.settle_coins.assert_not_called()

    def test_recheck_threshold_before_settling(self):
        self.f.e._read_money.side_effect=[(91,.9),(89,.9)]
        self.c.update(91)
        self.c.settle_coins.assert_not_called()
        self.assertFalse(self.f.b.keys)
        self.assertEqual(self.c.mode,fc.ECON)

    def test_stop_sale_on_unconfirmed_settlement(self):
        self.c.settle_coins.return_value=False
        self.c.update(91)
        self.assertEqual(self.c.mode,fc.ECON)
        self.assertFalse(self.f.b.keys or self.f.b.clicks)

    def test_retry_cleanup_does_not_repeat_settlement(self):
        self.f.e._read_money.side_effect=[(91,.9),(91,.9),None,(91,.9),(91,.9)]
        self.c.update(91)
        self.assertEqual(self.c.mode,fc.ECON)
        self.c.update(91)
        self.assertEqual(self.c.mode,fc.STACK)
        self.c.settle_coins.assert_called_once()

class EconomicPurchases(unittest.TestCase):
    def setUp(self):
        f=test_v212.Funds()
        f.setUp()
        self.f=f
        f.cfg.template_use_coins=[True,True,True]
        self.c=fc.Cycle(f.e,f.cfg,[0,1,2],[],['A','B','C'],None,
                        {i:SimpleNamespace(model_index=None) for i in range(3)},['ref'])
        self.c.identify=f.c.identify
        self.c.mode=fc.ECON
        self.s=f.e.session=SimpleNamespace(ordinary={0,1},slots={0:'A',1:'A'},names=['A','B','C'],
            pending=None,new_slot=0,row=f.b.layout.capture(f.b))
        f.e._use_equipment_coins=Mock(return_value=True)

    def test_first_and_second_check_third_waits_for_reward(self):
        for i in (0,1):
            self.s.new_slot=i
            self.assertTrue(self.c.after_purchase(self.f.b.layout,0))
            call=self.f.e._use_equipment_coins.call_args
            self.assertEqual(call.args[2:4],self.f.b.layout.target(i))
            self.assertEqual(call.kwargs,{'economy':True})
        self.s.pending=0
        self.assertTrue(self.c.after_purchase(self.f.b.layout,0))
        self.assertEqual(self.f.e._use_equipment_coins.call_count,2)
        self.assertFalse(self.f.b.keys or self.f.b.clicks)

    def test_stack_never_scans_even_with_legacy_flags(self):
        self.c.mode=fc.STACK
        for j in [0,1,2]:
            self.assertTrue(self.c.after_purchase(self.f.b.layout,j))
        self.f.e._use_equipment_coins.assert_not_called()

    def test_old_or_moved_slot_not_used(self):
        self.s.ordinary.remove(0)
        with self.assertRaisesRegex(RuntimeError,'格位'):
            self.c.after_purchase(self.f.b.layout,0)
        self.s.ordinary.add(0)
        self.f.b.held.pop(0)
        with self.assertRaisesRegex(RuntimeError,'复核'):
            self.c.after_purchase(self.f.b.layout,0)
        self.f.e._use_equipment_coins.assert_not_called()

    def test_batch_uses_first_outgoing_sale_then_cleans_rest(self):
        f=self.f
        f.e._read_money.return_value=(93,.98)
        f.e.session=None
        order=[]
        click=f.b.click
        def observe(x,y):
            order.append(('sell',x,y))
            click(x,y)
        f.b.click=observe
        def use(cfg,coins,x,y,body,**kwargs):
            order.append(('coins',x,y))
            return True
        f.e._use_equipment_coins.side_effect=use
        self.c.update(93)
        self.assertIs(f.e._use_equipment_coins.call_args.kwargs["settlement"],self.c)
        self.assertEqual(order,[('coins',*f.b.layout.target(1)),('sell',*f.b.layout.target(1)),
                                ('sell',*f.b.layout.target(0))])
        self.assertEqual(self.c.mode,fc.STACK)

    def visible_coins(self, backend, coin):
        grab = backend.grab
        def draw(box):
            image = grab(box).copy()
            if box == (786,542,586,127) and backend.state == 'normal':
                for i in backend.coins:
                    x = 56 + i*117
                    image[38:94,x-28:x+28] = coin
                    image[74:94,x-28:x+28] = 0
            return image
        backend.grab = draw

    def test_no_target_empty_passes_but_coin_stops_without_drag(self):
        from test_catalog import CatalogTest,builtins
        f=CatalogTest()
        f.setUp()
        self.visible_coins(f.b,builtins()[-1].rgb)
        f.b.coins.clear()
        self.assertTrue(f.e._use_equipment_coins(f.cfg,builtins(),None,None,None,economy=True))
        f.b.coins={2}
        with self.assertRaisesRegex(RuntimeError,'经济余牌'):
            f.e._use_equipment_coins(f.cfg,builtins(),None,None,None,economy=True)
        self.assertFalse(f.b.moves or f.b.clicks)

    def test_five_coins_are_all_drained_to_one_target(self):
        from test_catalog import CatalogTest,builtins
        f=CatalogTest()
        f.setUp()
        # A cleared cell must have a visible, low-texture floor. Flat grey is
        # indeterminate and is covered by the separate occlusion regression.
        f.b.normal[542:669,786:1372]=[202,185,171]
        self.visible_coins(f.b,builtins()[-1].rgb)
        f.b.coins=set(range(5))
        self.assertTrue(f.e._use_equipment_coins(f.cfg,builtins(),700,685,Mock(),economy=True))
        self.assertFalse(f.b.clicks)
        self.assertCountEqual([slot for slot,pos in f.b.moves],range(5))
        self.assertEqual(len({pos for slot,pos in f.b.moves}),1)
        self.assertFalse(f.b.coins)
