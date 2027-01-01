"""Offline ten-slot protection and promotion tests. All inputs use an in-memory shop."""
import unittest
from unittest.mock import Mock, patch

import fund_cycle
import reward_bench as bench
import reward_flow as flow
import run_session
import slot_protection as protection
import test_v212
from test_flow import snapshot


class SlotSettings(unittest.TestCase):
    def test_saved_numbers_are_one_based_sorted_and_never_mutated(self):
        cfg = test_v212.settings()
        self.assertEqual(protection.indices(cfg), frozenset())
        cfg.strategy = {'protected_slots': [10, 1, 3, 10]}
        run_session.validate(cfg)
        self.assertEqual(protection.numbers(cfg.strategy), [1, 3, 10])
        self.assertEqual(protection.indices(cfg.clone()), {0, 2, 9})
        self.assertEqual(cfg.strategy['protected_slots'], [10, 1, 3, 10])
        for i in range(10):
            self.assertEqual(protection.is_protected(cfg,i), i in (0,2,9))

    def test_malformed_config_is_rejected_before_use(self):
        cfg = test_v212.settings()
        for slots in (True, None, '1', 1, {}, [0], [11], [1.0], [False], [True], [1,'2']):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError,'保护格'):
                cfg.strategy = {'protected_slots': slots}
                run_session.validate(cfg)

    def test_invalid_position_cannot_authorize_an_action(self):
        for i in (-1, 10, True, False, 1.0, None, '2'):
            with self.subTest(i=i), self.assertRaises(RuntimeError):
                protection.require_unprotected({},i)

    def test_geometry_respects_zoom_custom_boxes_offset_and_actual_size(self):
        cfg = test_v212.settings()
        cfg.strategy = {'protected_slots': [2, 10]}
        for origin,size,boxes in (((0,0),(1920,1080),()),
                                  ((-1280,32),(1280,720),bench.DEFAULT_BOXES),
                                  ((77,-56),(2560,1440),bench.DEFAULT_BOXES)):
            layout = bench.Layout(origin,size,boxes)
            center = origin[0]+size[0]/2
            def zoom(i):
                return round(center+(layout.target(i)[0]-center)*cfg.coin_zoom_scale)
            for slot in range(10):
                self.assertEqual(protection.slot_at(layout,*layout.target(slot)),slot)
                if slot in (1,9):
                    with self.assertRaisesRegex(RuntimeError,'受保护'):
                        protection.require_drop(cfg,layout,slot,zoom(slot))
                else:
                    protection.require_drop(cfg,layout,slot,zoom(slot))
            with self.assertRaisesRegex(RuntimeError,'受保护'):
                protection.require_drop(cfg,layout,0,zoom(1))
            with self.assertRaisesRegex(RuntimeError,'偏离'):
                protection.require_drop(cfg,layout,0,zoom(2))
            with self.assertRaises(RuntimeError):
                protection.slot_at(layout,*origin)


class ProtectedInventory(unittest.TestCase):
    def setUp(self):
        case = test_v212.Funds()
        case.setUp()
        self.e,self.shop,self.cfg,self.c = case.e,case.b,case.cfg,case.c
        self.layout = self.shop.layout
        self.e._log = Mock()
        self.e._use_equipment_coins = Mock(return_value=True)

    def start(self,held,protected,initial=True):
        self.cfg.strategy = {'initial': initial,'protected_slots': protected}
        self.shop.held = dict(held)
        self.s = self.e.session = run_session.Session(
            self.e,self.cfg,range(3),range(3),['0','1','2'],{})
        self.s.verify = Mock()
        self.s.record_initial(snapshot(held))

    def economic(self):
        self.c.mode = fund_cycle.ECON
        self.c.coin_users = {0}
        self.c.coin_templates = ['coin']
        self.e._read_money.return_value = (91,.97)

    def test_protected_copy_is_skipped_without_exempting_its_twin(self):
        self.start({2: 1, 7: 1, 9: 9}, [8])
        self.c.mode = fund_cycle.STACK
        self.c.update(19)
        self.assertEqual(self.shop.clicks,[2])
        self.assertEqual(self.shop.keys,[88])
        self.assertEqual(self.shop.held,{7: 1,9: 9})
        self.assertEqual(self.c.mode,fund_cycle.ECON)
        self.assertEqual(self.s.stats['出售'],1)
        notices = [c.args[0] for c in self.e._log.call_args_list if '第 8 格受保护' in c.args[0]]
        self.assertEqual(len(notices),1)

    def test_unchecked_old_cards_are_never_unlocked_by_a_protection_list(self):
        self.start({2: 1, 7: 1}, [8], initial=False)
        self.c.mode = fund_cycle.STACK
        self.c.update(19)
        self.assertFalse(self.shop.keys or self.shop.clicks or self.s.ordinary)

    def test_all_protected_keeps_coins_and_moves_to_the_next_group(self):
        self.start({0: 0, 9: 0}, [1,10])
        self.economic()
        self.c.update(91)
        self.assertEqual(self.c.mode,fund_cycle.STACK)
        self.assertTrue(self.c.settle_coins(self.layout,{0:0,9:0}))
        self.e._use_equipment_coins.assert_not_called()
        self.assertFalse(self.shop.clicks or self.shop.keys)

    def test_settlement_uses_first_authorized_copy_not_protected_last_slot(self):
        self.start({0: 0, 9: 0}, [10])
        self.economic()
        self.c.update(91)
        self.e._use_equipment_coins.assert_called_once()
        self.assertEqual(self.e._use_equipment_coins.call_args.args[2:4],self.layout.target(0))
        self.assertEqual(self.shop.clicks,[0])
        self.assertEqual(self.shop.held,{9: 0})

    def test_newly_protected_slot_vetoes_key_after_selection(self):
        self.start({4: 1}, [])
        self.c.mode = fund_cycle.STACK
        self.s.verify.side_effect = lambda *_: self.cfg.strategy['protected_slots'].append(5)
        with self.assertRaisesRegex(RuntimeError,'受保护'):
            self.c.update(19)
        self.assertEqual(self.shop.clicks,[4])
        self.assertFalse(self.shop.keys)
        self.assertEqual(self.s.stats['出售'],0)

    def test_transaction_precedes_each_click_and_only_verified_sales_are_timed(self):
        self.start({2: 1, 7: 1, 9: 9}, [])
        self.c.mode = fund_cycle.STACK
        events=[]
        click=self.shop.click
        self.e._transaction=lambda action: events.append(action)
        self.e.metrics.timing=lambda stage,duration: events.append((stage,duration))
        def select(x,y):
            click(x,y)
            events.append(self.shop.selected)
        self.shop.click=select
        with patch('fund_cycle.time') as clock:
            clock.monotonic.side_effect=[1.,2.5,10.,11.25]
            self.c.update(19)
        self.assertEqual(events,['清理第 8 格余牌',7,('出售',1.5),'清理第 3 格余牌',2,('出售',1.25)])

    def test_failed_sale_has_no_success_timing(self):
        self.start({2: 1}, [])
        self.shop.sale=False
        self.e._transaction=Mock()
        self.e.metrics.timing=Mock()
        with self.assertRaisesRegex(RuntimeError,'未确认余牌售出'):
            self.c.update(19)
        self.e._transaction.assert_called_once_with('清理第 3 格余牌')
        self.e.metrics.timing.assert_not_called()

    def test_no_optional_metrics_callbacks_preserves_legacy_flow(self):
        self.start({2: 1, 9: 9}, [])
        self.e._transaction=None
        self.e.metrics=None
        self.c.update(19)
        self.assertEqual(self.shop.keys,[88])

    def test_ordinary_purchase_is_recorded_without_coin_or_sale_permission(self):
        self.start({2: 1}, [1])
        self.economic()
        self.shop.held[0] = 0
        self.e._recognize_bench = lambda *_: snapshot(self.shop.held)
        self.s.buy(0,self.layout,self.cfg.region_tuple())
        self.assertEqual(self.s.purchased_slots,{0})
        self.assertEqual(self.s.count()[0],1)
        self.assertTrue(self.c.after_purchase(self.layout,0))
        self.e._use_equipment_coins.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,'受保护'):
            self.c.before_sale(self.layout,0,0)
        with self.assertRaisesRegex(RuntimeError,'受保护'):
            self.s.sold(0,snapshot({2: 1}))
        self.assertEqual(self.s.stats['出售'],0)
        self.assertIn(0,self.s.slots)

    def test_protected_leftover_cannot_receive_last_sale_coins(self):
        self.start({0: 0, 1: 0}, [1])
        self.economic()
        self.s.selling = 0
        self.s.new_slot = 1
        self.assertTrue(self.c.before_sale(self.layout,0,1))
        self.e._use_equipment_coins.assert_called_once()
        self.assertEqual(self.e._use_equipment_coins.call_args.args[2:4],self.layout.target(1))

    def test_buy_merge_inherits_protection_after_moving_and_only_while_present(self):
        old = {0: 0, 3: 0, 9: 1}
        self.start(old,[1],initial=False)
        h = flow.Purchase(self.layout,snapshot(old))
        self.s.prepare_purchase(0,h)
        self.s.pending = 0
        self.s.root_merge(snapshot({5: 0, 9: 1}),h)
        self.assertEqual(self.s.protected,{0,5})
        self.assertEqual(self.s.purchased_slots,{5})
        self.assertEqual(self.s.elites,{5})
        display=self.e.bench_status
        self.assertTrue(display[0].manual)
        self.assertEqual(display[0].state,'empty')
        self.assertTrue(display[5].purchased and display[5].elite and display[5].inherited)
        self.assertTrue(display[9].previous)
        self.assertFalse(self.s.ordinary)
        with self.assertRaisesRegex(RuntimeError,'受保护'):
            protection.require_unprotected(self.cfg,5,'出售',self.s)
        self.s.record(snapshot({9: 1}))
        self.assertEqual(self.s.protected,{0})
        self.assertFalse(self.s.purchased_slots or self.s.elites)
        self.assertTrue(display[5].inherited)
        self.assertFalse(self.e.bench_status[5].protected)
        self.assertEqual(protection.numbers(self.cfg),[1])

    def test_reward_merge_inherits_without_being_counted_as_a_purchase(self):
        self.start({0: 0, 3: 0, 9: 1},[1])
        self.s.reward(self.s.row,snapshot({3: 0, 9: 1}),3,True)
        self.assertEqual(self.s.protected,{0,3})
        self.assertFalse(self.s.purchased_slots)
        self.assertFalse(self.e.bench_status[3].purchased)
        self.assertEqual(self.s.stats['奖励'],1)
        with self.assertRaisesRegex(RuntimeError,'受保护'):
            self.s.sold(3,snapshot({9: 1}),reward=True)

    def test_protected_reward_and_other_same_name_purchase_remain_distinct(self):
        self.start({0: 1},[8])
        self.s.reward(self.s.row,snapshot({0:1,7:0}),7,False)
        self.assertTrue(protection.is_protected(self.cfg,7,self.s))
        self.assertFalse(self.s.purchased_slots)
        self.e._recognize_bench = lambda *_: snapshot({0:1,7:0,8:0})
        self.s.buy(0,self.layout,self.cfg.region_tuple())
        self.assertEqual(self.s.purchased_slots,{8})
        self.assertFalse(protection.is_protected(self.cfg,8,self.s))
        self.s.sold(8,snapshot({0:1,7:0}))
        self.assertFalse(self.s.purchased_slots)
        self.assertTrue(protection.is_protected(self.cfg,7,self.s))

    def test_movement_cannot_transfer_purchase_or_sale_permission(self):
        self.start({1:1},[8])
        self.e._recognize_bench = lambda *_: snapshot({1:1,4:0})
        self.s.buy(0,self.layout,self.cfg.region_tuple())
        moved = snapshot({1:1,7:0})
        with self.assertRaisesRegex(RuntimeError,'记录不符'):
            self.s.check_inventory(moved)
        self.s.record(moved)
        self.assertNotIn(7,self.s.ordinary)
        self.assertFalse(self.s.purchased_slots)
        self.assertEqual(self.s.protected,{7})


class SamplePrivacy(unittest.TestCase):
    def setUp(self):
        case=test_v212.Funds()
        case.setUp()
        self.e,self.shop,self.cfg=case.e,case.b,case.cfg
        self.e.diagnostic_root='offline'
        self.s=run_session.Session(self.e,self.cfg,range(3),range(3),['0','1','2'],{})
        save=patch('run_session.sample')
        self.saved=save.start()
        self.addCleanup(save.stop)

    def test_moved_before_sample_never_rebinds(self):
        self.shop.layout=bench.Layout((126,75),self.shop.layout.size)
        self.shop.grab=Mock()
        self.s.log_error('盟约')
        self.shop.grab.assert_not_called()
        self.saved.assert_not_called()

    def test_lost_focus_move_resize_stop_or_short_frame_discards_the_whole_batch(self):
        layout=self.shop.layout
        grab=self.shop.grab
        for issue in ('focus','move','size','stop','short'):
            with self.subTest(issue=issue):
                self.e._stop_event.clear()
                self.shop.active=True
                self.shop.layout=layout
                def changed(box):
                    image=grab(box)
                    if self.shop.grab.call_count==2:
                        if issue=='focus':self.shop.active=False
                        elif issue=='move':self.shop.layout=bench.Layout((10,0),layout.size)
                        elif issue=='size':self.shop.layout=bench.Layout(layout.origin,(1280,720))
                        elif issue=='stop':self.e.request_stop()
                        elif issue=='short':return image[:-1]
                    return image
                self.shop.grab=Mock(side_effect=changed)
                self.s.log_error('盟约')
                self.assertEqual(self.shop.grab.call_count,2)
                self.saved.assert_not_called()
                self.assertFalse(self.s.last_sample)

    def test_name_panel_requires_matching_source_and_full_window(self):
        panel=self.shop.frame
        self.s.log_error('错误','姓名',panel,source_layout=bench.Layout((3,4),self.shop.layout.size))
        self.s.log_error('错误','姓名',panel[:-1],source_layout=self.shop.layout)
        self.saved.assert_not_called()
        self.s.log_error('错误','姓名',panel,source_layout=self.shop.layout)
        self.saved.assert_called_once()
        self.assertEqual(set(self.saved.call_args.args[2]),{'name'})

    def test_valid_pact_strip_guarded_and_only_crops_saved(self):
        self.s.log_error('盟约未确认')
        self.saved.assert_called_once()
        tiles=self.saved.call_args.args[2]
        self.assertEqual(set(tiles),{'shop','money','bench','pacts'})
        self.assertEqual(tiles['pacts'].shape,(120,1920,3))
        self.assertIn('异常',self.s.last_sample)
