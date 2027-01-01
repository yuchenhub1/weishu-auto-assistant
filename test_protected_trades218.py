"""F06. Exercise the actual trade methods with in-memory frames and input logs."""
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import core
import fund_cycle
import reward_bench as bench
import reward_flow
import run_session
import test_drag_backend
import test_last_coin
import test_refresh217
import test_reward
import test_v212
import viewport
from test_flow import selection_panel, snapshot

if sys.platform == 'win32':
    import winapi


def interrupt(engine, backend, signal):
    if signal == "stop":
        engine.request_stop("F9")
    elif signal == "focus":
        backend.active = False
    else:
        x, y = backend.layout.origin
        shifted = (x + 121, y)
        backend.layout = bench.Layout(shifted, backend.layout.size)
        if hasattr(backend, "origin"):
            backend.origin = shifted


def interrupt_action(engine, backend, signal):
    # Recording or reporting the new action must not invalidate the last input guard.
    recorder = engine.recorder = Mock()
    recorder.action.side_effect = lambda *_: interrupt(engine, backend, signal)
    return recorder.action


class Table(test_v212.Shop):
    """Cards are indexed from zero here. Only the saved preference starts at one."""
    def __init__(self, cards, origin):
        super().__init__()
        self.layout = bench.Layout(origin, (1920, 1080))
        self.held = dict(cards)
        self.drags = []

    def grab(self, box):
        if box == self.layout.bounds():
            return super().grab(box)
        x, y, w, h = box
        ox, oy = self.layout.origin
        return super().grab((x - ox, y - oy, w, h))

    def drag(self, x, y, tx, ty, **options):
        self.drags.append((self.selected, x, y, tx, ty))
        del self.held[self.selected]
        self.selected = None


class Sales(unittest.TestCase):
    def prepare(self, slot, protected, *, origin=(35, 78), elite=False, other=None):
        cfg = self.cfg = test_v212.settings()
        cfg.fund_cycle = cfg.reward_enabled = False
        cfg.strategy = {"protected_slots": protected, "initial": True}
        cfg.sell_after_select_ms = 1100
        cards = {slot: 1, (slot + 4) % 10: 2, (slot + 7) % 10: 3}
        if other is not None:
            cards[other] = 1
        self.b = Table(cards, origin)
        e = self.e = core.Engine(cfg, self.b)
        e._stop_event.wait = lambda _: e._stop_event.is_set()
        s = self.s = e.session = run_session.Session(e, cfg, [0], [0], ["1"], {})
        s.record_initial(snapshot(cards))
        s.selling = 0
        # Stale permission must not override an explicit protected position.
        if elite:
            s.ordinary.discard(slot)
            s.promotion = (0, slot)
            s.elites.add(slot)
        else:
            s.ordinary.add(slot)
            s.new_slot = slot
        e._use_equipment_coins = Mock(return_value=True)
        e._fund_guard.sale = Mock()
        e._cycle = SimpleNamespace(before_sale=Mock(return_value=True), coins_settled=False)
        self.slot = slot

    def match(self, image, *_):
        h, w = image.shape[:2]
        if (w, h) == (1575, 447):
            return core.BodyMatch(18, 24, 801, 200, (802, 210))
        if w < 300:  # The same-name path uses a crop confined to the ledger slot.
            return core.BodyMatch(18, 24, w // 2, h // 2)
        x, y = self.b.layout.target(self.slot)
        ox, oy = self.b.layout.origin
        return core.BodyMatch(18, 24, x - ox - self.cfg.bench_region_left,
                              y - oy - self.cfg.bench_region_top + 180)

    def sell(self, *, coins=False, drag=False, match=None):
        self.cfg.coin_sell_use_drag = drag
        with patch("core.find_body_match", side_effect=match or self.match), \
                patch("sale_identity.inspect", return_value=SimpleNamespace(name="1")):
            return self.e._sell_new_operator(self.cfg, Mock(), use_coins=coins)

    def assert_untouched(self):
        self.assertEqual((self.b.clicks, self.b.keys, self.b.drags), ([], [], []))
        self.e._fund_guard.sale.assert_not_called()
        if self.e.session:
            self.assertEqual(self.s.stats["出售"], 0)

    def test_all_ten_protected_targets_skip_before_coin_or_sale(self):
        for slot in range(10):
            with self.subTest(slot=slot):
                self.prepare(slot, [slot + 1], elite=slot % 2 == 0)
                self.assertTrue(self.sell(coins=True, drag=True))
                self.assert_untouched()
                self.e._use_equipment_coins.assert_not_called()
                self.e._cycle.before_sale.assert_not_called()
                self.assertIn(slot, self.s.slots)

    def test_protected_ordinary_key_sale_and_same_name_elite(self):
        for elite in (False, True):
            with self.subTest(elite=elite):
                self.prepare(2, [3], elite=elite, other=3, origin=(-1720, 41))
                self.assertTrue(self.sell())
                self.assert_untouched()
                self.assertEqual(self.b.held[3], 1)

    def test_purchase_can_be_booked_but_not_spent_or_sold(self):
        self.prepare(9, [10], origin=(614, 153))
        s = self.s = self.e.session = run_session.Session(self.e, self.cfg, [0], [0], ["1"], {})
        s.record_initial(snapshot({i: n for i, n in self.b.held.items() if i != 9}))
        self.e._recognize_bench = lambda *a: snapshot(self.b.held)
        s.selling = 0
        s.buy(0, self.b.layout, self.e.screen_geometry()[0])
        self.assertEqual((s.stats["购买"], s.slots[9]), (1, "1"))
        self.assertTrue(self.sell(coins=True))
        self.assert_untouched()
        self.e._use_equipment_coins.assert_not_called()

    def test_new_protection_during_final_name_check_vetoes_key_or_drag(self):
        for drag in (False, True):
            with self.subTest(drag=drag):
                self.prepare(4, [3])
                self.s.verify = Mock(side_effect=lambda *_: self.s.protected.add(4))
                try:
                    self.sell(coins=drag, drag=drag)
                except RuntimeError as exc:
                    self.assertRegex(str(exc), "保护")
                self.assertEqual(self.b.clicks, [4])
                self.assertFalse(self.b.keys or self.b.drags)
                self.assertIn(4, self.b.held)
                self.e._fund_guard.sale.assert_not_called()

    def test_same_name_unprotected_purchase_only_sells_new_slot(self):
        self.prepare(8, [10], other=9, origin=(580, -960))
        self.assertTrue(self.sell())
        self.assertEqual((self.b.clicks, self.b.keys), ([8], [88]))
        self.assertEqual(self.b.held[9], 1)
        self.assertEqual(self.s.stats["出售"], 1)
        self.e._fund_guard.sale.assert_called_once()

    def test_drag_sale_never_reacquires_a_protected_duplicate(self):
        self.prepare(8, [10], other=9)
        with self.assertRaisesRegex(RuntimeError, "保护"):
            self.sell(coins=True, drag=True)
        self.assertNotIn(9, self.b.clicks)
        self.assertFalse(self.b.keys or self.b.drags)
        self.assertIn(9, self.b.held)

    def test_guard_after_sale_recording_before_selection(self):
        for signal in ("stop", "focus", "move"):
            with self.subTest(signal=signal):
                self.prepare(3, [3])
                action = interrupt_action(self.e, self.b, signal)
                self.b.click = Mock(side_effect=lambda *_: self.e.request_stop())
                try:
                    self.assertFalse(self.sell())
                except (RuntimeError, InterruptedError) as exc:
                    self.assertRegex(str(exc), "停止|前台|失焦|窗口")
                action.assert_called_once()
                self.b.click.assert_not_called()
                self.assertFalse(self.b.keys or self.b.drags)

    def test_protection_added_while_recording_sale_is_respected(self):
        self.prepare(3, [3])
        self.e._transaction = Mock(side_effect=lambda *_: self.s.protected.add(3))
        with self.assertRaisesRegex(RuntimeError, "保护"):
            self.sell()
        self.assert_untouched()

    def test_final_identity_check_may_interrupt_either_sale_method(self):
        for signal in ("stop", "focus", "move"):
            for drag in (False, True):
                with self.subTest(signal=signal, drag=drag):
                    self.prepare(3, [3])
                    self.s.verify = Mock(side_effect=lambda *_: interrupt(self.e, self.b, signal))
                    try:
                        self.assertFalse(self.sell(coins=drag, drag=drag))
                    except (RuntimeError, InterruptedError) as exc:
                        self.assertRegex(str(exc), "停止|前台|失焦|窗口")
                    self.assertEqual(self.b.clicks, [3])
                    self.assertFalse(self.b.keys or self.b.drags)
                    self.e._fund_guard.sale.assert_not_called()

    def test_unprotected_drag_sale_is_still_enabled(self):
        self.prepare(1, [1, 10], origin=(-1912, 8))
        self.assertTrue(self.sell(coins=True, drag=True))
        self.assertEqual(self.b.clicks, [1])
        self.assertEqual([d[0] for d in self.b.drags], [1])
        self.assertFalse(self.b.keys)
        self.e._use_equipment_coins.assert_called_once()
        self.e._fund_guard.sale.assert_called_once()

    def test_protection_follows_confirmed_merge_to_a_new_position(self):
        self.prepare(5, [2])
        s = self.s = self.e.session = run_session.Session(self.e, self.cfg, [0], [0], ["1"], {})
        old = snapshot({1: 1, 7: 1, 2: 3, 9: 2})
        s.record_initial(old)
        history = reward_flow.Purchase(self.b.layout, old)
        s.prepare_purchase(0, history)
        s.pending = s.selling = 0
        s.root_merge(snapshot(self.b.held), history)
        self.assertIn(5, s.protected)
        self.assertTrue(self.sell(coins=True))
        self.assert_untouched()
        self.e._use_equipment_coins.assert_not_called()

    def test_reacquisition_after_coin_cannot_switch_to_protected_copy(self):
        self.prepare(2, [4], other=3)
        self.e.session = None
        self.e._cycle = None
        slots = iter([2, 3])

        def changed(image, *args):
            self.slot = next(slots)
            return self.match(image, *args)

        try:
            self.assertTrue(self.sell(coins=True, match=changed))
        except RuntimeError as exc:
            self.assertRegex(str(exc), "保护|格位")
        self.assert_untouched()


class Coins(unittest.TestCase):
    def prepare(self, protected, origin=(0, 0)):
        f = self.case = test_last_coin.LastCoin()
        f.setUp()
        f.cfg.strategy = {"protected_slots": protected}
        self.layout = bench.Layout(origin, (1920, 1080))
        ox, oy = origin
        f.b.client_origin = lambda _: origin
        f.e._adjust_coin_target_after_zoom.side_effect = lambda cfg, body, x, y, **kw: (
            round(ox + 960 + cfg.coin_zoom_scale * (x - ox - 960)),
            round(oy + cfg.coin_zoom_scale * (y - oy)))
        f.b.grab = f.b.grab_shop = lambda box: f.visible(
            (box[0] - ox, box[1] - oy, *box[2:]))
        drag = f.b.drag
        f.b.drag = Mock(side_effect=lambda x, y, *a, **kw: drag(x - ox, y - oy, *a, **kw))

    def use(self, target, **options):
        f = self.case
        return f.e._use_equipment_coins(f.cfg, f.refs, *target, Mock(), **options)

    def check_blocked(self, point, **options):
        f = self.case
        try:
            self.assertFalse(self.use(point, **options))
        except RuntimeError as exc:
            self.assertRegex(str(exc), "保护")
        f.b.drag.assert_not_called()
        f.e._fund_guard.coin.assert_not_called()
        self.assertFalse(f.b.clicks or f.b.moves)
        self.assertEqual(f.b.coins, {1})

    def test_direct_coin_routes_check_body_before_vertical_drop_offset(self):
        for slot, origin, options in (
                (0, (-1890, 50), {"promoted": True}),
                (4, (654, 151), {"economy": True}),
                (9, (58, -950), {}),
                (7, (0, 0), {"economy": True, "settlement": Mock()})):
            with self.subTest(slot=slot, origin=origin):
                self.prepare([slot + 1], origin)
                x, y = self.layout.target(slot)
                self.check_blocked((x + 29, y - 31), **options)

    def test_custom_boxes_take_precedence_over_default_column(self):
        self.prepare([6], (-425, 119))
        boxes = [[x + 84, y, w, h] for x, y, w, h in bench.DEFAULT_BOXES]
        self.case.cfg.reward_boxes = boxes
        target = bench.Layout(self.layout.origin, self.layout.size, boxes).target(5)
        self.assertEqual(self.layout.sale_center(*target), self.layout.target(6))
        self.check_blocked(target, economy=True)

    def test_scaled_negative_origin_blocks_before_physical_drag(self):
        self.prepare([7], (-1260, 310))
        f = self.case
        f.b.client_size = lambda _: (1280, 720)
        f.e.backend = viewport.Scaled(f.b, f.cfg.target_window, self.layout.size)
        self.check_blocked(self.layout.target(6), economy=True)

    def test_inherited_slot_blocks_direct_coin_even_without_fixed_targets(self):
        self.prepare([])
        f = self.case
        f.e.session = run_session.Session(f.e, f.cfg, [0], [0], ["1"], {})
        f.e.session.protected.add(6)
        self.check_blocked(self.layout.target(6), promoted=True)

    def test_zoom_cannot_release_on_protected_neighbor(self):
        self.prepare([6], (-1480, 92))
        f = self.case
        adjusted = f.e._adjust_coin_target_after_zoom
        x, y = self.layout.target(5)
        shifted = adjusted.side_effect(f.cfg, None, x, y)
        adjusted.side_effect = None
        adjusted.return_value = shifted
        with self.assertRaisesRegex(RuntimeError, "保护|偏离"):
            self.use(self.layout.target(4), economy=True)
        f.b.drag.assert_called_once()
        self.assertFalse(f.b.moves)
        self.assertEqual(f.b.coins, {1})
        f.e._fund_guard.coin.assert_not_called()

    def test_unprotected_neighbor_receives_coin_once(self):
        self.prepare([4, 6], (-890, 30))
        self.assertTrue(self.use(self.layout.target(4), economy=True))
        self.case.b.drag.assert_called_once()
        self.assertEqual(self.case.b.drag.call_args.kwargs['expected_client'], (-890, 30, 1920, 1080))
        self.case.e._fund_guard.coin.assert_called_once()
        self.assertFalse(self.case.b.coins)

    def test_stop_during_coin_recording_prevents_backend_call(self):
        self.prepare([4, 6])
        f = self.case
        action = interrupt_action(f.e, f.b, "stop")
        self.assertFalse(self.use(self.layout.target(4), economy=True))
        action.assert_called_once()
        f.b.drag.assert_not_called()
        f.e._fund_guard.coin.assert_not_called()

    def test_stop_or_focus_loss_during_zoom_cannot_credit_coin(self):
        for signal in ("stop", "focus"):
            with self.subTest(signal=signal):
                self.prepare([4, 6])
                f = self.case
                point = self.layout.target(4)

                def adjust(*a, **kw):
                    interrupt(f.e, f.b, signal)
                    return point

                f.e._adjust_coin_target_after_zoom.side_effect = adjust
                try:
                    self.assertFalse(self.use(point, economy=True))
                except RuntimeError as exc:
                    self.assertRegex(str(exc), "失焦|前台")
                f.b.drag.assert_called_once()
                self.assertFalse(f.b.moves)
                self.assertEqual(f.b.coins, {1})
                f.e._fund_guard.coin.assert_not_called()


class Rewards(unittest.TestCase):
    def test_guard_after_reward_sale_recording_before_selection(self):
        for signal in ("stop", "focus", "move"):
            with self.subTest(signal=signal):
                case = test_reward.Workflow()
                case.setUp()
                action = interrupt_action(case.engine, case.b, signal)
                try:
                    case.handle()
                except (RuntimeError, InterruptedError) as exc:
                    self.assertRegex(str(exc), "停止|前台|失焦|窗口")
                action.assert_called_once()
                self.assertEqual(len(case.b.clicks), 2)
                self.assertFalse(case.b.keys)

    def claim(self, before, after, protected):
        case = test_reward.Workflow()
        case.setUp()
        b, e, cfg = case.b, case.engine, case.cfg
        cfg.strategy = {"protected_slots": protected, "initial": True}
        cfg.sell_after_select_ms = 1100
        s = e.session = run_session.Session(e, cfg, [0], [0], ["1"], {})
        b.old, b.new = test_reward.scene(before), test_reward.scene(after)
        e._recognize_bench = lambda *a: snapshot(before if len(b.clicks) < 2 or b.keys else after)
        with patch("sale_identity.inspect", return_value=SimpleNamespace(name="1")):
            self.assertTrue(case.handle())
        self.assertEqual(s.stats["奖励"], 1)
        self.assertEqual(b.clicks[0], b.clicks[1])
        return b, s

    def test_reward_is_claimed_and_kept_in_protected_slot(self):
        for before in ({0: 2, 8: 3}, {0: 2, 1: 1, 5: 1, 8: 3}):
            with self.subTest(before=before):
                b, s = self.claim(before, {0: 2, 3: 1, 8: 3}, [4])
                self.assertEqual(len(b.clicks), 2)
                self.assertFalse(b.keys)
                self.assertEqual(s.slots[3], "1")
                self.assertEqual(s.stats["奖励出售"], 0)
                self.assertEqual(s.stats["出售"], 0)

    def test_unprotected_reward_with_old_protected_copy(self):
        b, s = self.claim({0: 2, 8: 1}, {0: 2, 3: 1, 8: 1}, [9])
        self.assertEqual(b.clicks[2:], [b.layout.target(3)])
        self.assertEqual(b.keys, [88])
        self.assertEqual(s.slots[8], "1")
        self.assertEqual(s.stats["奖励出售"], 1)

    def test_reward_merge_inherits_protection_at_new_position(self):
        b, s = self.claim({0: 2, 1: 1, 5: 1, 8: 3}, {0: 2, 3: 1, 8: 3}, [2])
        self.assertIn(3, s.protected)
        self.assertEqual(len(b.clicks), 2)
        self.assertFalse(b.keys)
        self.assertEqual(s.stats["出售"], 0)

    def test_protected_merge_still_allows_next_unprotected_reward(self):
        case = test_reward.Workflow()
        case.setUp()
        b, e, cfg = case.b, case.engine, case.cfg
        cfg.strategy = {"protected_slots": [1], "initial": True}
        cfg.sell_after_select_ms = 1100
        s = e.session = run_session.Session(e, cfg, [0], [0], ["1"], {})
        second = b.reward.copy()
        second[95:] = 150

        def cards():
            if len(b.clicks) < 2:
                return {0: 1, 1: 1, 8: 2}
            if len(b.clicks) < 4 or b.keys:
                return {1: 1, 8: 2}
            return {1: 1, 5: 3, 8: 2}

        def frame(box):
            if box == b.layout.bounds():
                row = test_reward.scene(cards())
                return selection_panel(row) if len(b.clicks) == 5 and not b.keys else row
            if len(b.clicks) < 2:
                return b.reward
            return second if len(b.clicks) < 4 else b.shop

        b.grab = frame
        e._recognize_bench = lambda *a: snapshot(cards())
        with patch("sale_identity.inspect", return_value=SimpleNamespace(name="3")):
            self.assertTrue(case.handle())
        self.assertEqual(b.clicks[4:], [b.layout.target(5)])
        self.assertEqual(b.keys, [88])
        self.assertEqual(s.stats["奖励"], 2)
        self.assertEqual(s.stats["奖励出售"], 1)
        self.assertIn(1, s.protected)


class Liquidation(unittest.TestCase):
    def test_guard_after_cleanup_recording_before_selection(self):
        for signal in ("stop", "focus", "move"):
            with self.subTest(signal=signal):
                f = test_v212.Funds()
                f.setUp()
                action = interrupt_action(f.e, f.b, signal)
                try:
                    f.c.update(19)
                except (RuntimeError, InterruptedError) as exc:
                    self.assertRegex(str(exc), "停止|前台|失焦|窗口")
                action.assert_called_once()
                self.assertFalse(f.b.clicks or f.b.keys)

    def test_both_transitions_preserve_protected_copies(self):
        f = test_v212.Funds()
        f.setUp()
        f.cfg.strategy = {"initial": True, "protected_slots": [2, 5, 10]}
        f.b.held = {0: 0, 1: 0, 3: 1, 4: 1, 6: 2, 9: 2}
        f.e.session = run_session.Session(f.e, f.cfg, range(3), range(3), ["1", "2", "3"], {})
        f.e._recognize_bench = lambda *a: snapshot({i: j + 1 for i, j in f.b.held.items()})
        f.e.session.record_initial(f.e._recognize_bench())
        f.e.session.verify = Mock()
        f.c.mode = fund_cycle.STACK
        f.cfg.sell_after_select_ms = 1100
        f.c.update(19)
        self.assertEqual(f.b.clicks, [6, 3])
        f.e._read_money.return_value = (91, .96)
        f.c.coin_templates = ["offline"]
        f.e._use_equipment_coins = Mock(return_value=True)
        f.c.update(91)
        f.e._use_equipment_coins.assert_called_once()
        self.assertEqual(f.e._use_equipment_coins.call_args.args[2:4], f.b.layout.target(0))
        self.assertEqual(f.b.clicks, [6, 3, 0])
        self.assertEqual(f.b.keys, [88] * 3)
        self.assertEqual(f.b.held, {1: 0, 4: 1, 9: 2})
        self.assertEqual(f.e.session.stats["出售"], 3)


class Purchase(unittest.TestCase):
    def test_unbound_purchase_requires_focus_and_position_on_each_click(self):
        # An equipment-only setup has no bench layout to guard its second click.
        for signal in ('focus', 'move', 'corner'):
            for at in (0, 1):
                with self.subTest(signal=signal, after_clicks=at):
                    self.check_interrupted(signal, at)

    def check_interrupted(self, signal, at):
        api = test_refresh217.Replay()
        api.cfg.bench_region_left = None
        api.limit = 2
        click = api.click
        wait = api.wait

        def trigger(*_):
            if signal == 'corner':
                api.cursor_pos = lambda: (0,0)
            else:
                interrupt(api.engine, api, signal)

        def select(x, y):
            click(x, y)
            if len(api.clicks) == at:
                trigger()

        def bounded_wait(seconds):
            if api.now > 11:
                api.engine.request_stop("end of simulated recording")
            return wait(seconds)

        api.click = select
        api.engine._stop_event.wait = bounded_wait
        if not at:
            api.engine._transaction = Mock(side_effect=trigger)
        api.engine._fund_guard.purchase = Mock()
        try:
            api.run(lambda *_: core.MatchResult(.99, 95, 150, 0, 24, 24))
        except AssertionError as exc:
            self.assertRegex(str(exc), "失焦|前台|窗口")
        if signal == 'corner':
            self.assertIn('左上角',api.engine.state.stop_reason)
        else:
            self.assertRegex(api.engine.state.last_error, "失焦|前台|窗口")
        self.assertEqual(len(api.clicks), at)
        api.engine._fund_guard.purchase.assert_not_called()

    def test_engine_binds_before_scaling_and_releases_after_error(self):
        api = test_refresh217.Replay()
        api.cfg.calibration_size = [1920, 1080]
        bound = test_refresh217.Replay()
        bound.grab = Mock(side_effect=RuntimeError('offline capture interrupted'))
        with patch.object(type(api), 'for_run', create=True, return_value=bound) as bind:
            with self.assertRaisesRegex(AssertionError, 'offline capture interrupted'):
                api.run()
        bind.assert_called_once_with(api, api.engine._stop_event, api.cfg.target_window)
        self.assertIs(api.engine.backend, api)
        self.assertFalse(api.clicks or bound.clicks)


@unittest.skipUnless(sys.platform == 'win32', 'Windows backend')
class NativeGuards(unittest.TestCase):
    point = test_drag_backend.START

    def setUp(self):
        self.d = test_drag_backend.Desktop()
        self.d.pid = 912
        self.d.GetWindowThreadProcessId = lambda hwnd, ptr: setattr(ptr._obj, 'value', self.d.pid) or 1
        self.enterContext(patch.object(winapi, 'user32', self.d))
        self.enterContext(patch.object(winapi, 'time', self.d))
        self.resolve_title = winapi.find_window
        self.find = self.enterContext(patch.object(winapi, 'find_window', return_value=self.d.hwnd))
        self.ui = winapi.WindowsBackend()
        self.stop = threading.Event()
        self.api = self.ui.for_run(self.stop, 'game')

    def test_foreground_title_overlap_is_not_the_selected_game(self):
        title = '明日方舟'
        self.d.hwnd = 777
        windows = [(777, '明日方舟攻略 - 浏览器'), (100, title)]
        self.enterContext(patch.object(winapi, 'enum_visible_windows', return_value=windows))
        self.find.side_effect = self.resolve_title
        self.assertEqual(winapi.find_window(title), 100)
        self.assertFalse(winapi.is_foreground(title))
        self.assertFalse(self.ui.is_foreground(title))
        bound = self.ui.for_run(self.stop, title)
        self.assertFalse(bound.is_foreground(title))
        with self.assertRaisesRegex(RuntimeError, '失焦'):
            bound.click(*self.point)
        self.assertFalse(self.d.events)
        self.d.hwnd = 100
        self.assertTrue(winapi.is_foreground(title))
        self.assertTrue(bound.is_foreground(title))

    def test_engine_routes_scaled_purchase_to_the_bound_backend(self):
        from PIL import Image

        api = test_refresh217.Replay()
        api.cfg.bench_region_left = None
        api.cfg.calibration_size = [1920,1080]
        api.engine.backend = self.ui
        api.engine._fund_guard.purchase = Mock()
        self.d.pos = (500, 250)
        self.d.on_sleep = lambda: api.engine.request_stop('F9')
        ox, oy = self.d.origin
        def frame(box):
            x,y,w,h = box
            return api.grab((x-ox,y-oy,w,h))
        def snapshot(bbox, **kwargs):
            l,t,r,b = bbox
            return Image.fromarray(frame((l,t,r-l,b-t)))
        self.enterContext(patch.object(winapi.ImageGrab, 'grab', side_effect=snapshot))
        self.enterContext(patch('shop_capture.capture', side_effect=frame))
        api.run(lambda *_: core.MatchResult(.99, 95, 150, 0, 24, 24))
        self.assertIs(api.engine.backend, self.ui)
        self.assertEqual(api.engine.state.stop_reason, 'F9')
        self.assertEqual(self.d.events, [('set',(ox+round(468*5/6),oy+round(962*5/6)))])
        api.engine._fund_guard.purchase.assert_not_called()
        self.find.assert_called_once_with('game')

    def test_cannot_switch_to_another_window_with_the_same_title(self):
        self.assertTrue(self.api.is_foreground('game'))
        self.find.return_value = self.d.hwnd = 888
        self.assertFalse(self.api.is_foreground('game'))
        self.d.ClientToScreen = Mock(wraps=self.d.ClientToScreen)
        self.d.GetClientRect = Mock(wraps=self.d.GetClientRect)
        self.assertEqual(self.api.client_origin('game'), self.d.origin)
        self.assertEqual(self.api.client_size('game'), self.d.size)
        self.assertEqual(self.d.ClientToScreen.call_args.args[0], 0xA0)
        self.assertEqual(self.d.GetClientRect.call_args.args[0], 0xA0)
        self.find.assert_called_once_with('game')
        self.assertTrue(self.ui.for_run(threading.Event(), 'game').is_foreground('game'))

    def test_recycled_handle_can_neither_capture_nor_send(self):
        self.assertTrue(self.api.is_foreground('game'))
        self.d.pid += 1
        self.assertFalse(self.api.is_foreground('game'))
        self.assertIsNone(self.api.client_origin('game'))
        self.assertIsNone(self.api.client_size('game'))
        image = self.enterContext(patch.object(winapi.ImageGrab, 'grab'))
        shop = self.enterContext(patch('shop_capture.capture'))
        box = (*self.d.origin, *self.d.size)
        for call in (lambda: self.api.grab(box), lambda: self.api.grab_shop(box),
                     lambda: self.api.click(*self.point), lambda: self.api.key_tap(88),
                     lambda: self.api.drag(*self.point, *test_drag_backend.FIRST)):
            with self.assertRaisesRegex(RuntimeError, '失焦'):
                call()
        self.assertFalse(self.d.events)
        image.assert_not_called()
        shop.assert_not_called()

    def test_capture_discards_result_when_window_changes_mid_frame(self):
        def switch(**options):
            self.d.hwnd = 777
            return object()
        self.enterContext(patch.object(winapi.ImageGrab, 'grab', side_effect=switch))
        self.enterContext(patch('shop_capture.capture', side_effect=lambda box: switch()))
        for capture in (self.api.grab, self.api.grab_shop):
            self.d.hwnd = self.find.return_value
            with self.assertRaisesRegex(RuntimeError, '失焦'):
                capture((*self.d.origin, *self.d.size))

    def test_drag_uses_bound_owner_and_releases_without_moving_after_pid_change(self):
        self.assertTrue(self.api.is_foreground('game'))
        self.find.return_value = 888
        def replace():
            if self.d.elapsed >= 70:
                self.d.pid += 1
        self.d.on_sleep = replace
        with self.assertRaisesRegex(RuntimeError, '失焦'):
            self.api.drag(*self.point, *test_drag_backend.FIRST)
        self.find.assert_called_once_with('game')
        self.assertEqual([kind for kind, _ in self.d.events], ['set','move','down','up'])

    def test_change_while_hovering_prevents_click(self):
        for field, value in [('hwnd', 99), ('size', (1280, 720)), ('origin', (-1700, 52)),
                             ('pos', (200, 80)), ('left', True)]:
            with self.subTest(field=field):
                self.d.events.clear()
                with patch.object(self.d, field, getattr(self.d, field)):
                    self.d.on_sleep = lambda: setattr(self.d, field, value)
                    with self.assertRaisesRegex(RuntimeError, "失焦|尺寸|位置|按住"):
                        self.api.click(*self.point)
                self.assertEqual(self.d.events, [('set', self.point)])
        self.find.assert_called_once_with('game')
        self.d.mouse_event.assert_not_called()

    def test_stop_while_hovering_still_works_if_foreground_option_off(self):
        for title in ('game', None):
            with self.subTest(title=title):
                self.stop.clear()
                self.d.events.clear()
                self.d.on_sleep = self.stop.set
                with self.assertRaises(InterruptedError):
                    self.ui.for_run(self.stop, title).click(*self.point)
                self.assertEqual(self.d.events, [('set', self.point)])
        self.d.mouse_event.assert_not_called()

    def test_stop_blocks_all_new_actions_and_cannot_leak_to_next_run(self):
        self.stop.set()
        for call in (lambda: self.api.click(*self.point), lambda: self.api.key_tap(88),
                     lambda: self.api.drag(*self.point, *test_drag_backend.FIRST),
                     lambda: self.api.move_cursor(*self.point)):
            with self.assertRaises(InterruptedError):
                call()
        self.assertFalse(self.d.events)
        self.assertIsNone(self.ui._stop_event)
        self.ui.for_run(threading.Event(), 'game').click(*self.point)
        self.assertEqual(self.d.events, [(kind, self.point) for kind in ('set', 'down', 'up')])
        self.assertEqual(self.d.elapsed, 16)

    def test_reject_changed_client_after_geometry_read(self):
        self.api.client_origin('game')
        self.api.client_size('game')
        self.d.origin = (-1815, 50)
        with self.assertRaisesRegex(RuntimeError, '位置'):
            self.api.click(*self.point)
        self.assertFalse(self.d.events)

    def test_early_rejection_before_moving_pointer(self):
        for field, value, point in [('left', True, self.point), ('hwnd', 1, self.point),
                                    ('left', False, (1400, 380))]:
            with self.subTest(field=field, value=value), patch.object(self.d, field, value):
                with self.assertRaises(RuntimeError):
                    self.api.click(*point)
                self.assertFalse(self.d.events)

    def test_stop_or_focus_change_during_key_preparation_does_not_tap(self):
        self.d.SendInput = Mock(return_value=1)
        self.d.keybd_event = Mock()
        for action in (self.stop.set, lambda: setattr(self.d, 'hwnd', 11)):
            self.stop.clear()
            self.d.MapVirtualKeyW = lambda *_: action() or 0
            with self.assertRaises((InterruptedError, RuntimeError)):
                self.api.key_tap(88)
            self.d.SendInput.assert_not_called()
            self.d.keybd_event.assert_not_called()

    def test_stop_after_key_press_always_releases_once(self):
        events = []
        self.d.SendInput = lambda n,p,s: events.append(p._obj.ki.dwFlags) or 1
        self.d.on_sleep = self.stop.set
        self.api.key_tap(88)
        self.assertEqual(events, [0, winapi.KEYEVENTF_KEYUP])
        self.assertEqual(self.d.elapsed, 60)

    def test_stop_during_failed_send_prevents_fallback_press(self):
        self.d.keybd_event = Mock()
        self.d.SendInput = lambda *_: self.stop.set() or 0
        with self.assertRaises(InterruptedError):
            self.api.key_tap(88)
        self.d.keybd_event.assert_called_once_with(88, 0, winapi.KEYEVENTF_KEYUP, 0)
        self.stop.clear()
        with self.assertRaises(InterruptedError):
            self.api.click(*self.point)
        self.d.mouse_event.assert_called_once_with(winapi.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
