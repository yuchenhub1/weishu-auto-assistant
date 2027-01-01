"""B03 regression. Fake Windows desktop, input, timers and frames only."""
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

import core
import test_drag_backend
import test_pacts
import test_reward
import viewport

if sys.platform == "win32":
    import winapi


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class ProtectedInput(unittest.TestCase):
    def setUp(self):
        self.d = test_drag_backend.Desktop()
        self.d.pos = (150, 180)
        self.api = winapi.WindowsBackend()
        self.enterContext(patch.object(winapi, "user32", self.d))
        self.enterContext(patch.object(winapi, "time", self.d))
        self.find = self.enterContext(patch.object(winapi, "find_window", return_value=self.d.hwnd))
        self.calls = []

    def connect(self, backend):
        self.d.origin, self.d.size = backend.layout.origin, backend.layout.size
        backend.client_origin = lambda _: self.d.origin
        backend.client_size = lambda _: self.d.size
        backend.is_foreground = lambda _: self.d.hwnd == self.find.return_value
        backend.cursor_pos = lambda: self.d.pos
        original = getattr(backend, "drag", None)

        def drag(*points, **options):
            self.calls.append((points, options))
            self.api.drag(*points, **options)
            if original:
                original(*points, **options)

        backend.drag = drag

    def at(self, delay, action):
        def trigger():
            if self.d.elapsed >= delay:
                self.d.on_sleep = None
                action()
        self.d.on_sleep = trigger

    def assert_rollback(self):
        self.assertEqual(len(self.calls), 1)
        point = self.calls[0][0][:2]
        self.assertEqual(self.d.events[-2:], [("move", point), ("up", point)])
        self.assertEqual([kind for kind, _ in self.d.events if kind in ("down", "up")],
                         ["down", "up"])

    def assert_release_only(self):
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.d.events[-1], ("up", self.d.events[-2][1]))
        self.assertNotEqual(self.d.events[-1][1], self.calls[0][0][:2])

    def test_scaled_client_snapshot_translated_to_physical_pixels(self):
        self.api.client_origin = lambda _: self.d.origin
        self.api.client_size = lambda _: self.d.size
        v = viewport.Scaled(self.api, "game", (1920, 1080))
        v.drag(-1750, 150, -1720, 300, target_window="game",
               expected_client=(*self.d.origin, 1920, 1080))
        self.assertEqual(self.d.events[-1], ("up", v.physical(-1720, 300)))

    def test_window_changes_after_capture_before_press(self):
        with self.assertRaisesRegex(RuntimeError, "识别后"):
            self.api.drag(*test_drag_backend.START, *test_drag_backend.FIRST,
                          target_window="game", expected_client=(-1810, 50, *self.d.size))
        self.assertFalse(self.d.events)

    def test_release_key_on_interruption_even_if_keyup_fails(self):
        self.d.keybd_event = Mock()
        pressed = []

        def send(n, pointer, size):
            event = pointer._obj.ki
            pressed.append((event.wVk, event.dwFlags))
            if event.dwFlags == winapi.KEYEVENTF_KEYUP:
                raise OSError("up failed")
            return 1

        self.d.SendInput = send
        self.d.on_sleep = Mock(side_effect=InterruptedError())
        with self.assertRaises(InterruptedError):
            self.api.key_tap(88)
        self.assertEqual(pressed, [(88, 0), (88, winapi.KEYEVENTF_KEYUP)])
        self.d.keybd_event.assert_called_once_with(88, 0, winapi.KEYEVENTF_KEYUP, 0)

    def test_held_sale_key_is_not_released_by_app(self):
        self.d.GetAsyncKeyState = lambda vk: 0x8000 if vk == 88 else 0
        with self.assertRaisesRegex(RuntimeError, "已被按住"):
            self.api.key_tap(88)
        self.assertFalse(self.d.events)

    def test_stop_held_blocks_late_start(self):
        case = test_drag_backend.Hotkeys()
        case.setUp()
        self.addCleanup(case.doCleanups)
        start, stop = case.monitor.set_hotkeys("F8", "F9")
        case.poll({stop.vk}, {stop.vk, start.vk}, {start.vk}, set(), {start.vk})
        self.assertEqual(case.fired, ["stop", "start"])
        case.fired.clear()
        start, stop = case.monitor.set_hotkeys("Ctrl+F8", "F9")
        case.poll({stop.vk}, {stop.vk, 0x11, start.vk}, {0x11, start.vk})
        self.assertEqual(case.fired, ["stop"])

    def test_unlabelled_hotkeys_round_trip_and_legacy_vk(self):
        for key in (0x60, 0x61, 0x69, 0x6E, 0xE2):
            self.assertEqual(winapi.parse_hotkey(winapi.hotkey_from_vk(key, set())).vk, key)
        self.assertEqual(winapi.parse_hotkey("VK_6E").vk, 0x6E)
        self.assertEqual(winapi.parse_hotkey("VK_120").vk, 120)
        for invalid in ("VK_0", "VK_255", "VK_999"):
            with self.assertRaises(ValueError):
                winapi.parse_hotkey(invalid)


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class PactDrag(unittest.TestCase):
    def setUp(self):
        self.f = ProtectedInput()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.case = test_pacts.PactScroll()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.f.connect(self.case.b)
        self.engine = core.Engine(self.case.cfg, self.case.b)
        self.engine._stop_event.wait = lambda _: self.engine._stop_event.is_set()

    def scan(self):
        return test_pacts.pacts.scan(self.engine, self.case.cfg, self.case.b.layout, {"投资人"})

    def test_scroll_and_restore_same_timing_and_guards(self):
        self.assertEqual(self.scan()["投资人"], 135)
        self.assertEqual(self.case.b.current, 0)
        self.assertGreaterEqual(len(self.f.calls), 2)
        self.assertEqual(self.f.d.elapsed, 486 * len(self.f.calls))
        for _, options in self.f.calls:
            self.assertIs(options["stop_event"], self.engine._stop_event)
            self.assertEqual(options["target_window"], self.case.cfg.target_window)

    def test_f9_during_drag_never_starts_restore(self):
        self.f.at(200, lambda: self.engine.request_stop("F9"))
        with self.assertRaises(InterruptedError):
            self.scan()
        self.f.assert_rollback()
        self.assertFalse(self.case.b.drags)

    def test_focus_loss_does_not_move_again(self):
        self.f.at(220, lambda: setattr(self.f.d, "hwnd", 123))
        with self.assertRaisesRegex(RuntimeError, "失焦"):
            self.scan()
        self.f.assert_release_only()

    def test_short_capture_does_not_trigger_drag(self):
        grab = self.case.b.grab
        self.case.b.grab = lambda rect: grab(rect)[:-1]
        with self.assertRaisesRegex(RuntimeError, "截图不完整"):
            self.scan()
        self.assertFalse(self.f.calls)


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class DragSale(unittest.TestCase):
    def setUp(self):
        self.f = ProtectedInput()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        case = test_reward.Workflow()
        case.setUp()
        self.b, self.e, self.cfg = case.b, case.engine, case.cfg
        self.cfg.reward_enabled = False
        self.cfg.coin_sell_use_drag = True
        self.e._use_equipment_coins = Mock(return_value=True)
        self.sold = False
        self.b.drag = lambda *a, **kw: setattr(self, "sold", True)
        self.f.connect(self.b)
        grab = self.b.grab
        self.crop = np.zeros((447, 1575, 3), np.uint8)

        def frame(box):
            if box[2:] == (1575, 447):
                return self.crop
            if box == self.b.layout.bounds():
                if self.sold:
                    return test_reward.scene([1, 2, 7, 8, 9])
                if self.b.clicks:
                    return np.roll(self.b.old, (-40, -205), axis=(0, 1))
            return grab(box)

        self.b.grab = frame
        original = core.BodyMatch(16, 20, 80, 240)
        self.moved = core.BodyMatch(15, 18, 797, 190, (800, 195))
        self.enterContext(patch.object(core, "find_body_match",
                                      side_effect=[original, original, self.moved]))

    def sell(self):
        return self.e._sell_new_operator(self.cfg, Mock(), use_coins=True)

    def tearDown(self):
        self.assertFalse(self.b.keys)
        self.assertEqual(len(self.b.clicks), 1)

    def test_verified_sale_runs_once(self):
        self.assertTrue(self.sell())
        self.assertTrue(self.sold)
        self.assertEqual(self.f.d.elapsed, 630)
        self.assertEqual(len(self.f.calls), 1)
        points, options = self.f.calls[0]
        self.assertEqual(points[:2], (970, 714))
        self.assertIs(options["stop_event"], self.e._stop_event)
        self.assertEqual(options["target_window"], self.cfg.target_window)

    def test_absolute_detection_still_uses_window_relative_drop_zone(self):
        self.cfg.relative_to_window = self.e.config.relative_to_window = False
        self.assertTrue(self.sell())
        self.assertEqual(self.f.calls[0][0][2:], (1793, 943))

    def test_f9_before_press(self):
        self.f.at(20, lambda: self.e.request_stop("F9"))
        self.assertFalse(self.sell())
        self.assertFalse(self.sold)
        self.assertEqual([kind for kind, _ in self.f.d.events], ["set", "move"])

    def test_f9_during_final_hover(self):
        self.f.at(560, lambda: self.e.request_stop("F9"))
        self.assertFalse(self.sell())
        self.assertFalse(self.sold)
        self.f.assert_rollback()

    def test_resize_while_dragging(self):
        self.f.at(280, lambda: setattr(self.f.d, "size", (1600, 900)))
        with self.assertRaisesRegex(RuntimeError, "尺寸变化"):
            self.sell()
        self.f.assert_release_only()
        self.assertFalse(self.sold)

    def test_focus_loss_during_final_hover(self):
        self.f.at(560, lambda: setattr(self.f.d, "hwnd", 123))
        with self.assertRaisesRegex(RuntimeError, "失焦"):
            self.sell()
        self.f.assert_release_only()
        self.assertFalse(self.sold)

    def test_move_after_selection_before_drag(self):
        self.e._log = lambda text: (setattr(self.f.d, "origin", (50, 40))
                                    if "拖到出售区" in text else None)
        with self.assertRaisesRegex(RuntimeError, "窗口位置"):
            self.sell()
        self.assertFalse(self.f.calls)

    def test_manual_move_while_holding_aborts_without_selling(self):
        self.cfg.coin_drag_hold_ms = 5000
        self.f.at(145, lambda: setattr(self.f.d, "pos", (0, 0)))
        with self.assertRaisesRegex(RuntimeError, "鼠标偏离"):
            self.sell()
        self.assertLessEqual(self.f.d.elapsed, 160)
        self.f.assert_rollback()
        self.assertFalse(self.sold)

    def test_unexpected_exception_and_up_failure(self):
        self.f.d.fail = "up"
        self.f.at(265, Mock(side_effect=RuntimeError("unexpected")))
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.sell()
        self.f.assert_rollback()
        self.f.d.mouse_event.assert_called_once_with(winapi.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        self.assertFalse(self.sold)

    def test_invalid_centre_not_dragged(self):
        self.moved.center = (-1, 155)
        with self.assertRaisesRegex(RuntimeError, "取景范围"):
            self.sell()
        self.assertFalse(self.f.calls)

    def test_clipped_body_capture_never_dragged(self):
        self.crop = self.crop[:, :-1]
        with self.assertRaisesRegex(RuntimeError, "截图不完整"):
            self.sell()
        self.assertFalse(self.f.calls)
