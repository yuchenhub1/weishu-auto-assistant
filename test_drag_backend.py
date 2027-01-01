"""Offline Win32 input sequencing. The clock, handles, cursor and events are fake."""
import sys
import threading
import unittest
from unittest.mock import Mock, patch

if sys.platform == "win32":
    import winapi


START = (-670, 570)
FIRST = (-1250, 740)
FINAL = (-1300, 815)
COIN = dict(hold_ms=85, steps=8, step_ms=15, settle_ms=40, release_hold_ms=75,
            fast_adjust=True)


class Desktop:
    """One client on a second display to the left of the primary monitor."""
    hwnd = 0xA0
    origin = (-1820, 50)
    size = (1600, 900)
    pos = (0, 0)
    left = False
    elapsed = 0.0
    fail = None
    on_sleep = None

    def __init__(self):
        self.events = []
        self.mouse_event = Mock()

    def sleep(self, seconds):
        self.elapsed += seconds * 1000
        if self.on_sleep:
            self.on_sleep()

    def perf_counter_ns(self):
        return round(self.elapsed * 1_000_000)

    def GetForegroundWindow(self):
        return self.hwnd

    def IsIconic(self, hwnd):
        return False

    def GetClientRect(self, hwnd, ptr):
        ptr._obj.right, ptr._obj.bottom = self.size
        return True

    def ClientToScreen(self, hwnd, ptr):
        ptr._obj.x, ptr._obj.y = self.origin
        return True

    def GetAsyncKeyState(self, vk):
        return 0x8000 if self.left else 0

    def SetCursorPos(self, x, y):
        self.pos = (x, y)
        self.events.append(("set", self.pos))
        return True

    def GetCursorPos(self, ptr):
        ptr._obj.x, ptr._obj.y = self.pos
        return True

    def GetSystemMetrics(self, index):
        return {76: -1920, 77: 0, 78: 3840, 79: 1080}[index]

    def SendInput(self, count, ptr, size):
        event = ptr._obj.mi
        if event.dwFlags & winapi.MOUSEEVENTF_MOVE:
            self.pos = (round(event.dx * 3839 / 65535) - 1920,
                        round(event.dy * 1079 / 65535))
            kind = "move"
        else:
            kind = "down" if event.dwFlags == winapi.MOUSEEVENTF_LEFTDOWN else "up"
        self.events.append((kind, self.pos))
        return int(kind != self.fail)


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class DragBackend(unittest.TestCase):
    def setUp(self):
        self.d = Desktop()
        self.stop = threading.Event()
        self.api = winapi.WindowsBackend()
        for p in (patch.object(winapi, "user32", self.d), patch.object(winapi, "time", self.d),
                  patch.object(winapi, "find_window", return_value=self.d.hwnd)):
            p.start()
            self.addCleanup(p.stop)

    def coin(self, adjust=lambda: FINAL, **options):
        self.api.drag(*START, *FIRST, adjust_target=adjust, stop_event=self.stop,
                      target_window="game", **{**COIN, **options})

    def test_adjust_after_initial_moves_then_short_correction(self):
        def adjust():
            self.assertEqual(self.d.pos, FIRST)
            self.assertEqual(self.d.elapsed, 245)
            return FINAL
        self.coin(adjust)
        self.assertEqual(self.d.events[:3], [("set", START), ("move", START), ("down", START)])
        self.assertEqual(self.d.events[-2:], [("move", FINAL), ("up", FINAL)])
        self.assertEqual(len(self.d.events), 3 + 8 + 4 + 1)
        self.assertEqual(self.d.elapsed, 380)

    def test_no_second_move_when_target_unchanged(self):
        self.coin(lambda: FIRST)
        self.assertEqual(self.d.elapsed, 320)
        self.assertEqual(self.d.events[-1], ("up", FIRST))

    def test_custom_short_path_and_hold_respected(self):
        self.coin(steps=2, hold_ms=130, step_ms=22)
        self.assertEqual(self.d.elapsed, 40 + 130 + 4 * 22 + 75)

    def test_sale_and_pact_unadjusted_timing(self):
        self.api.drag(*START, *FIRST)
        self.assertEqual(self.d.elapsed, 630)
        self.d.elapsed = 0
        self.api.drag(*START, *FIRST, hold_ms=90, steps=14, step_ms=14,
                      settle_ms=65, release_hold_ms=70)
        self.assertEqual(self.d.elapsed, 486)

    def test_original_coin_duration_without_opt_in(self):
        self.api.drag(*START, *FIRST, adjust_target=lambda: FINAL)
        self.assertEqual(self.d.elapsed, 870)
        self.d.elapsed = 0
        self.api.drag(*START, *FIRST, adjust_target=lambda: FIRST)
        self.assertEqual(self.d.elapsed, 630)

    def test_stop_before_any_input(self):
        self.stop.set()
        with self.assertRaises(InterruptedError):
            self.coin()
        self.assertFalse(self.d.events)

    def test_only_overshoot_within_the_current_wait_is_absorbed(self):
        # Two extra milliseconds per sleep. Keep every movement interval,
        # including the first one after the adjustment callback.
        self.d.on_sleep = lambda: setattr(self.d, "elapsed", self.d.elapsed+2)
        self.coin()
        self.assertEqual(self.d.elapsed,408)
        self.d.elapsed = 0
        self.api.drag(*START,*FIRST,adjust_target=lambda: FINAL,
                      target_window="game",stop_event=self.stop)
        self.assertEqual(self.d.elapsed,926)

    def test_cancel_between_cursor_position_and_first_move(self):
        for name in ("GetAsyncKeyState", "SetCursorPos", "GetSystemMetrics"):
            for stop in (True, False):
                self.stop.clear()
                self.d.hwnd = 0xA0
                self.d.events.clear()
                original = getattr(self.d, name)
                def interrupt(*args):
                    value = original(*args)
                    if stop:
                        self.stop.set()
                    else:
                        self.d.hwnd = 33
                    return value
                with self.subTest(api=name, stop=stop), patch.object(self.d, name, interrupt):
                    with self.assertRaises(InterruptedError if stop else RuntimeError):
                        self.coin()
                    self.assertEqual(self.d.events, [] if name=="GetAsyncKeyState" else [("set",START)])

    def test_rejected_move_or_press_cannot_resume_in_another_window(self):
        for down in (False,True):
            for stop in (True,False):
                self.d.hwnd = 0xA0
                self.stop.clear()
                self.d.events.clear()
                send = self.d.SendInput
                def refuse(n,ptr,size):
                    if down == (ptr._obj.mi.dwFlags==winapi.MOUSEEVENTF_LEFTDOWN):
                        if stop:
                            self.stop.set()
                        else:
                            self.d.hwnd=33
                        return 0
                    return send(n,ptr,size)
                with self.subTest(down=down,stop=stop), patch.object(self.d,"SendInput",refuse):
                    with self.assertRaises(InterruptedError if stop else RuntimeError):
                        self.coin()
                    self.d.mouse_event.assert_not_called()
                    self.assertEqual(self.d.events,[("set",START)]+[("move",START)]*int(down))

    def test_rejected_press_rechecks_physical_mouse_before_fallback(self):
        send = self.d.SendInput
        def refuse(n,ptr,size):
            if ptr._obj.mi.dwFlags==winapi.MOUSEEVENTF_LEFTDOWN:
                self.d.left = True
                return 0
            return send(n,ptr,size)
        self.d.SendInput = refuse
        with self.assertRaisesRegex(RuntimeError,"已被按住"):
            self.coin()
        self.d.mouse_event.assert_not_called()
        self.assertEqual(self.d.events,[("set",START),("move",START)])

    def test_uncertain_press_exception_still_releases(self):
        send = self.d.SendInput
        def interrupt(n,ptr,size):
            result = send(n,ptr,size)
            if ptr._obj.mi.dwFlags==winapi.MOUSEEVENTF_LEFTDOWN:
                raise KeyboardInterrupt
            return result
        self.d.SendInput = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.coin()
        self.assertEqual(self.d.events[-3:], [("down",START),("move",START),("up",START)])

    def test_stop_during_hold_returns_to_source_and_releases(self):
        def stop():
            if self.d.elapsed >= 50:
                self.stop.set()
        self.d.on_sleep = stop
        with self.assertRaises(InterruptedError):
            self.coin(hold_ms=5000)
        self.assertLessEqual(self.d.elapsed, 65)
        self.assertEqual(self.d.events[-1], ("up", START))

    def test_stop_before_release(self):
        self.d.on_sleep = lambda: self.d.elapsed >= 345 and self.stop.set()
        with self.assertRaises(InterruptedError):
            self.coin()
        self.assertEqual(self.d.events[-3:], [("move", FINAL), ("move", START), ("up", START)])

    def test_focus_loss_before_press(self):
        self.d.on_sleep = lambda: setattr(self.d, "hwnd", 0xBB)
        with self.assertRaisesRegex(RuntimeError, "失焦"):
            self.coin()
        self.assertEqual(self.d.events, [("set", START), ("move", START)])

    def test_focus_loss_during_recognition_only_releases(self):
        def switch():
            self.d.hwnd = 0xBB
            return FINAL
        with self.assertRaisesRegex(RuntimeError, "失焦"):
            self.coin(switch)
        self.assertEqual(self.d.events[-2:], [("move", FIRST), ("up", FIRST)])

    def test_move_or_resize_during_drag(self):
        for attr, value in (("origin", (-1800, 80)), ("size", (1500, 850))):
            with self.subTest(attr=attr), patch.object(self.d, attr, getattr(self.d, attr)):
                self.d.elapsed = 0
                self.d.on_sleep = lambda: self.d.elapsed >= 135 and setattr(self.d, attr, value)
                with self.assertRaisesRegex(RuntimeError, "尺寸变化"):
                    self.coin()
                self.assertEqual(self.d.elapsed, 140)
                self.assertEqual(self.d.events[-1], ("up", self.d.events[-2][1]))

    def test_bad_correction_or_failed_recognition_rolls_back(self):
        for adjust in (lambda: (50, 20), Mock(side_effect=RuntimeError("没有确认金币"))):
            with self.assertRaises(RuntimeError):
                self.coin(adjust)
            self.assertEqual(self.d.events[-2:], [("move", START), ("up", START)])

    def test_held_button_and_failed_cursor_move_block_press(self):
        self.d.left = True
        with self.assertRaisesRegex(RuntimeError, "按住"):
            self.coin()
        self.d.left = False
        self.d.SetCursorPos = Mock(return_value=False)
        with self.assertRaisesRegex(RuntimeError, "移动鼠标"):
            self.coin()
        self.assertFalse(self.d.events)

    def test_cursor_displaced_during_hover_prevents_press(self):
        self.d.on_sleep = lambda: setattr(self.d, "pos", (-500, 600))
        with self.assertRaisesRegex(RuntimeError, "偏离"):
            self.coin()
        self.assertEqual(self.d.events, [("set", START), ("move", START)])

    def test_cursor_displaced_during_confirmation_cancels_drop(self):
        def adjust():
            self.d.pos = (0, 0)
            return FINAL
        with self.assertRaisesRegex(RuntimeError, "偏离"):
            self.coin(adjust)
        self.assertEqual(self.d.events[-2:], [("move", START), ("up", START)])

    def test_release_failure_independent_of_press_result(self):
        for action in (self.coin, lambda: self.api.click(*START)):
            for failed, flag in (("down", winapi.MOUSEEVENTF_LEFTDOWN),
                                 ("up", winapi.MOUSEEVENTF_LEFTUP)):
                self.d.mouse_event.reset_mock()
                self.d.fail = failed
                action()
                self.d.mouse_event.assert_called_once_with(flag, 0, 0, 0, 0)

    def test_click_interrupted_during_hold_also_releases(self):
        self.d.on_sleep = Mock(side_effect=[None, KeyboardInterrupt])
        with self.assertRaises(KeyboardInterrupt):
            self.api.click(*START)
        self.assertEqual(self.d.events[-2:], [("down", START), ("up", START)])


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class Hotkeys(unittest.TestCase):
    def setUp(self):
        self.fired = []
        self.monitor = winapi.HotkeyMonitor(self.fired.append)
        self.down = set()
        for p in (patch.object(winapi, "user32", object()),
                  patch.object(winapi, "is_key_down", side_effect=lambda vk: vk in self.down),
                  patch.object(winapi, "foreground_pid", return_value=0)):
            p.start()
            self.addCleanup(p.stop)

    def poll(self, *frames):
        sequence = iter(frames)

        def advance(_):
            self.down = next(sequence, None)
            return self.down is None

        with patch.object(self.monitor._stop_event, "wait", side_effect=advance):
            self.monitor.run()

    def test_stop_and_join(self):
        # Pre-stopped thread exercises Thread._stop() during join without polling.
        self.monitor.stop()
        self.monitor.start()
        self.monitor.join(1)
        self.assertFalse(self.monitor.is_alive())

    def test_plain_key_not_fired_on_modifier_release(self):
        start, stop = self.monitor.set_hotkeys("F8", "Ctrl+F8")
        ctrl = {0xA3, stop.vk}
        self.poll(ctrl, ctrl, {start.vk}, set(), {start.vk})
        self.assertEqual(self.fired, ["stop", "start"])

    def test_nested_shortcuts_and_extra_modifiers(self):
        start, stop = self.monitor.set_hotkeys("Shift+Ctrl+K", "Ctrl+K")
        self.poll({0x11, 0x10, start.vk}, {0x11, stop.vk}, set(),
                  {0x11, 0x12, stop.vk}, set(), {0x11, stop.vk})
        self.assertEqual(self.fired, ["start", "stop"])

    def test_duplicate_rejected_and_simultaneous_stop_wins(self):
        start, stop = self.monitor.set_hotkeys("F8", "F9")
        with self.assertRaisesRegex(ValueError, "相同"):
            self.monitor.set_hotkeys("Ctrl+K", "Control+k")
        self.poll({start.vk, stop.vk}, {start.vk})
        self.assertEqual(self.fired, ["stop"])

    def test_recorded_key_is_ignored_until_released(self):
        with patch.object(self.monitor, "is_alive", return_value=True):
            start, _ = self.monitor.set_hotkeys("F7", "F9")
        self.poll({start.vk}, {start.vk}, set(), {start.vk})
        self.assertEqual(self.fired, ["start"])


if __name__ == "__main__":
    unittest.main()
