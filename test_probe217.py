"""Simulated equipment checks. No desktop capture, mouse or keyboard input."""
import unittest
from unittest.mock import patch

import coin_feedback
import test_catalog


class Probe217(unittest.TestCase):
    def setUp(self):
        case = test_catalog.CatalogTest()
        case.setUp()
        self.b = case.b
        self.stop = case.e._stop_event
        self.probe = case.probe()
        self.grab = self.b.grab

    def elapsed(self):
        return sum(call.args[0] for call in self.stop.wait.call_args_list)

    def test_fast_confirm_uses_two_panel_and_two_shop_frames(self):
        states = []

        def capture(box):
            states.append(self.b.state)
            return self.grab(box)

        self.b.grab = capture
        with patch.object(coin_feedback, '_score', wraps=coin_feedback._score) as score:
            self.assertIsNotNone(self.probe.test(1))
        self.assertEqual(states, ['normal', 'panel', 'panel', 'normal', 'normal'])
        self.assertEqual(score.call_count, 2 * len(states))
        self.assertLessEqual(self.elapsed(), .20)
        self.assertEqual(len(self.b.clicks), 2)
        self.assertFalse(self.b.moves)

    def test_late_panel_after_blank_frames_is_not_missed(self):
        def delayed(box):
            if self.b.state == 'panel' and self.elapsed() < .50:
                return self.b.normal
            return self.grab(box)

        self.b.grab = delayed
        self.assertIsNotNone(self.probe.test(1))
        self.assertEqual(len(self.b.clicks), 2)

    def test_one_positive_frame_never_confirms(self):
        def late(box):
            if self.b.state == 'panel' and self.elapsed() < .56:
                return self.b.normal
            return self.grab(box)

        self.b.grab = late
        with self.assertRaisesRegex(RuntimeError, '未同时确认'):
            self.probe.test(1)
        self.assertEqual(self.b.state, 'normal')
        self.assertFalse(self.b.moves)

    def test_red_drag_target_vetoes_button_and_name(self):
        self.b.panel[800:, 1700:] = self.b.dragging[800:, 1700:]
        self.assertEqual(coin_feedback.interaction(self.b.panel), (True, False, True))
        with self.assertRaisesRegex(RuntimeError, '拖动界面'):
            self.probe.test(1)
        self.assertEqual(len(self.b.clicks), 1)

    def test_destroy_without_name_blocks_return_to_shop(self):
        self.b.normal[400:600, 800:1100] = self.b.panel[400:600, 800:1100]
        with self.assertRaisesRegex(RuntimeError, '回到原商店'):
            self.probe.ready()
        self.assertFalse(self.b.clicks)

    def test_missing_template_is_not_an_empty_shop(self):
        with patch.object(coin_feedback, '_score', side_effect=OSError('missing')):
            with self.assertRaisesRegex(RuntimeError, '无法识别'):
                self.probe.test(1)
        self.assertFalse(self.b.clicks)

    def test_truncated_capture_blocks_first_click(self):
        self.b.grab = lambda box: self.grab(box)[:-1]
        with self.assertRaisesRegex(RuntimeError, '截图不完整'):
            self.probe.test(1)
        self.assertFalse(self.b.clicks)

    def test_focus_loss_at_capture_stops_before_first_wait(self):
        def lose_focus(box):
            self.b.active = False
            return self.grab(box)

        self.b.grab = lose_focus
        with self.assertRaisesRegex(RuntimeError, '失焦'):
            self.probe.ready()
        self.stop.wait.assert_not_called()
        self.assertFalse(self.b.clicks)

    def test_stop_while_reading_panel_prevents_exit_click(self):
        def stop_on_panel(box):
            if self.b.state == 'panel':
                self.stop.set()
            return self.grab(box)

        self.b.grab = stop_on_panel
        with self.assertRaises(InterruptedError):
            self.probe.test(1)
        self.assertEqual(len(self.b.clicks), 1)
        self.assertFalse(self.b.moves)
