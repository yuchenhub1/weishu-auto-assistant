"""Fast sequential coin drags. Only fake desktop and in-memory game frames."""
import sys
import threading
import unittest
from unittest.mock import patch

import test_drag_backend as sim
import test_last_coin

if sys.platform == "win32":
    import winapi


class BatchApproach(unittest.TestCase):
    def setUp(self):
        self.case = f = test_last_coin.LastCoin()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.cfg, self.b = f.cfg, f.b
        self.cfg.coin_fast_drag = True
        self.b.grab_shop = f.visible
        self.b.coins = {0, 1}
        self.base = self.b.drag
        self.calls = []
        self.b.drag = self.record
        self.match = f.e._adjust_coin_target_after_zoom
        self.match.return_value = (649, 815)

    def record(self, x, y, tx, ty, **options):
        self.calls.append((tx, ty, options))
        self.base(x, y, tx, ty, **options)

    def test_five_new_verifications_and_exact_landings(self):
        self.b.coins = set(range(5))
        points = [(649, 815), (650, 816), (648, 818), (647, 811), (655, 824)]
        self.match.side_effect = points
        self.assertTrue(self.case.run_drag())
        self.assertEqual(self.calls[0][:2], (700, 775))
        self.assertFalse(self.calls[0][2].get("guided_adjust"))
        self.assertEqual(self.match.call_count, 5)
        self.assertEqual([p for _, p in self.b.moves], [(x, y + 90) for x, y in points])
        for (ax, ay, options), (x, y) in zip(self.calls[1:], points):
            self.assertTrue(options["guided_adjust"])
            self.assertEqual(ax, x)
            self.assertEqual(ay, y + 90 + 54)
            self.assertEqual((options["steps"], options["step_ms"], options["release_hold_ms"]),
                             (8, 15, 75))
        self.assertEqual(self.case.e._fund_guard.coin.call_count, 5)

    def test_fresh_match_required_even_when_target_was_stationary(self):
        self.match.side_effect = [(649, 815), RuntimeError("找不到本体")]
        with self.assertRaisesRegex(RuntimeError, "本体"):
            self.case.run_drag()
        self.assertTrue(self.calls[-1][2]["guided_adjust"])
        self.assertEqual(self.case.e._fund_guard.coin.call_count, 1)
        self.assertEqual(len(self.b.moves), 1)

    def test_no_borrowing_between_batches(self):
        self.b.coins = {0}
        self.assertTrue(self.case.run_drag())
        self.b.coins = {4}
        self.assertTrue(self.case.run_drag())
        self.assertEqual([a[:2] for a in self.calls], [(700, 775)] * 2)

    def test_custom_offset_keeps_original_approach(self):
        self.cfg.coin_drop_offset_y = 60
        self.assertTrue(self.case.run_drag())
        self.assertEqual([a[:2] for a in self.calls], [(700, 745)] * 2)
        self.assertFalse(any(o.get("guided_adjust") for _, _, o in self.calls))

    def test_ordinary_path_keeps_configured_motion(self):
        self.cfg.coin_fast_drag = False
        self.cfg.coin_drag_steps = 15
        self.assertTrue(self.case.run_drag())
        self.assertEqual([a[:2] for a in self.calls], [(700, 775)] * 2)
        self.assertTrue(all(o["steps"] == 15 and not o.get("guided_adjust")
                            for _, _, o in self.calls))

    def test_bottom_edge_falls_back_to_regular_path(self):
        self.match.return_value = (649, 988)
        self.assertTrue(self.case.run_drag())
        self.assertEqual([a[:2] for a in self.calls], [(700, 775)] * 2)

    def test_discard_side_falls_back_to_regular_path(self):
        self.match.return_value = (1640, 815)
        self.assertTrue(self.case.run_drag())
        self.assertEqual([a[:2] for a in self.calls], [(700, 775)] * 2)

    def test_transport_without_callback_never_uses_previous_target(self):
        def missing_adjust(*args, **kwargs):
            if not self.calls:
                self.record(*args, **kwargs)
        self.b.drag = missing_adjust
        with self.assertRaisesRegex(RuntimeError, "未确认"):
            self.case.run_drag()
        self.assertEqual(self.case.e._fund_guard.coin.call_count, 1)

    def test_shift_to_protected_neighbor_cancels_second_drop(self):
        import reward_bench
        layout = reward_bench.Layout((0, 0), (1920, 1080))
        self.cfg.strategy = {"protected_slots": [6]}
        self.case.e._reward_layout = lambda cfg: layout
        x, y = layout.target(4)
        def projected(slot):
            px, py = layout.target(slot)
            return round(960 + (px - 960) * 1.195), round(py * 1.195)
        self.match.side_effect = [projected(4), projected(5)]
        with self.assertRaisesRegex(RuntimeError, "保护|偏离"):
            self.case.e._use_equipment_coins(self.cfg, self.case.refs, x, y, self.match, economy=True)
        self.assertTrue(self.calls[-1][2]["guided_adjust"])
        self.assertEqual(self.case.e._fund_guard.coin.call_count, 1)
        self.assertEqual(len(self.b.moves), 1)

    def test_retry_on_same_coin_reverts_to_regular_path(self):
        def miss_second(*args, **kwargs):
            self.record(*args, **kwargs)
            if len(self.calls) == 2:
                self.b.coins = {self.b.moves[-1][0]}
        self.b.drag = miss_second
        self.assertTrue(self.case.run_drag())
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(self.calls[1][2]["guided_adjust"])
        self.assertFalse(self.calls[-1][2].get("fast_adjust"))
        self.assertEqual(self.calls[-1][:2], (700, 735))
        self.assertEqual(self.case.e._fund_guard.coin.call_count, 2)


@unittest.skipUnless(sys.platform == "win32", "Windows backend")
class GuidedDesktop(unittest.TestCase):
    def setUp(self):
        self.d = sim.Desktop()
        self.stop = threading.Event()
        for key, value in (("user32", self.d), ("time", self.d),
                           ("find_window", lambda _: self.d.hwnd)):
            self.enterContext(patch.object(winapi, key, value))

    def run_coin(self, adjusted):
        winapi.send_left_drag(*sim.START, *sim.FIRST, **sim.COIN, target_window="game",
                              stop_event=self.stop, expected_client=(*self.d.origin, *self.d.size),
                              adjust_target=adjusted, guided_adjust=True)

    def test_short_correction_preserves_release_hold_and_last_move(self):
        for dx in (0, 1, 8):
            with self.subTest(dx=dx):
                self.d.events.clear()
                self.d.elapsed = 0
                point = sim.FIRST[0] + dx, sim.FIRST[1]
                self.run_coin(lambda: point)
                self.assertEqual(self.d.events[-2:], [("move", point), ("up", point)])
                self.assertEqual(self.d.elapsed, 40 + 85 + 9 * 15 + 75)

    def test_large_shift_keeps_full_correction(self):
        point = (sim.FIRST[0] + 170, sim.FIRST[1] - 120)
        self.run_coin(lambda: point)
        self.assertEqual(self.d.elapsed, 380)
        self.assertEqual(self.d.events[-1], ("up", point))

    def test_two_steps_from_staged_point_on_scaled_client(self):
        # 900 px high client, 54/1080 of client height = 45 px.
        point = sim.FIRST[0] + 1, sim.FIRST[1] - 45
        self.run_coin(lambda: point)
        self.assertEqual(self.d.elapsed, 40 + 85 + 10 * 15 + 75)
        self.assertEqual(self.d.events[-1], ("up", point))

    def test_stop_during_short_correction_rolls_back(self):
        self.d.on_sleep = lambda: self.d.elapsed >= 250 and self.stop.set()
        with self.assertRaises(InterruptedError):
            self.run_coin(lambda: (sim.FIRST[0] + 1, sim.FIRST[1]))
        self.assertEqual(self.d.events[-2:], [("move", sim.START), ("up", sim.START)])

    def test_focus_loss_during_verification_only_releases(self):
        def adjust():
            self.d.hwnd = 0xBB
            return sim.FIRST[0] + 1, sim.FIRST[1]
        with self.assertRaisesRegex(RuntimeError, "失焦"):
            self.run_coin(adjust)
        self.assertEqual(self.d.events[-2:], [("move", sim.FIRST), ("up", sim.FIRST)])
