"""领奖环节的中止与误售保护测试。全部输入都由离线假后端记录。"""
import unittest
from unittest.mock import patch

import core
import test_reward


class RewardGuards(unittest.TestCase):
    def setUp(self):
        case = test_reward.Workflow()
        case.setUp()
        self.backend = case.b
        self.cfg = case.cfg
        self.engine = case.engine
        self.handle = case.handle

    def tearDown(self):
        self.assertEqual(self.backend.keys, [], "中止或识别不可靠时不应按出售键")

    def test_excluded_all(self):
        hits = [core.MatchResult(score=1.0, template_index=i) for i in range(3)]
        templates = [core.TemplateImage(f"{i}.png", self.backend.shop) for i in range(3)]
        with patch.object(core, "match_reward_options", return_value=hits):
            with self.assertRaises(core.RewardOptionsExcluded):
                self.engine._handle_reward_screen(
                    self.cfg, self.backend.reward, self.engine.screen_geometry()[0],
                    [], excluded_templates=templates)
        self.assertEqual(self.backend.clicks, [])

    def test_obscured_before(self):
        self.backend.old.fill(0)
        self.assertTrue(self.handle())
        self.assertEqual(len(self.backend.clicks), 2)

    def test_obscured_after(self):
        self.backend.new.fill(0)
        self.assertTrue(self.handle())
        self.assertEqual(len(self.backend.clicks), 2)

    def test_partial_bench(self):
        self.cfg.bench_region_width = 400
        self.assertTrue(self.handle())
        self.assertEqual(len(self.backend.clicks), 2)

    def test_window_moves_after_claim(self):
        def move(_):
            if len(self.backend.clicks) == 2:
                self.backend.origin = (210, 35)
            return False

        self.engine._stop_event.wait.side_effect = move
        with self.assertRaises(core.RewardSaleInterrupted):
            self.handle()
        self.assertEqual(len(self.backend.clicks), 2)

    def test_stop_during_confirmation(self):
        def stop(_):
            self.engine.request_stop("F9")
            return self.engine._stop_event.is_set()

        self.cfg.reward_confirm_delay_ms = 800
        self.engine._stop_event.wait.side_effect = stop
        self.assertTrue(self.handle())
        self.assertTrue(self.engine._stop_event.is_set())
        self.assertEqual(self.backend.clicks, [])

    def test_corner_stop_after_selection(self):
        self.cfg.corner_stop = True
        self.backend.cursor_pos = lambda: ((0, 0) if len(self.backend.clicks) == 3
                                           else (100, 100))
        self.assertTrue(self.handle())
        self.assertTrue(self.engine._stop_event.is_set())
        self.assertEqual(len(self.backend.clicks), 3)


if __name__ == "__main__":
    unittest.main()
