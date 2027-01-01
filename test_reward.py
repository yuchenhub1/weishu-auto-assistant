"""离线验证。所有鼠标、键盘和截屏均由假后端接管，不连接游戏。"""
import unittest
from unittest.mock import patch, Mock
import cv2
import numpy as np

import core
import reward_bench as rb


def scene(slots, size=(1920, 1080)):
    frame = np.full((rb.HEIGHT, rb.WIDTH, 3), (213, 163, 98), np.uint8)
    for i in slots:
        x = rb.BADGES[i] - rb.LEFT
        cv2.rectangle(frame, (x-17, 12), (x+17, 46), (25, 25, 25), -1)
        cv2.putText(frame, "IV", (x-11, 39), cv2.FONT_HERSHEY_SIMPLEX, .8, (240, 240, 240), 3)
        rng = np.random.default_rng(12)  # 故意使用相同本体，防止按名字误卖
        frame[54:164, x+5:x+72] = rng.integers(0, 255, (110, 67, 3), dtype=np.uint8)
    return cv2.resize(frame, rb.Layout((0, 0), size).bounds()[2:])


class Recognition(unittest.TestCase):
    def test_all_slots(self):
        for size in [(1920, 1080), (2560, 1440)]:
            for i in range(10):
                slots = set(range(10)) - {i}
                a = rb.inspect(scene(slots, size))
                b = rb.inspect(scene(range(10), size))
                self.assertEqual(rb.added(a, b), i)
                self.assertTrue(rb.restored(a, a, i))

    def test_no_change_removal_rearrangement_multiple(self):
        a = rb.inspect(scene([1, 4]))
        for indices in ([1,4], [1], [0,1,3], [1,3,4,8]):
            self.assertIsNone(rb.added(a, rb.inspect(scene(indices))))

    def test_badge_or_body_alone(self):
        a = scene([1])
        b = scene([1, 3])
        for cut in (slice(0, 54), slice(54, None)):
            c = a.copy()
            c[cut] = b[cut]
            self.assertIsNone(rb.added(rb.inspect(a), rb.inspect(c)))

    def test_hidden_bench(self):
        a = rb.inspect(np.zeros_like(scene([])))
        self.assertFalse(a.empty)

    def test_layout(self):
        b = rb.Layout((16,31), (2560,1440))
        self.assertTrue(b.fits((438,822,1578,226)))
        self.assertFalse(b.fits((438,822,578,226)))
        self.assertFalse(rb.Layout((0,0), (1600,1200)).fits((0,0,1600,1200)))


class Backend:
    def __init__(self):
        self.origin = (15, 21)
        self.size = (1920,1080)
        self.layout = rb.Layout(self.origin, self.size)
        self.clicks, self.keys = [], []
        self.active, self.sold, self.panel = True, True, True
        self.old = scene([0,1,2,7,8,9])
        self.new = scene([0,1,2,3,7,8,9])
        self.shop = np.zeros((340,1600,3), np.uint8)
        self.reward = self.shop.copy()
        for x in (950, 1210, 1470):
            cv2.circle(self.reward, (x, 42), 12, (0, 240, 100), 4)

    def grab(self, box):
        if box == self.layout.bounds():
            if len(self.clicks)==4 and self.panel:
                if len(self.keys)==2:
                    return scene([1,2,7,8,9])
                return np.roll(self.old,(-40,-205),axis=(0,1))
            if self.keys:
                return self.old if self.sold else self.new
            if len(self.clicks) == 3 and self.panel:
                return np.roll(self.new, (-40, -205), axis=(0, 1))
            return self.old if len(self.clicks) < 2 else self.new
        if box[2:] == self.size:
            return np.zeros((1080,1920,3), np.uint8)
        return self.reward if len(self.clicks) < 2 else self.shop

    def is_foreground(self, title): return self.active
    def client_size(self, title): return self.size
    def client_origin(self, title): return self.origin
    def cursor_pos(self): return (100, 100)
    def click(self, x, y): self.clicks.append((x,y))
    def key_tap(self, vk): self.keys.append(vk)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.cfg = core.ClickerConfig(
            target_window="game", relative_to_window=True, click_x=1750, click_y=700,
            region_left=250, region_top=740, region_width=1600, region_height=340,
            bench_region_left=310, bench_region_top=590, bench_region_width=1200,
            bench_region_height=180, reward_auto_sell=True, reward_confirm_delay_ms=0)
        self.b = Backend()
        self.logs = []
        self.engine = core.Engine(self.cfg, self.b, log_callback=self.logs.append)
        self.engine._stop_event.wait = Mock(side_effect=lambda _: self.engine._stop_event.is_set())

    def handle(self):
        return self.engine._handle_reward_screen(self.cfg, self.b.reward,
                                                 self.engine.screen_geometry()[0], [])

    def test_sell_once(self):
        self.assertTrue(self.handle())
        self.assertEqual(self.b.clicks[2:], [self.b.layout.target(3)])
        self.assertEqual(self.b.keys, [ord('X')])
        self.assertIn('确认奖励已卖出', self.logs[-1])

    def test_legacy_config(self):
        self.assertFalse(core.ClickerConfig.from_dict({}).reward_auto_sell)
        self.cfg.reward_auto_sell = False
        self.assertTrue(self.handle())
        self.assertEqual(len(self.b.clicks), 2)
        self.assertFalse(self.b.keys)

    def test_not_reward(self):
        self.assertFalse(self.engine._handle_reward_screen(self.cfg, self.b.shop,
                                                           self.engine.screen_geometry()[0], []))
        self.assertFalse(self.b.clicks)

    def test_no_unique_operator(self):
        self.b.new = scene([0,1,2,4,5,7,8,9])
        self.handle()
        self.assertEqual(len(self.b.clicks), 2)
        self.assertFalse(self.b.keys)

    def test_no_selection_feedback(self):
        self.b.panel = False
        with self.assertRaises(core.RewardSaleInterrupted):
            self.handle()
        self.assertFalse(self.b.keys)

    def test_sale_unconfirmed(self):
        self.b.sold = False
        with self.assertRaises(core.RewardSaleInterrupted):
            self.handle()
        self.assertEqual(self.b.keys, [ord('X')])

    def test_dark_or_unresponsive_selection(self):
        a = rb.inspect(self.b.new)
        self.assertFalse(rb.selection_changed(a, rb.inspect(np.zeros_like(self.b.new))))
        self.assertFalse(rb.selection_changed(a, rb.inspect((self.b.new * .7).astype(np.uint8))))

    def test_stop_after_selection(self):
        def wait(_):
            if len(self.b.clicks) == 3:
                self.engine.request_stop()
            return self.engine._stop_event.is_set()
        self.engine._stop_event.wait = wait
        self.handle()
        self.assertEqual(len(self.b.clicks), 3)
        self.assertFalse(self.b.keys)

    def test_focus_lost(self):
        def wait(_):
            if len(self.b.clicks) == 3:
                self.b.active = False
            return False
        self.engine._stop_event.wait = wait
        with self.assertRaises(core.RewardSaleInterrupted):
            self.handle()
        self.assertFalse(self.b.keys)

    def test_reward_during_other_sale(self):
        # 买后立即卖入口领取奖励后，必须重新识别原目标。
        with patch.object(core, 'find_body_match', side_effect=[
                core.BodyMatch(16, 20, 80, 240), core.BodyMatch()]):
            self.assertTrue(self.engine._sell_new_operator(self.cfg, Mock()))
        self.assertEqual(self.b.clicks[2], self.b.layout.target(3))
        self.assertEqual(len(self.b.clicks), 4)
        self.assertEqual(self.b.keys, [ord('X'),ord('X')])


if __name__ == '__main__':
    unittest.main()
