"""交易回放仅使用模拟窗口和临时目录。无需桌面或输入设备。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import base64
import json
import re
import tempfile
import unittest

import cv2
import numpy as np

import transaction_replay as replay
import viewport


class Window:
    active = True
    origin = (-200, 45)
    size = (320, 180)

    def __init__(self):
        self.grabs = []
        self.rgb = np.full((180, 320, 3), (216, 65, 17), dtype=np.uint8)
        self.on_grab = None

    def client_origin(self, title):
        return self.origin

    def client_size(self, title):
        return self.size

    def is_foreground(self, title):
        return self.active

    def grab(self, box):
        self.grabs.append(box)
        if self.on_grab:
            self.on_grab()
        return self.rgb


class Clock:
    now = 100.
    stopped = False

    def wait(self, delay):
        self.now += delay
        return self.stopped

    def is_set(self):
        return self.stopped


def read(path):
    page = path.read_text(encoding='utf-8')
    raw = re.search(r'<script id="data" type="application/json">(.+?)</script>', page)
    return page, json.loads(raw.group(1))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = SimpleNamespace(target_window='game', relative_to_window=True, strategy={})
        self.window = Window()
        self.clock = Clock()
        self.r = replay.Recorder(self.root, self.cfg, self.window, clock=lambda: self.clock.now)

    def sample(self):
        self.assertTrue(self.r.frame(self.window.rgb, '购买'))
        self.assertTrue(self.r.error('出售异常'))
        return self.r.save()

    def test_no_failure_no_disk_or_additional_capture(self):
        self.assertTrue(self.r.frame(self.window.rgb, '购买'))
        self.assertFalse(self.r.capture('观察'))
        self.assertTrue(self.r.frame(self.window.rgb, '出售', force=True))
        self.assertEqual(len(self.r.frames), 1)
        self.assertEqual(len(self.r.actions), 3)
        self.assertIsNone(self.r.save())
        self.assertFalse(self.window.grabs)
        self.assertFalse(list(self.root.iterdir()))

    def test_safety_switch_and_unbound_window(self):
        for field, value in [('relative_to_window', False), ('target_window', ''),
                             ('target_window', 'changed'), ('strategy', {'samples': False})]:
            with patch.object(self.cfg, field, value):
                self.assertFalse(self.r.action('日志'))
                self.assertFalse(self.r.frame(self.window.rgb))
                self.assertFalse(self.r.capture())
                self.assertIsNone(self.r.finish('失败', self.clock))
        self.assertFalse(self.window.grabs)
        self.assertFalse(list(self.root.iterdir()))

    def test_switch_off_invalidates_memory_before_save(self):
        self.r.capture('提交')
        self.r.error('失败')
        self.cfg.strategy['samples'] = False
        self.assertIsNone(self.r.save())
        self.assertFalse(self.r.frames or self.r.actions)
        self.assertFalse(list(self.root.iterdir()))

    def test_focus_lost_while_grabbing_rejects_client(self):
        self.r.frame(self.window.rgb, '定位')
        self.clock.wait(.25)
        self.window.on_grab = lambda: setattr(self.window, 'active', False)
        self.assertFalse(self.r.capture())
        self.assertIsNone(self.r.finish('已失焦', self.clock))
        self.assertFalse(self.r.frames or self.r.actions)
        self.assertEqual(self.window.grabs, [(-200,45,320,180)])
        self.assertFalse(list(self.root.iterdir()))

    def test_geometry_change_after_error_clears_all(self):
        self.r.capture()
        self.r.error('掉帧')
        self.window.origin = (-191,45)
        self.assertIsNone(self.r.finish('停止', self.clock))
        self.assertFalse(self.r.frames)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_input_and_exceptions(self):
        a = self.window.rgb
        for bad in [None, a[1:], a[:,:,0], a.astype(np.float32), np.zeros((1,1,4))]:
            self.assertFalse(self.r.frame(bad))
        with patch.object(self.window, 'grab', side_effect=RuntimeError('失焦')):
            self.assertFalse(self.r.capture())
        with patch.object(self.window, 'client_origin', side_effect=RuntimeError('尺寸变化')):
            self.assertFalse(self.r.frame(a))
        self.assertFalse(self.r.frames)

    def test_ring_is_bounded_and_history_expires(self):
        for i in range(500):
            self.clock.wait(.025)
            self.r.frame(self.window.rgb, str(i), force=True)
        self.assertLessEqual(len(self.r.actions), replay.MAX_ACTIONS)
        self.assertLessEqual(len(self.r.frames), 21)
        self.assertGreaterEqual(self.r.frames[0][0], self.clock.now-replay.BEFORE)
        self.assertLess(self.r.frames[0][0], self.clock.now-3.6)
        self.clock.wait(5)
        self.r.error('恢复失败')
        self.assertFalse(self.r.frames or self.r.actions)

    def test_memory_has_independent_scaled_copy(self):
        self.window.size = (1920,1080)
        self.r = replay.Recorder(self.root, self.cfg, self.window, clock=lambda: self.clock.now)
        raw = np.zeros((1080,1920,3), np.uint8)
        self.assertTrue(self.r.frame(raw))
        img = self.r.frames[0][1]
        self.assertEqual(img.shape, (432,768,3))
        self.assertFalse(np.shares_memory(raw,img))
        self.assertLess(img.nbytes * replay.MAX_FRAMES, 31*1024*1024)

    def test_post_error_is_limited_and_has_no_external_dependencies(self):
        for i in range(21):
            self.r.frame(self.window.rgb, '检查'+str(i))
            self.clock.wait(.2)
        path = self.r.finish('点击后未确认', self.clock)
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent.name, '交易回放')
        page, data = read(path)
        self.assertEqual(data['reason'], '点击后未确认')
        self.assertLessEqual(len(data['frames']), replay.MAX_FRAMES)
        self.assertLessEqual(data['frames'][0][0], -3700)
        self.assertEqual(data['frames'][-1][0], 2000)
        self.assertTrue(all(-4000 <= t <= 2000 for t,_ in data['frames']))
        self.assertFalse(self.r.frames or self.r.actions)
        self.assertNotIn('https://', page)
        self.assertNotIn('http://', page)
        self.assertIn("default-src 'none'", page)
        self.assertIn('type="range"', page)
        self.assertIn('requestAnimationFrame', page)

    def test_rgb_order_and_hostile_log_text(self):
        text = '</script><script>alert("x")</script> & 独立样本'
        self.r.frame(self.window.rgb, text)
        self.window.rgb.fill(0)
        self.r.error(text)
        page, data = read(self.r.save())
        self.assertNotIn(text, page)
        self.assertEqual(data['reason'], text)
        self.assertEqual(data['actions'][0][1], text)
        jpg = np.frombuffer(base64.b64decode(data['frames'][0][1]), np.uint8)
        image = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        np.testing.assert_allclose(image[0,0,::-1], [216,65,17], atol=4)

    def test_stop_does_not_take_another_picture(self):
        self.r.frame(self.window.rgb, '检查')
        self.clock.stopped = True
        path = self.r.finish('用户停止', self.clock)
        self.assertFalse(self.window.grabs)
        self.assertEqual(len(read(path)[1]['frames']), 1)

    def test_manual_post_frames_respect_first_failure_time(self):
        self.r.frame(self.window.rgb, '准备')
        self.clock.wait(.5)
        self.r.error('第一次')
        self.clock.wait(.5)
        self.r.error('第二次')
        self.assertTrue(self.r.capture())
        self.clock.wait(1.6)
        self.assertFalse(self.r.capture())
        self.assertFalse(self.r.action('过期'))
        data = read(self.r.save())[1]
        self.assertEqual(data['reason'], '第一次')
        self.assertEqual([t for t,_ in data['frames']], [-500,500])

    def test_file_count_and_size_quota_leave_user_files_untouched(self):
        first = self.sample()
        foreign = first.parent / 'replay-20260302123356123456.html'
        foreign.write_text('个人记录', encoding='utf-8')
        with patch.object(replay, 'MAX_RECORDS', 1):
            second = self.sample()
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        with patch.object(replay, 'MAX_BYTES', second.stat().st_size+64):
            third = self.sample()
        self.assertFalse(second.exists())
        self.assertTrue(third.exists())
        self.assertEqual(foreign.read_text(encoding='utf-8'), '个人记录')
        with patch.object(replay, 'MAX_BYTES', 10):
            self.assertIsNone(self.sample())
            self.assertIn('限额', self.r.warning)
        self.assertTrue(third.is_file())

    def test_save_error_is_nonfatal(self):
        with patch.object(replay, '_publish', side_effect=PermissionError('只读')):
            self.assertIsNone(self.sample())
        self.assertIn('只读', self.r.warning)
        self.assertFalse(self.r.frames or self.r.actions)
        self.assertTrue(self.sample().exists())
        self.assertFalse(self.r.warning)

    def test_moved_first_frame_cannot_rebind_during_finish(self):
        self.window.origin = (125, 33)
        self.assertFalse(self.r.frame(self.window.rgb))
        self.assertIsNone(self.r.finish('首帧取图期间窗口移动', self.clock))
        self.assertFalse(self.window.grabs)
        self.assertFalse(list(self.root.iterdir()))

    def test_scaled_observer_checks_geometry_once_for_accepted_frame(self):
        scaled = viewport.for_window(self.window, 'game', (640, 360))
        recorder = replay.Recorder(self.root, self.cfg, scaled, clock=lambda: self.clock.now)
        image = np.zeros((360,640,3), np.uint8)
        with patch.object(scaled, 'check', wraps=scaled.check) as check:
            self.assertTrue(recorder.frame(image))
            for _ in range(10):
                self.assertFalse(recorder.frame(image))
            check.assert_called_once()
        self.assertFalse(self.window.grabs)
        self.clock.wait(.3)
        self.window.size = (640,360)
        self.assertFalse(recorder.frame(image))
        self.assertFalse(recorder.frames)

    def test_delayed_error_handling_does_not_repeat_elapsed_samples(self):
        self.r.frame(self.window.rgb)
        self.r.error('已停止')
        self.clock.wait(1.55)
        data = read(self.r.finish('补拍', self.clock))[1]
        self.assertEqual(data['reason'], '已停止')
        self.assertLessEqual(len(self.window.grabs), 4)
        self.assertGreaterEqual(data['frames'][-1][0], 1800)

    def test_lightweight_capture_and_loss_of_focus(self):
        def capture(rect):
            self.assertEqual(rect, (-200,45,320,180))
            self.window.active = False
            return self.window.rgb
        self.window.grab_shop = capture
        self.assertFalse(self.r.capture())
        self.assertFalse(self.window.grabs)
        self.assertFalse(self.r.frames)
        self.window.active = True
        self.assertIsNone(self.r.finish('失焦', self.clock))

    def test_focus_lost_in_geometry_query(self):
        def switched(title):
            self.window.active = False
            return self.window.size
        self.window.client_size = switched
        self.assertFalse(self.r.frame(self.window.rgb))
        self.assertFalse(self.r.frames)


class EngineIntegration(unittest.TestCase):
    """执行实际 Engine.run 和 viewport.Frame，窗口、匹配结果与时钟来自内存。"""
    def setUp(self):
        from test_refresh217 import Replay
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.api = Replay()
        self.engine = self.api.engine
        self.engine.diagnostic_root = self.root
        self.cfg = self.api.cfg
        self.cfg.strategy.update(samples=True, replay=True, miss_tracking=False)
        self.logs = []
        self.engine._log_callback = self.logs.append
        self.observed = []
        self.before_click = lambda: None
        self.frames_after_failure = 0
        self.api.click = self.simulated_purchase

    def simulated_purchase(self, x, y):
        recorder = self.engine.recorder
        if recorder:
            self.assertEqual(viewport.observer.get(), recorder.frame)
            self.observed.append((recorder, len(recorder.frames)))
        self.api.clicks.append((x,y))
        self.before_click()
        if not self.engine._stop_event.is_set():
            raise RuntimeError('交易反馈中断')

    def play(self, error='交易反馈中断'):
        import core
        def match(*_):
            return core.MatchResult(.99,95,150,0,24,24)
        previous = viewport.observer.get()
        with patch('time.monotonic', self.api.clock):
            if error:
                with self.assertRaisesRegex(AssertionError, error):
                    self.api.run(match)
                self.assertRegex(self.engine.state.last_error, error)
            else:
                self.api.run(match)
        self.assertIs(viewport.observer.get(), previous)
        self.assertIsNone(self.engine.recorder)
        self.assertTrue(all(not r.frames and not r.actions for r,_ in self.observed))
        return list(self.root.rglob('replay-*.html'))

    def test_engine_observes_purchase_and_terminates_before_supplement(self):
        self.cfg.calibration_size = (1920,1080)
        paths = self.play()
        self.assertEqual(len(paths), 1)
        self.assertEqual(self.api.clicks, [(468,962)])
        self.assertTrue(self.observed[0][1])
        data = read(paths[0])[1]
        self.assertEqual(data['reason'], '交易反馈中断')
        self.assertTrue(any('购买 A' in action for _,action in data['actions']))
        self.assertLess(data['frames'][0][0], 0)
        self.assertGreaterEqual(data['frames'][-1][0], 1800)

    def test_engine_stopping_normally_releases_frames_without_publication(self):
        self.before_click = self.engine.request_stop
        self.assertFalse(self.play(error=None))
        self.assertTrue(self.observed[0][1])
        self.assertEqual(sum(width == 1920 for _,width in self.api.captures), 1)

    def test_engine_samples_disabled(self):
        self.cfg.strategy['samples'] = False
        self.assertFalse(self.play())
        self.assertFalse(self.observed)
        self.assertFalse(list(self.root.rglob('*.html')))

    def test_engine_replay_disabled(self):
        self.cfg.strategy['replay'] = False
        self.assertFalse(self.play())
        self.assertFalse(self.observed)

    def test_engine_no_capture_if_focus_lost_after_action(self):
        self.before_click = lambda: setattr(self.api, 'active', False)
        self.assertFalse(self.play())
        self.assertTrue(self.observed[0][1])
        self.assertFalse(list(self.root.rglob('*.html')))

    def test_engine_focus_lost_during_post_capture(self):
        grab = self.api.grab
        def capture(rect):
            result = grab(rect)
            if self.engine.state.last_error and rect[2] == 1920:
                self.frames_after_failure += 1
                self.api.active = False
            return result
        self.api.grab = capture
        self.assertFalse(self.play())
        self.assertEqual(self.frames_after_failure, 1)

    def test_engine_window_moved_in_first_grab(self):
        grab = self.api.grab
        def capture(rect):
            result = grab(rect)
            if len(self.api.captures) == 1:
                self.api.layout = type(self.api.layout)((10,0), self.api.layout.size)
            return result
        self.api.grab = capture
        self.assertFalse(self.play('窗口'))
        self.assertFalse(self.api.clicks)

    def test_engine_cannot_rebind_window_after_transaction(self):
        def move():
            self.api.layout = type(self.api.layout)((10,0), self.api.layout.size)
        self.before_click = move
        self.assertFalse(self.play())
        self.assertEqual(sum(width == 1920 for _,width in self.api.captures), 1)

    def test_engine_preserves_original_failure_on_read_only_disk(self):
        with patch.object(replay, '_publish', side_effect=PermissionError('磁盘只读')):
            self.assertFalse(self.play())
        self.assertIn('磁盘只读', ''.join(self.logs))
        self.assertEqual(self.engine.state.last_error, '交易反馈中断')

    def test_engine_preserves_original_failure_on_metadata_error(self):
        with patch.object(replay, 'datetime') as stamp:
            stamp.now.side_effect = OSError('系统时间不可用')
            self.assertFalse(self.play())
        self.assertEqual(self.engine.state.last_error, '交易反馈中断')


if __name__ == '__main__':
    unittest.main()
