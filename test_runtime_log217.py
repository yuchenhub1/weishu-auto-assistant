"""Long-run logging with simulated producers, no hotkeys, capture or input."""
import base64
from collections import deque
import io
from pathlib import Path
import queue
import re
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import auto_clicker as ac
import run_session
import workspace_ui


def setUpModule():
    cv2.setNumThreads(1)


class RuntimeLogs(unittest.TestCase):
    def setUp(self):
        self.events = ac._RuntimeEvents()
        self.addCleanup(self.events.close)

    def test_enabling_replay_is_not_a_warning(self):
        e = self.events
        e.record('异常回放已开启，仅在前台缓存游戏客户区，出错时保存到本机。')
        self.assertEqual(e.snapshot('warn', 0)[1:3], (0, 0))
        e.record('异常回放已开启，但保存失败')
        e.record('出错，已停止：资金异常')
        self.assertEqual(e.snapshot('warn', 0)[1:3], (1, 1))
        self.assertEqual(len(e.snapshot('warn', 0)[-1]), 2)

    def test_full_export_after_burst_and_independent_error_view(self):
        e = self.events
        e.put(('log', '出错，已停止：早期错误'))
        e.put(('log', '资金未确认'))
        for i in range(30000):
            e.put(('log', f'刷新记录 {i}'))
        serial, errors, warns, latest, rows = e.snapshot('all', 0)
        self.assertEqual((serial, errors, warns), (30002, 1, 1))
        self.assertEqual(len(rows), e.LIMIT)
        self.assertIn('29999', latest[0])
        self.assertEqual(len(e.snapshot('warn', 0)[-1]), 2)
        self.assertIn('早期错误', e.snapshot('error', 0)[-1][0][0])
        self.assertIn('早期错误', e.take_alert())
        self.assertIsNone(e.take_alert())
        self.assertIsNone(e.snapshot('all', serial))
        with self.assertRaises(queue.Empty):
            e.get_nowait()
        output = io.BytesIO()
        self.assertEqual(e.export(output), (30002, ''))
        body = output.getvalue().decode('utf-8-sig')
        self.assertIn('早期错误', body)
        self.assertIn('资金未确认', body)
        self.assertEqual([int(k) for k in re.findall(r'刷新记录 (\d+)', body)], list(range(30000)))

    def test_stop_and_finish_survive_start_burst(self):
        e = self.events
        for i in range(10000):
            e.put(('hotkey', 'start'))
            e.put(('blocked_start', None))
            e.put(('finished', i))
        e.put(('hotkey', 'stop'))
        e.put(('hotkey', 'start'))
        self.assertEqual(e.get_nowait(), ('hotkey', 'stop'))
        self.assertEqual(e.get_nowait(), ('finished', 9999))
        with self.assertRaises(queue.Empty):
            e.get_nowait()

    def test_export_snapshot_during_logging(self):
        e = self.events
        e.record('最初')
        class Output(io.BytesIO):
            def write(self, data):
                if not self.tell():
                    e.record('下次导出')
                return super().write(data)
        first, second = Output(), io.BytesIO()
        self.assertEqual(e.export(first), (1, ''))
        self.assertNotIn('下次导出', first.getvalue().decode('utf-8-sig'))
        self.assertEqual(e.export(second), (2, ''))
        self.assertIn('下次导出', second.getvalue().decode('utf-8-sig'))

    def test_failed_temporary_storage_is_visible(self):
        e = self.events
        e.record('原始记录')
        with patch.object(e._archive, 'write', side_effect=PermissionError('拒绝访问')):
            e.record('尚未归档')
        self.assertIn('写入失败', e.take_alert())
        e.record('出错，已停止：末条错误')
        output = io.BytesIO()
        count, warning = e.export(output)
        self.assertEqual(count, 3)
        self.assertIn('拒绝访问', warning)
        body = output.getvalue().decode('utf-8-sig')
        for item in ('记录可能不完整', '原始记录', '尚未归档', '末条错误'):
            self.assertIn(item, body)

    def test_log_render_batched_and_filtered(self):
        e = self.events
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = Mock(events=e)
        app.log_text = t = tk.Text(root)
        ui = workspace_ui.Workspace.__new__(workspace_ui.Workspace)
        ui.a, ui.page, ui._log_serial = app, 'logs', 0
        ui._row_heights = deque()
        ui.log_filter, ui.log_buttons = 'all', {}
        ui.errors = ui.warns = 0
        ui.nav, ui.count, ui.latest = {'logs': [None, None, Mock()]}, Mock(), Mock()
        e.record('出错，已停止：已捕获')
        for i in range(5000):
            e.record(f'记录 {i}')
        with patch.object(t, 'insert', wraps=t.insert) as insert:
            ui.refresh_log()
            ui.refresh_log()
            insert.assert_called_once()
        self.assertEqual(len(t.get('1.0', 'end-1c').splitlines()), e.LIMIT)
        self.assertIn('记录 4999', t.get('1.0', 'end'))
        e.record('长记录开头'+'\n内容'*600+'长记录结尾')
        ui.refresh_log()
        self.assertIn('长记录开头', t.get('1.0', 'end'))
        self.assertIn('长记录结尾', t.get('1.0', 'end'))
        ui.filter('error')
        self.assertIn('已捕获', t.get('1.0', 'end'))
        self.assertTrue(t.tag_ranges('error'))
        self.assertNotIn('记录 4999', t.get('1.0', 'end'))
        ui.page = 'home'
        e.record('出错，已停止：后台记录')
        ui.refresh_log()
        self.assertNotIn('后台记录', t.get('1.0', 'end'))
        ui.refresh_log(reset=True)
        self.assertIn('后台记录', t.get('1.0', 'end'))


class LocalReports(unittest.TestCase):
    def test_category_original_pixels_and_escaping(self):
        money = np.arange(24*16*3, dtype=np.uint8).reshape(16,24,3)
        tiles = {'shop': np.zeros((30,64,3),np.uint8), 'money': money}
        with tempfile.TemporaryDirectory() as tmp:
            run_session.sample(tmp, '资金无法确认<script>', tiles, {'held': '<em>旧牌</em>'})
            html = next(Path(tmp).rglob('case-*.html')).read_text('utf-8')
        self.assertIn('资金读数', html)
        self.assertIn('备战区记录', html)
        self.assertIn('放大 4 倍', html)
        self.assertNotIn('<em>', html)
        self.assertNotIn('<script>', html)
        images = re.findall('base64,([^"]+)', html)
        self.assertEqual(len(images), 2)
        data = np.frombuffer(base64.b64decode(images[0]), np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR)[:,:,::-1], money)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == '__main__':
    unittest.main()
