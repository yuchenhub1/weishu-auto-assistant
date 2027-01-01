"""配置存取与退出保护。所有文件只写临时目录，禁用全局热键与游戏后端。"""
import json
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import cv2
import auto_clicker as ac
import core


def setUpModule():
    cv2.setNumThreads(1)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.path = self.base / 'config.json'
        self.backup = self.base / 'config.json.bak'

    def test_first_run_and_legacy(self):
        cfg, previous = core.load_config_snapshot(self.path)
        self.assertIsNone(previous)
        self.assertEqual(cfg, core.ClickerConfig())
        self.path.write_text('{"click_x":87,"other_version":{"x":1}}', encoding='utf-8-sig')
        old = self.path.read_bytes()
        cfg, previous = core.load_config_snapshot(self.path)
        self.assertEqual(cfg.click_x, 87)
        self.assertEqual(cfg.game_ui_mode, 'off')
        cfg.click_x = 89
        new = core.save_config_file(self.path, cfg, expected=previous)
        self.assertEqual(core.load_config_snapshot(self.path), (cfg, new))
        self.assertEqual(json.loads(new)['other_version'], {'x': 1})
        self.assertEqual(self.backup.read_bytes(), old)
        core.save_config_file(self.path, cfg, expected=new)
        self.assertEqual(self.backup.read_bytes(), old)

    def test_corruption_never_overwritten(self):
        for damaged in (b'{', b'\xff', b'null', b'[]', b'{"templates":"abc"}',
                        b'{"template_auto_sell": ["false"]}', b'{"click_interval_ms":null}',
                        b'{"threshold": NaN}', b'{"threshold": 1e999}',
                        b'{"strategy":{"targets":[]}}', b'{"sell_min_inliers":null}',
                        b'{"templates":["a\\u0000b"]}', b'{"target_window":"\\ud800"}',
                        b'{"click_x":4,"click_x":7}', b'{"corner_stop":1}'):
            with self.subTest(damaged=damaged):
                self.path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    core.load_config_file(self.path)
                with self.assertRaises(ValueError):
                    core.save_config_file(self.path, core.ClickerConfig())
                self.assertEqual(self.path.read_bytes(), damaged)
                self.assertFalse(self.backup.exists())

    def test_stale_session(self):
        cfg, previous = core.load_config_snapshot(self.path)
        another = core.save_config_file(self.path, core.ClickerConfig(click_x=8))
        with self.assertRaisesRegex(ValueError, '程序外'):
            core.save_config_file(self.path, cfg, expected=previous)
        self.assertEqual(self.path.read_bytes(), another)

    def test_failed_writes_leave_original_and_no_temporary_files(self):
        cfg = core.ClickerConfig(click_x=34)
        old = core.save_config_file(self.path, cfg)
        cfg.click_x = 35
        other = self.base / 'config.json.tmp'
        other.write_bytes(b'old temp')
        for failure in (patch('os.fsync', side_effect=OSError('磁盘空间不足')),
                        patch.object(Path, 'replace', side_effect=PermissionError('拒绝访问'))):
            with failure, self.assertRaises(OSError):
                core.save_config_file(self.path, cfg)
            self.assertEqual(self.path.read_bytes(), old)
            self.assertEqual(other.read_bytes(), b'old temp')
            self.assertEqual(list(self.base.glob('.*.tmp')), [])
        self.assertEqual(core.load_config_file(self.path).click_x, 34)

    def test_read_denied_is_not_first_run(self):
        with patch.object(Path, 'read_bytes', side_effect=PermissionError('拒绝访问')):
            with self.assertRaises(PermissionError):
                core.load_config_file(self.path)
            with self.assertRaises(PermissionError):
                core.save_config_file(self.path, core.ClickerConfig())


class OfflineUI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.path = self.base / 'config.json'
        self.enterContext(patch.object(ac, 'app_dir', return_value=self.base))
        self.enterContext(patch.object(ac.AutoClickerApp, '_setup_hotkeys'))
        self.backend = self.enterContext(patch.object(ac.winapi, 'WindowsBackend')).return_value

    def launch(self):
        root = tk.Tk()
        root.withdraw()
        def cleanup():
            try:
                if root.winfo_exists():
                    root.destroy()
            except tk.TclError:
                pass
            self.assertFalse(self.backend.mock_calls)
        self.addCleanup(cleanup)
        app = ac.AutoClickerApp(root)
        root.update_idletasks()
        for job in root.tk.call('after', 'info'):
            root.after_cancel(job)
        return app

    def test_damaged_startup_auto_save_and_close(self):
        self.path.write_bytes(b'{"template_names":["a"]')
        old = self.path.read_bytes()
        app = self.launch()
        self.assertEqual(app.ui.message[0], '配置读取失败')
        self.assertFalse(app._save_config_silent())
        app._on_close()
        self.assertTrue(app._closing)
        self.assertEqual(self.path.read_bytes(), old)

    def test_restart_and_unchanged_close(self):
        self.path.write_text('{"sell_select_offset_y":7,"hotkey_stop":"F10"}', encoding='utf-8')
        old = self.path.read_bytes()
        a = self.launch()
        a._on_close()
        self.assertEqual(self.path.read_bytes(), old)
        b = self.launch()
        b.var_click_interval.set('123')
        b._on_close()
        c = self.launch()
        self.assertEqual(c.var_click_interval.get(), '123')
        self.assertEqual(c.var_hotkey_stop.get(), 'F10')
        self.assertEqual(core.load_config_file(self.path).sell_select_offset_y, 7)
        c._on_close()

    def test_failure_stops_before_save_and_can_retry(self):
        old = core.save_config_file(self.path, core.ClickerConfig())
        a = self.launch()
        engine = Mock()
        a.engine = engine
        engine.is_alive.return_value = True
        engine.snapshot.return_value = core.EngineState()
        engine.session = None
        a.var_click_interval.set('111')
        def denied(*args, **kwargs):
            engine.request_stop.assert_called_once_with('关闭程序')
            raise PermissionError('拒绝访问')
        with patch.object(core, 'save_config_file', side_effect=denied):
            a._on_close()
        self.assertFalse(a._closing)
        self.assertIn('再次关闭', a.ui.message[1])
        self.assertEqual(self.path.read_bytes(), old)
        a.engine = None
        a._on_close()
        self.assertTrue(a._closing)
        self.assertEqual(core.load_config_file(self.path).click_interval_ms, 111)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == '__main__':
    unittest.main()
