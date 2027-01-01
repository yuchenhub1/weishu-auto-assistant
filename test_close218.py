"""Exercise Tk's actual timer and widget teardown without desktop access."""
import gc
import os
from pathlib import Path
import tempfile
from threading import Event, get_ident
import tkinter as tk
import unittest
from unittest.mock import patch
import weakref

from PIL import Image

import auto_clicker as ac
import core
import fund_picker
import materials_ui
import model_picker
import startup_check
import video_test


class BackgroundWindow:
    """Permanently out of focus. No capture, mouse or keyboard implementation."""
    def __init__(self):
        self.waiting = Event()

    def client_origin(self, title):
        return (0, 0)

    def client_size(self, title):
        return (1920, 1080)

    def cursor_pos(self):
        return (90, 90)

    def is_foreground(self, title):
        self.waiting.set()
        return False


class CloseTests(unittest.TestCase):
    def setUp(self):
        # Earlier destroyed interpreters must be collected on their Tk thread.
        gc.collect()
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AUTO_CLICKER_SMOKE_TEST_MS='1'))
        self.enterContext(patch.object(ac, 'app_dir', new=lambda: self.base))
        self.enterContext(patch.object(ac.winapi, 'WindowsBackend', new=BackgroundWindow))
        self.monitor = self.enterContext(patch.object(ac.winapi, 'HotkeyMonitor',
                                                     side_effect=AssertionError('hotkeys forbidden')))
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.cleanup_window)
        self.app = ac.AutoClickerApp(self.root)
        self.destroyed = []
        self.root.bind('<Destroy>', lambda e: self.destroyed.append('root')
                       if e.widget is self.root else None, add='+')

    def cleanup_window(self):
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except tk.TclError:
            pass
        self.monitor.assert_not_called()

    def check_closed(self):
        self.assertTrue(self.app._closing)
        self.assertEqual(self.destroyed, ['root'])
        self.assertTrue(self.app.events._archive.closed)
        self.assertFalse(self.root.tk.call('after', 'info'))
        self.assertFalse((self.base / 'error.log').exists())
        for var in vars(self.app).values():
            if isinstance(var, tk.Variable):
                self.assertFalse(var.trace_info(), str(var))

    def test_close_before_first_idle_preserves_child_command_ownership(self):
        child = tk.Frame(self.root)
        child.after_idle(self.fail, 'unexpected idle callback')
        child.after(400, self.fail, 'unexpected timer')
        self.app._on_close()
        self.app._on_close()
        self.check_closed()

    def test_preload_finishing_after_close(self):
        entered, release = Event(), Event()
        releases = []
        # Like a photo held by a destroyed widget cycle, this finalizer must
        # run on the Tk thread before the preload worker can trigger GC.
        child = tk.Frame(self.root)
        child.cycle = child
        weakref.finalize(child, lambda: releases.append(get_ident()))
        del child

        def preload(cfg, assets, events):
            entered.set()
            release.wait(30)
            events.put((None, 'done', ''))

        with patch.object(startup_check, 'check', new=preload):
            self.app.ui.initialize()
            worker = self.app.ui.worker
            try:
                self.assertTrue(entered.wait(3))
                self.app._on_close()
                self.check_closed()
                self.assertEqual(releases, [get_ident()])
            finally:
                release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())

    def test_video_panel_cancelled_by_main_close(self):
        entered = Event()

        def analyze(job):
            entered.set()
            job.cancel.wait(30)

        panel = video_test.open_dialog(self.app)
        panel.withdraw()
        panel.launch(analyze, '模拟离线识别')
        thread, job = panel.thread, panel.job
        try:
            self.assertTrue(entered.wait(3))
            self.app._on_close()
            self.assertTrue(job.cancel.is_set())
            self.assertTrue(panel.closed)
            self.assertIsNone(self.app._video_panel)
            self.check_closed()
        finally:
            job.cancel.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(job.error)
        self.assertTrue(all(not var.trace_info() for var in panel.vars))

    def test_dialog_traces_release_only_their_own_callbacks(self):
        path = self.base / 'card.png'
        Image.new('RGB', (16, 16), 'blue').save(path)
        refs = []

        def check_dialog(dialog, variables, close):
            dialog.withdraw()
            refs.append(weakref.ref(dialog))
            var = variables[0]
            self.assertTrue(all(v.trace_info() for v in variables))
            external = []
            token = var.trace_add('write', lambda *_: external.append(1))
            try:
                tk.Frame(dialog).destroy()
                self.assertEqual(len(var.trace_info()), 2)
                close()
                self.assertEqual([name for _, name in var.trace_info()], [token])
                self.assertTrue(all(not v.trace_info() for v in variables[1:]))
                var.set(var.get())
                self.assertEqual(external, [1])
            finally:
                var.trace_remove('write', token)

        d = video_test.open_dialog(self.app)
        check_dialog(d, d.vars, d.shutdown)
        d = materials_ui.open_dialog(self.app)
        check_dialog(d, (d.name, d.skin), d.close)
        d = fund_picker.FundPicker(self.app)
        check_dialog(d, (d.enabled, d.low, d.high), d.destroy)
        with patch.object(model_picker.db, 'entries', new=lambda: []):
            d = model_picker.Picker(self.root, path)
            check_dialog(d, (d.query,), d.destroy)
        del d
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.app._on_close()
        self.check_closed()

    def test_failed_save_keeps_callbacks_until_second_close_and_stops_engine(self):
        path = self.base / 'sample.png'
        image = Image.new('RGB', (20, 20), 'white')
        image.paste('black', (0, 0, 10, 20))
        image.save(path)
        cfg = core.ClickerConfig(target_window='模拟后台窗口', click_x=110, click_y=150,
            region_left=20, region_top=30, region_width=80, region_height=50,
            templates=[str(path)], template_kind=['equipment'], reward_enabled=False)
        engine = self.app.engine = core.Engine(cfg, self.app.backend)
        self.app.var_click_interval.set('221')
        called = []
        child = tk.Frame(self.root)
        child.after_idle(called.append, 'still active')
        engine.start()
        try:
            self.assertTrue(self.app.backend.waiting.wait(5))
            with patch.object(core, 'save_config_file', side_effect=PermissionError('拒绝写入')):
                self.app._on_close()
                self.assertFalse(engine.is_alive())
                self.assertEqual(engine.snapshot().stop_reason, '关闭程序')
                self.assertFalse(engine.snapshot().last_error)
                self.assertFalse(self.app._closing)
                self.assertFalse(self.app.events._archive.closed)
                self.assertTrue(self.app.var_click_interval.trace_info())
                self.assertIn('再次关闭', self.app.ui.message[1])
                self.root.update_idletasks()
                self.assertEqual(called, ['still active'])
                child.after(500, self.fail, 'unexpected timer')
                self.app._on_close()
            self.check_closed()
            self.assertFalse((self.base / 'config.json').exists())
        finally:
            if engine.is_alive():
                engine.request_stop()
                engine.join(3)


def tearDownModule():
    gc.collect()


if __name__ == '__main__':
    unittest.main()
