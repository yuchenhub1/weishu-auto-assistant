"""Fresh engines, one app state, temporary reports. No desktop, input APIs, or user configuration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import cv2
import auto_clicker as ac
import core
import diagnostics
import reward_flow
import transaction_replay as tr
import viewport
import workspace_ui
from test_diagnostics import _pair
from test_refresh217 import Replay
from test_transaction_replay import read


class Restart(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        app = self.app = ac.AutoClickerApp.__new__(ac.AutoClickerApp)
        app.events = ac._RuntimeEvents()
        self.addCleanup(app.events.close)
        app.base_dir, app.root = self.root, None
        app._set_running_ui = Mock()
        app._latest_report = app._report_view = None
        app._engine_generation = 0
        app.ui = workspace_ui.Workspace.__new__(workspace_ui.Workspace)
        app.ui.a = app
        app.ui.refresh_log = app.ui.draw_error = Mock()
        app.ui.message = None
        app.ui.dismissed = False

    def latest(self):
        with patch.object(diagnostics, 'show', side_effect=lambda *args:args[-1]()) as dialog:
            self.app._report_view = None
            self.app._show_reports()
            dialog.assert_called_once()
            return self.app._report_view

    def cycle(self, label, samples=True, replay=True, reward=False, post_failure=False, check_fresh=False):
        app = self.app
        app._engine_generation += 1
        generation = app._engine_generation
        api = Replay()
        engine = api.engine
        app.engine = engine
        api.cfg.strategy.update(samples=samples, replay=replay, miss_tracking=False)
        engine.diagnostic_root = self.root
        engine._log_callback = lambda text: app.events.put(('log',text))
        engine._finished_callback = lambda: app.events.put(('finished',generation))
        previous = viewport.observer.get()
        if check_fresh:
            self.assertIsNone(self.latest(), 'new engine exposed previous RAM preview')
        def fail(*_):
            if reward:
                before, after = _pair()
                engine._episode = reward_flow.Episode((),before=before,after=after,added=4)
                engine._report(label, success=True)
            if engine.recorder:
                engine.recorder.action(label)
            raise RuntimeError(label)
        api.click = fail
        grab = api.grab
        def short(rect):
            frame = grab(rect)
            if engine.state.last_error and rect[2] == 1920:
                return frame[:-1]
            return frame
        if post_failure:
            api.grab = short
        with patch('time.monotonic', api.clock):
            with self.assertRaisesRegex(AssertionError, label):
                api.run(lambda *_:core.MatchResult(.99,95,150,0,24,24))
        app._drain_events()
        self.assertIs(viewport.observer.get(), previous)
        self.assertIsNone(engine.recorder)
        self.assertIsNone(app.engine)
        self.assertEqual(app.ui.message, ('运行已停止',label))
        return engine

    def test_master_and_restart_independent_data(self):
        self.cycle('甲轮错误')
        saved, = self.root.rglob('replay-*.html')
        original = saved.read_bytes()
        existing = set(self.root.rglob('*'))
        self.cycle('乙轮错误',samples=False)
        self.assertEqual(existing, set(self.root.rglob('*')))
        self.cycle('丙轮错误',replay=False)
        self.assertEqual([saved], list(self.root.rglob('replay-*.html')))
        self.cycle('丁轮错误')
        newer, = set(self.root.rglob('replay-*.html')) - {saved}
        data = read(newer)[1]
        self.assertEqual(data['reason'],'丁轮错误')
        self.assertFalse(any(any(k in action for k in ('甲轮','乙轮','丙轮')) for _,action in data['actions']))
        self.assertEqual(saved.read_bytes(), original)

    def test_new_engine_does_not_expose_old_memory_during_run(self):
        self.cycle('旧记录', reward=True)
        self.assertEqual(self.latest()['reason'], '旧记录')
        self.cycle('本轮无样本', samples=False, check_fresh=True)

    def test_stopped_empty_run_does_not_inherit_ram_preview(self):
        self.cycle('旧记录', reward=True)
        self.cycle('本轮无样本', samples=False)
        self.assertIsNone(self.latest(), 'disabled round inherits previous RAM preview')

    def test_write_error_preserves_primary_ui_error_and_recovery(self):
        with patch.object(tr, '_publish', side_effect=PermissionError('磁盘只读')):
            self.cycle('原交易错误')
        self.assertFalse(list(self.root.rglob('replay-*.html')))
        self.assertTrue(any('磁盘只读' in t and k == 'warn' for t,k in self.app.ui.recent))
        self.cycle('下轮错误')
        self.assertEqual(len(list(self.root.rglob('replay-*.html'))), 1)

    def test_truncated_post_frame_reports_partial_result_in_log(self):
        self.cycle('交易错误', post_failure=True)
        self.assertEqual(len(list(self.root.rglob('replay-*.html'))), 1)
        self.assertTrue(any(('补拍' in t or '回放不完整' in t) and k == 'warn'
                            for t,k in self.app.ui.recent),
                        'partial replay was reported as fully saved')

    def test_no_partial_images_or_blocked_retry_after_disk_error(self):
        before, after = _pair()
        opened = Path.open
        def fail(path, mode='r', *a, **kw):
            if mode == 'xb' and path.name.endswith('标注.png'):
                raise OSError('模拟空间不足')
            return opened(path,mode,*a,**kw)
        with patch.object(diagnostics, '_MAX_RECORDS', 1):
            with patch.object(Path,'open',fail):
                failure = diagnostics.record(self.root,before,after,'首次失败')
            self.assertIn('模拟空间不足',failure['warning'])
            self.assertTrue(failure['_images'])
            self.assertFalse(failure['path'])
            left = len(list(self.root.rglob('*.png')))
            success = diagnostics.record(self.root,before,after,'恢复保存')
            self.assertEqual((left,bool(success['path'])),(0,True),
                             'partial screenshots consumed the only history slot')


if __name__=='__main__':
    cv2.setNumThreads(1)
    unittest.main(verbosity=2)
