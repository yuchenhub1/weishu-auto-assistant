"""隐私与历史轮换回归，仅使用模拟窗口和临时文件。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import core
import run_session
import reward_flow
from test_v212 import Shop, settings
from test_diagnostics import _pair


class RewardProtection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.window = Shop()
        self.e = core.Engine(settings(), self.window)
        self.e.diagnostic_root = self.root
        self.e.session = run_session.Session(self.e,self.e.config,[],[],[],{})
        self.before, self.after = _pair()

    def report(self, sold=False):
        episode = reward_flow.Episode((), before=self.before, after=self.after, added=4)
        self.e._episode = episode
        self.e._report('奖励识别异常', sold)
        self.assertTrue(episode.done)
        self.assertEqual(episode.sold, sold)
        return list(self.root.rglob('*.png'))

    def test_disabled_retains_episode_result_but_writes_nothing(self):
        self.e.config.strategy['samples'] = False
        self.assertFalse(self.report())
        self.assertFalse(self.report(True))
        self.assertIsNone(self.e.latest_report)
        self.assertFalse(list(self.root.iterdir()))

    def test_lost_focus_or_stop_refuses_automatic_diagnostics(self):
        self.window.active = False
        self.assertFalse(self.report())
        self.window.active = True
        self.e.request_stop()
        self.assertFalse(self.report())
        self.assertFalse(list(self.root.iterdir()))

    def test_moved_resized_replaced_or_unbound_window(self):
        layout = self.window.layout
        for candidate in (type(layout)((7, 9), layout.size),
                          type(layout)(layout.origin, (1280,720))):
            self.window.layout = candidate
            self.assertFalse(self.report())
        self.window.layout = layout
        self.e.backend = Shop()
        self.assertFalse(self.report())
        self.e.backend = self.window
        self.e.session._sample_window = None
        self.assertFalse(self.report())
        self.assertFalse(list(self.root.iterdir()))

    def test_valid_bound_report_and_existing_manual_history(self):
        self.assertEqual(len(self.report()), 4)
        history = Path(self.e.latest_report['path'])
        self.e.config.strategy['samples'] = False
        self.assertEqual(len(self.report()), 4)
        import diagnostics
        self.assertEqual(diagnostics._load(history)['reason'], '奖励识别异常')


class SampleStorage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root/'困难样本'
        self.folder.mkdir()

    def sample(self, text='失败'):
        run_session.sample(self.root, text, {}, {})
        return sorted(f for f in self.folder.iterdir() if run_session._owned_sample(f))

    def test_unrelated_name_and_legacy_records(self):
        own = self.folder/'case-20000101000000000000.html'
        own.write_bytes(b'personal notes')
        first, = self.sample('旧样本')
        legacy = first.read_text('utf8').replace(run_session._SAMPLE_HEADER, '<!doctype html>')
        first.write_text(legacy, encoding='utf8')
        self.assertTrue(run_session._owned_sample(first))
        with patch.object(run_session, '_SAMPLE_COUNT', 1):
            second, = self.sample('新样本')
        self.assertEqual(own.read_bytes(), b'personal notes')
        self.assertFalse(first.exists())
        self.assertTrue(second.is_file())

    def test_bytes_and_oversize_preserve_newest(self):
        first, = self.sample()
        with patch.object(run_session, '_SAMPLE_BYTES', first.stat().st_size + 16):
            second, = self.sample()
            self.assertFalse(first.exists())
            with self.assertRaises(OSError):
                self.sample('x' * 512)
            self.assertTrue(second.is_file())

    def test_failed_write_never_deletes_history_or_keeps_partial_file(self):
        old, = self.sample('原有报告')
        original = Path.open
        def open_for_test(path, mode='r', *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            if mode == 'xb':
                stream.write(b'partial')
                def fail(data):
                    raise OSError('模拟磁盘已满')
                stream.write = fail
            return stream
        with patch.object(run_session,'_SAMPLE_COUNT',1), patch.object(Path,'open',open_for_test):
            with self.assertRaisesRegex(OSError, '已满'):
                self.sample('新报告')
        self.assertEqual(list(self.folder.iterdir()), [old])
        self.assertIn('原有报告', old.read_text('utf8'))

    def test_linked_directory_rejected(self):
        for check in ('is_junction','is_symlink'):
            with self.subTest(check=check), patch.object(Path,check,return_value=True):
                with self.assertRaisesRegex(OSError,'链接'):
                    self.sample()
        self.assertFalse(list(self.folder.iterdir()))


if __name__ == '__main__':
    unittest.main()
