"""Only temporary files, an offscreen Tk root and a stubbed startup worker."""
import gc
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import core
import profiles
import test_persistence217 as fixture
import workspace_ui


LEGACY = b'\xef\xbb\xbf{"click_x":901,"click_y":603,"calibration_size":[1920,1080],"other_version":{"p":42}}'


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.base / 'config.json'
        self.backup = self.base / 'config.json.bak'
        self.current = b'{"click_x":500,"calibration_size":[1600,900]}'
        self.path.write_bytes(self.current)
        self.backup.write_bytes(LEGACY)
        self.next = core.ClickerConfig(click_x=300, calibration_size=[1280, 720])

    def test_failure_on_main_file_keeps_older_backup(self):
        replace = Path.replace

        def reject(src, dst):
            if dst == self.path:
                raise PermissionError('主配置被占用')
            return replace(src, dst)

        with patch.object(Path, 'replace', reject), self.assertRaises(PermissionError):
            core.save_config_file(self.path, self.next, expected=self.current)
        self.assertEqual(self.path.read_bytes(), self.current)
        self.assertEqual(self.backup.read_bytes(), LEGACY)
        self.assertEqual(list(self.base.glob('.*.tmp')), [])

    def test_persistent_full_disk_on_second_file_keeps_both_copies(self):
        def sync():
            yield None
            while True:
                yield OSError('磁盘已满')
        with patch('os.fsync', side_effect=sync()), self.assertRaises(OSError):
            core.save_config_file(self.path, self.next, expected=self.current)
        self.assertEqual(self.path.read_bytes(), self.current)
        self.assertEqual(self.backup.read_bytes(), LEGACY)
        self.assertEqual(list(self.base.glob('.*.tmp')), [])

    def test_failed_save_leaves_concurrent_backup_update_alone(self):
        replace = Path.replace
        other = b'{"click_x":59}'
        def reject(src, dst):
            if dst == self.path:
                self.backup.write_bytes(other)
                raise PermissionError('主配置被占用')
            return replace(src, dst)

        with patch.object(Path, 'replace', reject), self.assertRaises(PermissionError):
            core.save_config_file(self.path, self.next, expected=self.current)
        self.assertEqual(self.path.read_bytes(), self.current)
        self.assertEqual(self.backup.read_bytes(), other)

    def test_failed_save_without_backup_leaves_no_spurious_copy(self):
        self.backup.unlink()
        replace = Path.replace
        def reject(src, dst):
            if dst == self.path:
                raise PermissionError('主配置被占用')
            return replace(src, dst)
        with patch.object(Path, 'replace', reject), self.assertRaises(PermissionError):
            core.save_config_file(self.path, self.next, expected=self.current)
        self.assertEqual(self.path.read_bytes(), self.current)
        self.assertFalse(self.backup.exists())

    @unittest.skipUnless(os.name == 'nt', 'Windows read-only attribute')
    def test_read_only_primary_never_replaces_recovery_copy(self):
        self.path.chmod(stat.S_IREAD)
        try:
            with self.assertRaises(PermissionError):
                core.save_config_file(self.path, self.next, expected=self.current)
            self.assertEqual(self.path.read_bytes(), self.current)
            self.assertEqual(self.backup.read_bytes(), LEGACY)
        finally:
            self.path.chmod(stat.S_IWRITE)


class ProfilesAtStartup(unittest.TestCase):
    setUp = fixture.OfflineUI.setUp
    launch = fixture.OfflineUI.launch

    def test_migrate_repeat_switch_failed_switch_then_recover(self):
        self.path.write_bytes(LEGACY)
        backup = self.base / 'config.json.bak'
        store = profiles.ProfileStore(self.base)
        store.save('小窗', core.ClickerConfig(click_x=500, click_y=333, calibration_size=[1600,900]))
        store.save('便携', core.ClickerConfig(click_x=300, click_y=211, calibration_size=[1280,720]))
        a = self.launch()
        self.assertEqual(a.calibration_size, [1920,1080])
        self.assertEqual(a.game_ui_mode.get(), 'off')
        with patch.object(workspace_ui, 'Thread') as thread:
            thread.return_value.is_alive.return_value = False
            for _ in range(2):
                profiles.activate(a, store, '小窗')
                self.assertTrue(a.ui.pending and a.ui.warming)
                self.assertFalse(a.ui.ready or a.ui.reviewed or a.ui.start_allowed())
                a.ui.jobs.put((None, 'done', ''))
                a.ui.poll_check()
                self.assertTrue(a.ui.ready and a.ui.pending)
                self.assertFalse(a.ui.start_allowed())
                self.assertIsNone(a._save_job)
                self.assertEqual(backup.read_bytes(), LEGACY)
            current = self.path.read_bytes()
            self.assertEqual(json.loads(current)['other_version'], {'p':42})
            old_form = a._read_config_from_ui()
            replace = Path.replace
            def reject(src, dst):
                if dst == self.path:
                    raise PermissionError('主配置只读')
                return replace(src, dst)
            with patch.object(Path,'replace',reject), self.assertRaises(PermissionError):
                profiles.activate(a, store, '便携')
            self.assertEqual(a._read_config_from_ui(), old_form)
            self.assertEqual(a._saved_form, old_form)
            self.assertIsNone(a._save_job)
            self.assertTrue(a.ui.ready and a.ui.pending)
            self.assertEqual(self.path.read_bytes(), current)
            self.assertEqual(backup.read_bytes(), LEGACY)
            profiles.activate(a, store, '便携')
            self.assertEqual(a.calibration_size, [1280,720])
            self.assertEqual(backup.read_bytes(), current)
            self.assertEqual(thread.call_count,3)
        a._on_close()
        self.assertTrue(a._closing)

    def test_malformed_startup_never_overwrites_either_copy(self):
        self.path.write_bytes(b'{"click_x":')
        backup = self.base / 'config.json.bak'
        backup.write_bytes(LEGACY)
        store = profiles.ProfileStore(self.base)
        store.save('保留', core.ClickerConfig(calibration_size=[1440,810]))
        a = self.launch()
        with self.assertRaisesRegex(ValueError,'配置|暂停保存'):
            profiles.activate(a, store, '保留')
        self.assertFalse(a._save_config_silent())
        a._on_close()
        self.assertTrue(a._closing)
        self.assertEqual(self.path.read_bytes(), b'{"click_x":')
        self.assertEqual(backup.read_bytes(), LEGACY)


def tearDownModule():
    gc.collect()
