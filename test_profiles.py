"""v2.12.0 profiles. Temporary files, a hidden Tk root and mocked input only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import Mock, call, patch
import zipfile

import cv2
import numpy as np
from PIL import Image

import auto_clicker as ac
import core
import front_library
import materials
import profiles
import reward_bench
import stack_cards


def setUpModule():
    cv2.setNumThreads(1)


class Files(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.store = profiles.ProfileStore(self.base)
        self.card = self.base / 'templates' / '商店.png'
        self.card.parent.mkdir()
        data = np.random.default_rng(18).integers(0, 256, (80, 140, 3), np.uint8)
        Image.fromarray(data).save(self.card)
        self.cfg = core.ClickerConfig(templates=[str(self.card)], template_names=['测试'],
                                      template_bodies=[''], template_roles=['stack'],
                                      template_min_funds=[7], reward_exclude_templates=[str(self.card)],
                                      reward_exclude_enabled=[False], coin_templates=[str(self.card)],
                                      strategy={'limit': 77, 'samples': False}, calibration_size=[1920, 1080],
                                      reward_boxes=[list(b) for b in reward_bench.DEFAULT_BOXES])

    def test_full_round_trip_and_independent_templates(self):
        expected = self.card.read_bytes()
        self.store.save('桌面端', self.cfg)
        self.assertEqual(self.cfg.templates, [str(self.card)])
        self.store.copy('桌面端', '副本')
        self.store.rename('副本', '便携')
        self.store.delete('桌面端')
        self.assertEqual(self.store.names(), ['便携'])
        exported = self.base / '设置.zip'
        self.store.export_file('便携', exported)
        with zipfile.ZipFile(exported) as file:
            self.assertNotIn(str(self.base), file.read('config.json').decode('utf8'))
            self.assertEqual(len(file.namelist()), 2)
        self.card.unlink()
        other = profiles.ProfileStore(Path(self.enterContext(TemporaryDirectory())))
        other.import_file(exported, '异地')
        restored = other.load('异地')
        self.assertEqual(restored.calibration_size, [1920, 1080])
        self.assertEqual(restored.reward_boxes, self.cfg.reward_boxes)
        self.assertEqual(restored.strategy, self.cfg.strategy)
        self.assertEqual(restored.template_bodies, [''])
        self.assertEqual(restored.template_min_funds, [7])
        self.assertEqual(restored.template_roles, ['stack'])
        self.assertEqual(restored.reward_exclude_enabled, [False])
        self.assertEqual(restored.templates, restored.coin_templates)
        self.assertEqual(restored.templates, restored.reward_exclude_templates)
        self.assertEqual(other.load('异地'), restored)
        other.delete('异地')
        self.assertEqual((other.base / restored.templates[0]).read_bytes(), expected)

    def test_no_clobber_stale_revision_and_interrupted_write(self):
        self.store.save('保留', self.cfg)
        old = self.store.read('保留').revision
        self.store.copy('保留', '副本')
        for command in (lambda: self.store.save('保留', self.cfg),
                        lambda: self.store.rename('副本', '保留'),
                        lambda: self.store.copy('副本', '保留'),
                        lambda: self.store.export_file('副本', self.store.path('保留'))):
            with self.assertRaises(FileExistsError):
                command()
        self.cfg.click_interval_ms = 190
        with patch('os.fsync', side_effect=OSError('磁盘已满')), self.assertRaises(OSError):
            self.store.save('保留', self.cfg, expected=old)
        self.assertEqual(self.store.read('保留').revision, old)
        self.assertFalse(list(self.store.folder.glob('.profile-*')))
        self.store.save('保留', self.cfg, expected=old)
        with self.assertRaises(ValueError):
            self.store.delete('保留', expected=old)
        self.assertEqual(self.store.read('保留').config.click_interval_ms, 190)

    def test_reject_outside_paths_bad_names_and_changed_local_copy(self):
        for name in ('', '.', '../越界', 'a/b', 'a\\b', 'CON', 'AUX.txt', 'C:路径', '末尾.', '字'*49):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.path(name)
        self.store.save('原始', self.cfg)
        path = self.base / self.store.load('原始').templates[0]
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.store.load('原始')
        self.assertEqual(path.read_bytes(), b'changed')
        self.cfg.templates = [str(self.base / 'outside.png')]
        with self.assertRaises(ValueError):
            self.store.save('越界', self.cfg)
        self.assertEqual(self.store.names(), ['原始'])

    def test_bad_zip_paths_image_bytes_and_config(self):
        bad = self.base / 'bad.zip'
        for entry, extra in (('../逃逸.png', {}), ('C:/outside.png', {}),
                             ('templates/'+'0'*64+'/../恶意.png', {}),
                             ('templates/'+'0'*64+'/伪造.png', {}),
                             ('templates/'+'0'*64+'/图片.png', {'hotkey_stop': 'F8'}),
                             ('templates/'+'0'*64+'/损坏.png', {'foreground_only': 'false'})):
            with self.subTest(entry=entry):
                data = core.ClickerConfig(templates=[entry]).to_dict()
                data.update(extra)
                with zipfile.ZipFile(bad, 'w') as file:
                    file.comment = profiles._FORMAT
                    file.writestr('config.json', json.dumps(data))
                    file.writestr(entry, self.card.read_bytes())
                with self.assertRaises(ValueError):
                    self.store.import_file(bad, '不可用')
        self.assertFalse(self.store.names())
        self.assertFalse((self.base / '逃逸.png').exists())

    def test_network_names_and_alternate_streams_rejected_before_file_access(self):
        with patch.object(Path, 'is_symlink') as consult_disk:
            for source in ('//server/share/a.zip', 'C:/tmp/file.png:hidden.zip'):
                with self.subTest(source=source), self.assertRaises(ValueError):
                    self.store.import_file(source, '网络')
            consult_disk.assert_not_called()


class UI(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.enterContext(patch.object(ac, 'app_dir', return_value=self.base))
        self.enterContext(patch.object(ac.AutoClickerApp, '_setup_hotkeys'))
        self.backend = self.enterContext(patch.object(ac.winapi, 'WindowsBackend')).return_value
        self.engine = self.enterContext(patch.object(ac, 'Engine'))
        self.origin = self.enterContext(patch.object(ac.winapi, 'get_client_origin'))
        self.foreground = self.enterContext(patch.object(ac.winapi, 'is_foreground'))
        self.a = ac.AutoClickerApp(self.root)
        self.a._hotkey_monitor = Mock()
        self.a.ui.pending = False
        self.a.ui.ready = True
        self.store = profiles.ProfileStore(self.base)
        self.errors = []
        self.root.report_callback_exception = lambda *e: self.errors.append(e)
        self.addCleanup(self.clean)
        self.assertTrue(self.a._save_config_silent())
        self.cfg = core.ClickerConfig(hotkey_start='Ctrl+F6', hotkey_stop='F7', click_interval_ms=251,
                                      game_ui_mode='100', strategy={'limit': 8}, calibration_size=[1920,1080])
        self.store.save('主力', self.cfg)

    def clean(self):
        self.root.update_idletasks()
        for job in self.root.tk.call('after', 'info'):
            self.root.after_cancel(job)
        self.a.events.close()
        self.assertFalse(self.backend.mock_calls)
        self.assertFalse(self.errors)
        for mock in (self.engine, self.origin, self.foreground):
            mock.assert_not_called()

    def test_dialog_switch_backup_rearm_and_hotkeys(self):
        a = self.a
        a.var_click_interval.set('186')
        a.ui.reviewed = True
        dialog = profiles.open_dialog(a)
        dialog.withdraw()
        self.assertTrue(a._offline_dialog)
        self.assertEqual(dialog.selected, '主力')
        self.assertIn('1920 × 1080', dialog.details.get('1.0','end'))
        a._enqueue_hotkey('start')
        with patch.object(dialog, 'confirm', return_value=True), patch.object(a.ui, 'initialize') as init:
            dialog.load()
            init.assert_called_once()
        self.assertFalse(a._offline_dialog)
        self.assertTrue(a.ui.pending)
        self.assertFalse(a.ui.ready or a.ui.reviewed)
        self.assertIsNone(a._save_job)
        self.assertEqual(a.var_click_interval.get(), '251')
        self.assertEqual(a.game_ui_mode.get(), '100')
        self.assertEqual(a.strategy, {'limit': 8})
        self.assertEqual(a._saved_form, a._read_config_from_ui())
        a._hotkey_monitor.set_hotkeys.assert_called_once_with('Ctrl+F6','F7')
        a._drain_events()
        self.assertEqual(core.load_config_file(a.config_file), self.cfg)
        self.assertEqual(core.load_config_file(self.base / 'config.json.bak').click_interval_ms, 186)

    def test_failed_activation_restores_settings_and_hotkeys(self):
        a = self.a
        prior = a.config_file.read_bytes()
        old = a._read_config_from_ui()
        with patch.object(core, 'save_config_file', side_effect=PermissionError('只读')), \
                self.assertRaises(PermissionError):
            profiles.activate(a, self.store, '主力')
        self.assertEqual(a._hotkey_monitor.set_hotkeys.call_args_list,
                         [call('Ctrl+F6','F7'), call(old.hotkey_start, old.hotkey_stop)])
        self.assertEqual(a._read_config_from_ui(), old)
        self.assertEqual(a.config_file.read_bytes(), prior)
        self.assertIsNone(a._save_job)
        self.assertFalse(a.ui.pending)
        a._hotkey_monitor.set_hotkeys.side_effect = [ValueError('热键冲突'), None]
        with self.assertRaisesRegex(ValueError, '热键冲突'):
            profiles.activate(a, self.store, '主力')
        self.assertEqual(a._read_config_from_ui(), old)
        self.assertEqual(a.config_file.read_bytes(), prior)

    def test_conflicts_and_external_edits(self):
        a = self.a
        for obj, field in ((a, '_video_panel'), (a, '_screen_panel'), (a, '_capture_overlay'),
                           (a, '_bench_editing'), (a.ui, 'warming'), (a, '_countdown_job')):
            with patch.object(obj, field, True), self.assertRaises(ValueError):
                profiles.activate(a, self.store, '主力')
        a.config_file.write_bytes(b'{"click_interval_ms":222}')
        with self.assertRaisesRegex(ValueError, '程序外'):
            profiles.activate(a, self.store, '主力')
        self.assertEqual(a.config_file.read_bytes(), b'{"click_interval_ms":222}')

    def test_reopened_preset_picker_does_not_add_duplicate_cards(self):
        a = self.a
        stack_cards.apply(a, {'雪猎', '忍冬'}, False, False)
        self.store.save('叠层', profiles._current(a))
        with patch.object(a.ui, 'initialize'):
            profiles.activate(a, self.store, '叠层')
        self.assertEqual(set(stack_cards.current(a.template_paths)), {'雪猎', '忍冬'})
        stack_cards.apply(a, {'雪猎'}, False, False)
        self.assertEqual(len(a.template_paths), 2)
        self.assertEqual([a.template_names[i] for i in range(2) if a.template_enabled[i]], ['雪猎'])

    def test_manual_binding_keeps_its_own_switch_after_transfer(self):
        import prts_catalog, shop_import, shop_names, stack_picker
        a = self.a
        idx = next(i for i, r in enumerate(prts_catalog.entries()) if r['name'] == '逻各斯')
        image = Image.fromarray(shop_names.load()['录像_逻各斯'])
        shop_import.install(a, shop_import.Card(image, '逻各斯', 90, True), idx)
        a.template_names[0] = '主力'
        a.template_enabled[0] = True
        a.template_roles[0] = 'stack'
        a.template_min_funds[0] = 47
        self.store.save('手动', profiles._current(a))
        with patch.object(a.ui, 'initialize'):
            profiles.activate(a, self.store, '手动')
        picker = stack_picker.StackPicker(a)
        picker.withdraw()
        self.assertEqual(picker.manual, {'逻各斯'})
        self.assertEqual(picker.tiles['逻各斯'][-1]['text'], '自定')
        picker.toggle('逻各斯')
        self.assertNotIn('逻各斯', picker.chosen)
        picker.set_all(True)
        self.assertEqual(picker.chosen, set(stack_cards.NAMES) - {'逻各斯'})
        picker.set_all(False)
        picker.toggle('雪猎')
        picker.apply()
        stack_cards.apply(a, *picker.result)
        stack_cards.apply(a, set(), False, False)
        a._load_config()
        self.assertEqual(a.template_names, ['主力', '雪猎'])
        self.assertEqual(a.template_enabled, [True, False])
        self.assertEqual(a.template_roles, ['stack', 'stack'])
        self.assertEqual(a.template_min_funds, [47, 0])
        self.assertEqual(a.template_elite_sell, [False, True])
        a._remove_template_at(0)
        self.assertFalse(stack_cards.manual_names(a))
        stack_cards.apply(a, {'逻各斯'}, False, False)
        self.assertEqual(a.template_names, ['雪猎', '逻各斯'])

    def test_imported_operator_matches_after_transfer_to_new_directory(self):
        a = self.a
        rng = np.random.default_rng(1337)
        tile = rng.integers(0, 256, (180, 121), np.uint8)
        Image.fromarray(tile).save(self.base/'本体.png')
        Image.fromarray(tile[:50]).save(self.base/'文字.png')
        item = materials.prepare('测试干员', card=self.base/'文字.png', body=self.base/'本体.png', skin='初雪')
        materials.apply(a, [item])
        self.assertFalse(a.template_enabled[0])
        a.template_enabled[0] = True
        self.store.save('自定义', profiles._current(a))
        swapped = profiles._current(a)
        swapped.template_names = ['错误名称']
        self.store.save('错绑', swapped)
        previous = a.config_file.read_bytes()
        with self.assertRaisesRegex(ValueError, '不一致'):
            profiles.activate(a, self.store, '错绑')
        self.assertEqual(a.config_file.read_bytes(), previous)
        self.assertEqual(a.template_names, ['测试干员'])
        source = Path(a.template_bodies[0])
        exported = self.base / '转移.zip'
        self.store.export_file('自定义', exported)
        other = profiles.ProfileStore(Path(self.enterContext(TemporaryDirectory())))
        other.import_file(exported, '另一台电脑')
        cfg = other.load('另一台电脑')
        body = other.base / cfg.template_bodies[0]
        self.assertEqual(body.name, source.name)
        self.assertEqual(body.read_bytes(), source.read_bytes())
        self.assertEqual(Path(cfg.templates[0]).name, a.template_paths[0].name)
        source.unlink()
        with Image.open(body) as image:
            self.assertEqual(image.info['MaterialName'], '测试干员')
            self.assertEqual(image.info['MaterialSkin'], '初雪')
        absolute = profiles._map_files(cfg, lambda ref: str(other.base / ref))
        match = materials.library(front_library.load(), absolute).match(tile)
        self.assertIsNotNone(match)
        self.assertEqual(match.label, '测试干员 · 初雪')

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == '__main__':
    unittest.main()
