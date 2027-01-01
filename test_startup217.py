"""Offline startup and folder layout checks. No executable is built or launched."""
from contextlib import chdir
from functools import lru_cache
from pathlib import Path
from queue import SimpleQueue
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import core
import startup_check as startup


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'


class FolderLayout(unittest.TestCase):
    def test_frozen_resources_and_writable_directory(self):
        import auto_clicker as app

        with TemporaryDirectory() as folder:
            program = Path(folder).resolve() / '卫戍自动倒转助手'
            internal = program / '_internal'
            for subdir in ('money_digits', 'coin_templates'):
                directory = internal / 'assets' / subdir
                directory.mkdir(parents=True)
                (directory / '1.png').touch()
            with patch.object(sys, 'frozen', True, create=True), \
                    patch.object(sys, 'executable', str(program / '卫戍自动倒转助手.exe')), \
                    patch.object(sys, '_MEIPASS', str(internal), create=True):
                self.assertEqual(app.app_dir(), program)
                self.assertEqual(app.resource_dir(), internal)
                for subdir, paths in (('money_digits', app.builtin_money_template_paths()),
                                      ('coin_templates', app.builtin_coin_template_paths())):
                    self.assertEqual(paths, [str(internal / 'assets' / subdir / '1.png')])

    def test_spec_uses_source_paths_and_separate_resources(self):
        # Substitute the build steps so this also works without PyInstaller.
        steps = {name: Mock() for name in ('Analysis', 'PYZ', 'EXE', 'COLLECT')}
        with TemporaryDirectory() as elsewhere, chdir(elsewhere):
            runpy.run_path(str(ROOT / 'folder.spec'), init_globals=dict(steps, SPECPATH=str(ROOT)))
        call = steps['Analysis'].call_args
        self.assertEqual(call.args[0], [str(ROOT / 'auto_clicker.py')])
        self.assertEqual(call.kwargs['datas'], [(str(ASSETS), 'assets')])
        analysis = steps['Analysis'].return_value
        exe = steps['EXE'].call_args
        self.assertEqual(exe.args, (steps['PYZ'].return_value, analysis.scripts, []))
        self.assertTrue(exe.kwargs['exclude_binaries'])
        self.assertFalse(exe.kwargs['console'])
        self.assertEqual(exe.kwargs['contents_directory'], '_internal')
        self.assertEqual(exe.kwargs['icon'], [str(ASSETS / 'icon.ico')])
        collect = steps['COLLECT'].call_args
        self.assertEqual(collect.args, (steps['EXE'].return_value, analysis.binaries, analysis.datas))
        self.assertEqual(collect.kwargs['name'], '卫戍自动倒转助手')
        self.assertEqual(exe.kwargs['name'], collect.kwargs['name'])


class StartupChecks(unittest.TestCase):
    def write_card(self, size):
        image = Image.new('RGB', (size, size), 'white')
        image.paste('black', (0, 0, size // 2, size))
        image.save(self.card)

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.card = self.folder / '临时卡片.png'
        self.write_card(8)
        self.cfg = core.ClickerConfig(templates=[str(self.card)])
        for fn in (startup._check_image, startup._check_items,
                   startup.live_preview._coins, startup.live_preview._money):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)

    def test_duplicate_roles_bodies_and_exclusions(self):
        cfg = self.cfg
        cfg.templates *= 2
        cfg.template_bodies = [str(self.card)] * 2
        cfg.reward_enabled = True
        cfg.reward_exclude_templates = [str(self.card), 'ignored.png']
        cfg.reward_exclude_enabled = [True, False]
        with patch.object(core, 'load_body_template') as body, \
                patch.object(core, 'load_template', wraps=core.load_template) as load, \
                patch.object(core, 'purchase_template') as purchase:
            for _ in range(2):
                self.assertIn('2 个', startup._check_roster(cfg))
            load.assert_called_once()
            body.assert_called_once()
            purchase.assert_called_once()
            self.assertFalse(purchase.call_args.args[1])
            cfg.template_roles = ['economy']
            startup._check_roster(cfg)
            self.assertTrue(purchase.call_args.args[1])
            self.assertEqual(purchase.call_count, 2)
            body.assert_called_once()

    def test_invalid_changed_missing_and_restored_files(self):
        startup._check_roster(self.cfg)
        self.card.write_bytes(b'invalid')
        for _ in range(2):
            with self.assertRaises(ValueError):
                startup._check_roster(self.cfg)
        self.card.unlink()
        with self.assertRaises(FileNotFoundError):
            startup._check_roster(self.cfg)
        self.cfg.template_enabled = [False]
        self.assertIsNone(startup._check_roster(self.cfg))
        self.cfg.template_enabled = [True]
        self.write_card(9)
        self.assertIn('1 个', startup._check_roster(self.cfg))

    def test_replacing_custom_coin_reloads_preview(self):
        self.cfg.coin_templates = [str(self.card)]
        self.assertIn('1 张金币', startup._check_previews(self.cfg, ASSETS))
        self.card.write_bytes(b'bad coin')
        with self.assertRaises(ValueError):
            startup._check_previews(self.cfg, ASSETS)
        self.write_card(16)
        startup._check_previews(self.cfg, ASSETS)
        loaded = startup.live_preview._coins(tuple(self.cfg.coin_templates))
        self.assertEqual(loaded[0].width, 16)

    def test_missing_index_and_body_reference_recover_on_first_retry(self):
        library = None

        @lru_cache(maxsize=1)
        def load():
            return library

        def check():
            events = SimpleQueue()
            startup.check(self.cfg, ASSETS, events)
            replies = []
            while not events.empty():
                replies.append(events.get_nowait())
            self.assertEqual(replies[-1], (None, 'done', ''))
            return replies

        def inspect_body(path):
            if not load():
                raise ValueError('缺少索引')

        self.cfg.template_bodies = [str(self.card)]
        with patch.object(startup.front_library, 'load', load), \
                patch.object(core, 'load_body_template', side_effect=inspect_body):
            self.assertEqual([i for i, state, _ in check() if state == 'error'], [3, 4])
            library = SimpleNamespace(names=['甲'], labels=['甲 · 默认'])
            self.assertEqual([i for i, state, _ in check() if state == 'ok'], list(range(5)))


if __name__ == '__main__':
    unittest.main()
