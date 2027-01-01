"""F10 isolated replay. No Tk interpreter, application startup, game or input backend."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import hashlib
import json
import tkinter as tk
import unittest
import zipfile

import cv2
from PIL import Image

import auto_clicker
import core
import materials as mat
import materials_ui as ui
from test_materials import noise, png


def setUpModule():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)


class Var:
    def set(self, value):
        self.value = value

    def get(self):
        return self.value


def restart(root):
    # Stand-ins only for widgets. Real load, form mapping, path conversion, snapshot and save.
    cls = auto_clicker.AutoClickerApp
    app = object.__new__(cls)
    app.config_file = root / 'config.json'
    app.templates_dir = root / 'templates'
    app.base_dir = root
    app._closing = False
    app.engine = None
    app.ui = Mock(message=None)
    app.fund_button = Mock()
    app.game_ui_mode = Var()
    app.bench_status = Var()
    for name in cls._apply_config.__code__.co_names:
        if name.startswith('var_'):
            setattr(app, name, Var())
    app._refresh_hotkey_labels = Mock()
    app._on_threshold_changed = Mock()
    app._set_ui_font_scale = lambda scale, persist: setattr(app, '_ui_font_scale', scale)
    app._load_config()
    if app._config_load_error:
        raise AssertionError(app._config_load_error)
    return app


def payload(seed):
    return png(noise(seed, (140, 128)), {'Comment': '素材测试'})


def snapshot(app):
    files = {p.relative_to(app.base_dir): hashlib.sha256(p.read_bytes()).digest()
             for p in app.base_dir.rglob('*') if p.is_file()}
    return {k: list(getattr(app, k)) for k in mat._LISTS}, files


class F10(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / '离线 测试'
        self.root.mkdir()
        self.app = restart(self.root)
        self.files = []
        for n in range(8):
            p = self.root / f'{n}.png'
            p.write_bytes(payload(n))
            self.files.append(p)

    def item(self, name='诗怀雅', card=0, body=1):
        return mat.prepare(name, None if card is None else self.files[card],
                           None if body is None else self.files[body], '外观' if body is not None else '')

    def pack(self, entries):
        p = self.root / '批量.zip'
        with zipfile.ZipFile(p, 'w') as archive:
            archive.writestr(zipfile.ZipInfo('materials.json'),
                             json.dumps(dict(version=1, items=entries)).encode())
            for f in self.files:
                archive.writestr(zipfile.ZipInfo(f.name), f.read_bytes())
        return p

    def install(self):
        app = self.app
        self.assertEqual(mat.apply(app, [self.item()]), [0])
        app.template_min_funds[0] = 33
        app.template_roles[0] = 'economy'
        for key in mat._LISTS[4:8]:
            getattr(app, key)[0] = True
        self.assertTrue(app._save_config_silent())

    def assertDisabled(self, app, index):
        cfg = app._read_config_from_ui()
        for indices in (cfg.enabled_template_indices, cfg.auto_sell_template_indices,
                        cfg.elite_sell_template_indices, cfg.use_coins_template_indices):
            self.assertNotIn(index, indices())
        self.assertEqual(cfg.template_roles[index], 'none')
        for key in mat._LISTS[4:8]:
            self.assertIs(getattr(cfg, key)[index], False)
        self.assertTrue(Path(cfg.templates[index]).is_file())
        if cfg.template_bodies[index]:
            self.assertTrue(Path(cfg.template_bodies[index]).is_file())

    def test_restart_mixed_batch(self):
        self.install()
        app = self.app
        oldpaths = (app.template_paths[0], Path(app.template_bodies[0]))
        prior = {p: p.read_bytes() for p in oldpaths}
        pack = self.pack([dict(name='新干员', card='2.png', body='3.png'),
                          dict(name='诗怀雅', body='4.png', skin='换装')])
        before = snapshot(app)
        items = mat.read_pack(pack)
        self.assertEqual(snapshot(app), before)
        for p in [pack, *self.files]:
            p.unlink()
        self.assertEqual(mat.apply(app, items, [None, 0]), [1, 0])
        self.assertEqual({p: p.read_bytes() for p in oldpaths}, prior)
        raw = core.load_config_file(app.config_file)
        self.assertFalse(any(Path(p).is_absolute() for p in raw.templates + raw.template_bodies))
        fresh = restart(self.root)
        self.assertEqual(snapshot(fresh), snapshot(app))
        self.assertEqual(fresh.template_names, ['诗怀雅', '新干员'])
        self.assertEqual(fresh.template_min_funds, [33, 0])
        self.assertEqual(fresh.template_paths[0], oldpaths[0])
        with Image.open(fresh.template_bodies[0]) as src:
            self.assertEqual(src.info['MaterialSkin'], '换装')
        for i in (0, 1):
            self.assertDisabled(fresh, i)

    def test_same_name_different_slots(self):
        app = self.app
        mat.apply(app, [self.item(), self.item('装备', 2, 3), self.item('旧名', 4, 5)])
        app.template_names[:] = ['诗怀雅'] * 3
        app.template_kind[1] = 'equipment'
        app.template_roles[:] = ['economy', 'none', 'stack']
        for key in mat._LISTS[4:8]:
            getattr(app, key)[:] = [True] * 3
        self.assertTrue(app._save_config_silent())
        item = self.item(card=6, body=7)
        row, = ui.review([item], mat.roster(app))
        self.assertEqual((row.matches, row.target), ((0, 2), ui.WAIT))
        before = snapshot(app)
        for target in (None, 1, False, -1, 4):
            with self.assertRaises(ValueError):
                mat.apply(app, [item], [target])
            self.assertEqual(snapshot(app), before)
        self.assertEqual(mat.apply(app, [item], [2]), [2])
        fresh = restart(self.root)
        for name, values in before[0].items():
            self.assertEqual(getattr(fresh, name)[:2], values[:2])
        self.assertDisabled(fresh, 2)

    def test_preview_changed_path_or_cancel(self):
        self.install()
        app = self.app
        dlg = object.__new__(ui.Dialog)
        dlg.app = app
        dlg.closed = dlg.busy = dlg.saving = False
        dlg.say, dlg.refresh, dlg.instructions = Mock(), Mock(), Mock()
        dlg.present([self.item(body=3, card=None)])
        dlg.rows[0].target = 0
        before = snapshot(app)
        with patch.object(ui.messagebox, 'askokcancel', return_value=False):
            dlg.apply()
        self.assertEqual(snapshot(app), before)
        app.template_paths[0] = self.files[4]
        before = snapshot(app)
        with patch.object(ui.messagebox, 'askokcancel', return_value=True):
            dlg.apply()
        self.assertEqual(snapshot(app), before)
        self.assertEqual(dlg.rows[0].target, ui.WAIT)

    def test_external_config_change(self):
        self.install()
        app = self.app
        app.config_file.write_bytes(app.config_file.read_bytes() + b'\n')
        before = snapshot(app)
        with self.assertRaisesRegex(ValueError, '保存失败'):
            mat.apply(app, [self.item('新增', 2, 3), self.item(card=4, body=5)], [None, 0])
        self.assertEqual(snapshot(app), before)

    def test_write_failure_fourth_image(self):
        self.install()
        before = snapshot(self.app)
        real = mat._write
        def fail(folder, kind, data, created):
            result = real(folder, kind, data, created)
            if len(created) == 4:
                raise OSError('故障注入')
            return result
        with patch.object(mat, '_write', side_effect=fail), self.assertRaisesRegex(OSError, '故障注入'):
            mat.apply(self.app, [self.item(card=2, body=3), self.item('新增', 4, 5)], [0, None])
        self.assertEqual(snapshot(self.app), before)

    def test_save_failure_short_lists(self):
        self.install()
        app = self.app
        app.template_enabled.clear()
        app.template_roles.clear()
        before = snapshot(app)
        with patch.object(core, 'save_config_file', side_effect=OSError('写盘失败')), self.assertRaises(ValueError):
            mat.apply(app, [self.item('新增', 2, 3)])
        self.assertEqual(snapshot(app), before)

    def test_cleanup_one_locked_png(self):
        self.install()
        app = self.app
        before, files = snapshot(app)
        real_unlink = Path.unlink
        locked = []
        def unlink(path, *args, **kwargs):
            if path.suffix == '.png' and not locked:
                locked.append(path)
                raise PermissionError('文件占用')
            return real_unlink(path, *args, **kwargs)
        with (patch.object(app, '_save_config_silent', return_value=False),
              patch.object(Path, 'unlink', unlink), self.assertRaises(OSError)):
            mat.apply(app, [self.item(card=2, body=3), self.item('新增', 4, 5)], [0, None])
        after, current = snapshot(app)
        self.assertEqual(before, after)
        self.assertEqual(set(current) - set(files), {locked[0].relative_to(self.root)})
        self.assertEqual({p: current[p] for p in files}, files)

    def test_notification_failure_after_commit(self):
        self.install()
        app = self.app
        app.ui.notice.side_effect = tk.TclError('widget destroyed')
        try:
            mat.apply(app, [self.item(card=2, body=3), self.item('新增', 4, 5)], [0, None])
        except tk.TclError:
            pass
        fresh = restart(self.root)
        self.assertEqual(fresh.template_names, ['诗怀雅', '新增'])
        for i in (0, 1):
            self.assertDisabled(fresh, i)
        self.assertEqual(snapshot(app), snapshot(fresh))

    def test_refresh_failure_preserves_files(self):
        self.app.ui.templates.side_effect = tk.TclError('widget destroyed')
        try:
            mat.apply(self.app, [self.item()])
        except tk.TclError:
            pass
        fresh = restart(self.root)
        self.assertDisabled(fresh, 0)
        self.assertEqual(snapshot(self.app), snapshot(fresh))

    def test_same_field_duplicates_and_manifest_permissions(self):
        bad = [[dict(name='Test', card='0.png'), dict(name='test', body='1.png')],
               [dict(name='甲', card='0.png'), dict(name='乙', card='0.png')],
               [dict(name='甲', body='1.png'), dict(name='乙', body='1.png')]]
        for key in ('enabled', 'auto_sell', 'elite_sell', 'use_coins', 'role'):
            bad.append([dict(name='甲', card='0.png', body='1.png', **{key: True})])
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                mat.read_pack(self.pack(rows))
        self.assertFalse(self.app.config_file.exists())
        self.assertFalse(self.app.templates_dir.exists())

    def test_cross_field_duplicate_pack(self):
        self.files[2].write_bytes(png(noise(1, (140, 128)), {'Comment': '仅元数据不同'}))
        pack = self.pack([dict(name='甲', card='0.png', body='1.png'),
                          dict(name='乙', card='2.png', body='3.png')])
        with self.assertRaisesRegex(ValueError, '重复'):
            mat.read_pack(pack)

    def test_cross_field_duplicate_apply(self):
        before = snapshot(self.app)
        with self.assertRaisesRegex(ValueError, '重复'):
            mat.apply(self.app, [self.item(), self.item('新增', 1, 2)])
        self.assertEqual(snapshot(self.app), before)

    def test_partial_card_reuses_body(self):
        self.install()
        before = snapshot(self.app)
        with self.assertRaisesRegex(ValueError, '同一张'):
            mat.apply(self.app, [self.item(card=1, body=None)], [0])
        self.assertEqual(snapshot(self.app), before)

    def test_partial_body_reuses_card(self):
        self.install()
        before = snapshot(self.app)
        with self.assertRaisesRegex(ValueError, '同一张'):
            mat.apply(self.app, [self.item(card=None, body=0)], [0])
        self.assertEqual(snapshot(self.app), before)

    def test_legacy_without_body_or_with_jpeg(self):
        self.install()
        app = self.app
        app.template_bodies[0] = ''
        self.assertEqual(mat.apply(app, [self.item(card=3, body=None)], [0]), [0])
        self.assertEqual(restart(self.root).template_bodies, [''])
        path = self.root / '旧卡.jpg'
        Image.fromarray(noise(12, (30, 170))).save(path)
        app.template_paths[0] = path
        self.assertEqual(mat.apply(app, [self.item(card=None, body=5)], [0]), [0])
        self.assertEqual(restart(self.root).template_paths, [path])

    def test_missing_retained_body(self):
        self.install()
        Path(self.app.template_bodies[0]).unlink()
        before = snapshot(self.app)
        with self.assertRaises(ValueError):
            mat.apply(self.app, [self.item('新增', 3, 4), self.item(card=2, body=None)], [None, 0])
        self.assertEqual(snapshot(self.app), before)

    def test_unreadable_retained_card(self):
        self.install()
        self.app.template_paths[0].write_bytes(b'broken')
        before = snapshot(self.app)
        with self.assertRaises(ValueError):
            mat.apply(self.app, [self.item(card=None, body=2)], [0])
        self.assertEqual(snapshot(self.app), before)

    def test_changed_retained_body(self):
        self.install()
        Path(self.app.template_bodies[0]).write_bytes(payload(5))
        before = snapshot(self.app)
        with self.assertRaises(ValueError):
            mat.apply(self.app, [self.item(card=2, body=None)], [0])
        self.assertEqual(snapshot(self.app), before)

    def test_renamed_retained_body(self):
        self.install()
        self.app.template_names[0] = '改名'
        before = snapshot(self.app)
        with self.assertRaises(ValueError):
            mat.apply(self.app, [self.item('改名', card=2, body=None)], [0])
        self.assertEqual(snapshot(self.app), before)

    def test_full_replacement_repairs_missing_files(self):
        self.install()
        self.app.template_paths[0].unlink()
        Path(self.app.template_bodies[0]).unlink()
        self.assertEqual(mat.apply(self.app, [self.item(card=2, body=3)], [0]), [0])
        self.assertDisabled(restart(self.root), 0)

    def test_legacy_unicode_same_name(self):
        self.install()
        app = self.app
        app.template_names[0] = 'Cafe\u0301'
        item = self.item('Café', 3, 4)
        row, = ui.review([item], mat.roster(app))
        self.assertEqual((row.matches, row.target), ((0,), ui.WAIT))
        with self.assertRaises(ValueError):
            mat.apply(app, [item], [None])
        self.assertEqual(mat.apply(app, [item], [0]), [0])
        fresh = restart(self.root)
        self.assertDisabled(fresh, 0)
        self.assertEqual(fresh.template_names, ['Cafe\u0301'])
        fresh.template_enabled[0] = True
        class Base:
            names = views = gameplay = ()
            def __len__(self):
                return 0
        gallery = mat.library(Base(), fresh._read_config_from_ui())
        self.assertEqual(gallery.refs[0].label, 'Café · 外观')


if __name__ == '__main__':
    unittest.main()
