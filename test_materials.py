"""仅使用临时文件、合成像素和内置图库，不访问游戏窗口或输入后端。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

import core
import front_library
import materials as mat
import reward_bench as bench


class App:
    def __init__(self, root):
        self.templates_dir = root / 'templates'
        self.config = root / 'config.json'
        self.busy = False
        self.refreshes = 0
        for key in mat._LISTS:
            setattr(self, key, [])

    def _template_name_full(self, i):
        return self.template_names[i] or self.template_paths[i].stem

    def _template_kind_at(self, i):
        return self.template_kind[i]

    def _ensure_template_lists(self):
        pass

    def _is_busy_ui(self):
        return self.busy

    def _refresh_template_tree(self):
        self.refreshes += 1

    def _save_config_silent(self):
        cfg = core.ClickerConfig(templates=list(map(str, self.template_paths)))
        for key in mat._LISTS[1:]:
            setattr(cfg, key, list(getattr(self, key)))
        core.save_config_file(self.config, cfg)
        return True


def noise(seed, shape):
    return np.random.default_rng(seed).integers(0, 255, size=shape, dtype=np.uint8)


def png(array, metadata=None):
    info = PngImagePlugin.PngInfo()
    for key, value in (metadata or {}).items():
        info.add_itxt(key, value)
    out = io.BytesIO()
    Image.fromarray(array).save(out, format='PNG', pnginfo=info)
    return out.getvalue()


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / '中文 目录'
        self.root.mkdir()
        self.app = App(self.root)
        self.name = '离线测试甲'
        self.card = self.root / '姓名与盟约.PNG'
        self.body = self.root / '新装.png'
        self.card_pixels = noise(1, (48, 125))
        self.body_pixels = noise(2, (100, 90))
        self.card.write_bytes(png(self.card_pixels, {'StackOperator': '雪猎'}))
        self.body.write_bytes(png(self.body_pixels, {'PRTS_front': '伪造预设'}))
        self.tile = np.full((180, 121), 185, np.uint8)
        self.tile[41:141, 15:105] = self.body_pixels
        self.tile[14:44, 8:36] = 25
        self.tile[15:40, 17:23] = 230

    def item(self):
        return mat.prepare(self.name, self.card, self.body, '时装甲')

    def install(self):
        item = self.item()
        self.assertEqual(mat.apply(self.app, [item]), [0])
        return core.load_config_file(self.app.config)

    def pack(self, entries=None, extra=(), manifest=None):
        p = self.root / '离线导入.zip'
        entry = {'name': self.name, 'skin': '时装甲', 'card': '卡/文字.png', 'body': '正面.png'}
        if manifest is None:
            manifest = json.dumps({'version': 1, 'items': entries if entries is not None else [entry]},
                                  ensure_ascii=False)
        with zipfile.ZipFile(p, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('materials.json', manifest)
            z.writestr('卡/文字.png', self.card.read_bytes())
            z.writestr('正面.png', self.body.read_bytes())
            for name, raw in extra:
                z.writestr(name, raw)
        return p

    def test_install_and_real_shop_body_matching(self):
        cfg = self.install()
        self.assertEqual(cfg.enabled_template_indices(), [])
        self.assertEqual(cfg.template_roles, ['none'])
        self.assertEqual(mat.roster(self.app), {0: self.name})
        self.assertEqual(cfg.template_kind, ['operator'])
        self.assertFalse(mat.known_name(self.name))
        self.assertTrue(mat.known_name('雪猎'))
        self.card.unlink()
        self.body.unlink()
        card = core.purchase_template(core.load_template(cfg.templates[0]))
        self.assertFalse(card.stack_name or card.shop_text)
        shop = np.zeros((130, 880, 3), np.uint8)
        shop[20:68, 240:365] = self.card_pixels[:, :, None]
        result = core.best_match(shop, [card])
        self.assertGreater(result.score, .99)
        self.assertEqual(result.center, (302, 44))
        body = core.load_body_template(cfg.template_bodies[0])
        self.assertIsNone(body.model_index)
        match = core.find_body_match(cv2.cvtColor(self.tile, cv2.COLOR_GRAY2RGB), body)
        self.assertGreaterEqual(match.inliers, 8)
        self.assertTrue(16 <= match.x < 108 and 36 <= match.y < 166)

    def test_bench_and_relocated_profile_use_only_active_materials(self):
        cfg = self.install()
        base = front_library.load()
        self.assertIs(mat.library(base, cfg), base)
        cfg.template_enabled[0] = True
        self.assertIsNone(mat.library(None, cfg))
        gallery = mat.library(base, cfg)
        self.assertIs(mat.library(base, cfg), gallery)
        self.assertIsNone(base.match(self.tile))
        for slot in (0, 5, 9):
            row = np.full((180, bench.WIDTH), 185, np.uint8)
            left = bench.DEFAULT_BOXES[slot][0] - bench.LEFT
            dest = row[:, left:left+121]
            dest[:] = self.tile[:, :dest.shape[1]]
            snap = bench.inspect(cv2.cvtColor(row, cv2.COLOR_GRAY2RGB)).recognize(gallery)
            self.assertEqual(snap.occupied, {slot})
            self.assertEqual(snap.hits[slot].label, self.name + ' · 时装甲')
            self.assertGreaterEqual(snap.hits[slot].votes, 12)
            self.assertEqual(snap.hits[slot].pose, 4)
        old = Path(cfg.template_bodies[0])
        moved = self.root / 'templates' / '方案' / '0123456789abcde01234' / old.name
        moved.parent.mkdir(parents=True)
        shutil.copyfile(old, moved)
        cfg.template_bodies[0] = str(moved)
        self.assertEqual(mat.library(base, cfg).match(self.tile), gallery.match(self.tile))
        cfg.template_kind[0] = 'equipment'
        self.assertIs(mat.library(base, cfg), base)

    def test_unknown_or_conflicting_identity_cannot_override_builtin(self):
        cfg = self.install()
        cfg.template_enabled[0] = True
        base = front_library.load()
        gallery = mat.library(base, cfg)
        self.assertIsNone(gallery.match(np.full_like(self.tile, 185)))
        other = front_library.Match('不同干员 · 默认', 21, 19, .1)
        with patch.object(base, 'match', return_value=other):
            self.assertIsNone(gallery.match(self.tile))
        with patch.object(base, 'match', side_effect=[None, [other]]):
            self.assertIsNone(gallery.match(self.tile))
        same_name = front_library.Match(self.name + ' · 旧时装', 23, 15, .1)
        with patch.object(base, 'match', side_effect=[None, [same_name]]):
            self.assertIsNone(gallery.match(self.tile))
        cfg.template_names[0] = '换绑'
        with self.assertRaisesRegex(ValueError, '姓名'):
            mat.library(base, cfg)
        cfg.template_names[0] = self.name
        Path(cfg.template_bodies[0]).write_bytes(png(noise(7, (100, 90))))
        with self.assertRaisesRegex(ValueError, '改变'):
            mat.library(base, cfg)

    def test_replace_card_or_skin_preserves_other_files_and_revokes_permissions(self):
        self.install()
        app = self.app
        first_card, first_body = app.template_paths[0], Path(app.template_bodies[0])
        old_card, old_body = first_card.read_bytes(), first_body.read_bytes()
        app.template_enabled[0] = app.template_auto_sell[0] = True
        app.template_use_coins[0] = app.template_elite_sell[0] = True
        app.template_roles[0] = 'economy'
        app.template_min_funds[0] = 42
        self.card.write_bytes(png(noise(4, (40, 90))))
        mat.apply(app, [mat.prepare(self.name, card=self.card)], [0])
        self.assertEqual(app.template_bodies, [str(first_body)])
        self.assertNotEqual(app.template_paths[0], first_card)
        second_card = app.template_paths[0]
        self.assertFalse(any(flags[0] for flags in (app.template_enabled, app.template_use_coins,
                                                    app.template_auto_sell, app.template_elite_sell)))
        self.assertEqual(app.template_roles, ['none'])
        self.assertEqual(app.template_min_funds, [42])
        mat.apply(app, [mat.prepare(self.name, body=self.body, skin='新时装')], [0])
        self.assertEqual(app.template_paths, [second_card])
        with Image.open(app.template_bodies[0]) as image:
            self.assertEqual(image.info['MaterialSkin'], '新时装')
        self.assertEqual(first_card.read_bytes(), old_card)
        self.assertEqual(first_body.read_bytes(), old_body)

    def test_target_validation_and_busy_state_do_not_mutate_roster(self):
        self.install()
        app = self.app
        original = app.config.read_bytes()
        for target in (None, False, -1, 1):
            with self.subTest(target=target), self.assertRaises(ValueError):
                mat.apply(app, [self.item()], [target])
        with self.assertRaises(ValueError):
            mat.apply(app, [mat.prepare('其他名字', self.card)], [0])
        with self.assertRaises(ValueError):
            mat.apply(app, [mat.prepare('只有一张图', self.card)])
        app.template_kind[0] = 'equipment'
        with self.assertRaises(ValueError):
            mat.apply(app, [self.item()], [0])
        app.busy = True
        with self.assertRaises(ValueError):
            mat.apply(app, [self.item()])
        self.assertEqual(app.config.read_bytes(), original)
        self.assertEqual(app.refreshes, 1)

    def test_atomic_batch_and_save_failure(self):
        self.install()
        app = self.app
        old = {key: list(getattr(app, key)) for key in mat._LISTS}
        files = set(app.templates_dir.rglob('*.png'))
        original = app.config.read_bytes()
        items = mat.read_pack(self.pack([
            {'name': self.name, 'card': '卡/文字.png'},
            {'name': '导入乙', 'card': '二.png', 'body': '正面.png'}
        ], [('二.png', png(noise(3, (55, 140))))]))
        with patch.object(app, '_save_config_silent', return_value=False), self.assertRaises(ValueError):
            mat.apply(app, items, [0, None])
        for key, values in old.items():
            self.assertEqual(getattr(app, key), values)
        self.assertEqual(set(app.templates_dir.rglob('*.png')), files)
        self.assertEqual(app.config.read_bytes(), original)
        self.assertEqual(mat.apply(app, items, [0, None]), [0, 1])
        self.assertEqual(app.template_names, [self.name, '导入乙'])
        self.assertEqual(app.template_enabled, [False, False])

    def test_pack_rejects_paths_links_and_permissions(self):
        self.assertEqual(mat.read_pack(self.pack()), [self.item()])
        link = zipfile.ZipInfo('link.png')
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for entry in ('../escape.png', 'dir/../escape.png', '/absolute.png', 'C:/escape.png',
                      r'..\escape.png', 'file.png:stream.png', 'run.exe', link):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                mat.read_pack(self.pack(extra=[(entry, b'content')]))
        for manifest in ('{', '{"version":1,"version":1,"items":[]}',
                         '{"version":true,"items":[{"name":"a","body":"正面.png"}]}',
                         '{"version":1,"items":[{"name":"甲","card":"卡/文字.png","sell":true}]}',
                         '{"version":1,"items":[{"name":"甲","body":"不存在.png"}]}'):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                mat.read_pack(self.pack(manifest=manifest))
        self.assertFalse((self.root.parent / 'escape.png').exists())
        self.assertFalse(self.app.templates_dir.exists())

    def test_invalid_png_and_names(self):
        for raw in (b'', b'fake', png(np.zeros((30, 50, 4), np.uint8)),
                    png(noise(9, (12, 12))), png(noise(9, (512, 600))),
                    self.card.read_bytes()[:-30], b'A' * (4 * 1024 * 1024 + 1)):
            self.card.write_bytes(raw)
            with self.assertRaises(ValueError):
                mat.prepare('样例', self.card)
        for name in ('', '未知', 'a/b', 'a\nb', '甲 · 乙', '名字' * 25):
            with self.subTest(name=name), self.assertRaises(ValueError):
                mat.prepare(name, body=self.body)
        with self.assertRaises(ValueError):
            mat.prepare('样例', self.body, self.body)
        with self.assertRaisesRegex(ValueError, '时装名'):
            mat.prepare('样例', card=self.body, skin='无对应本体')
        with self.assertRaises(ValueError):
            mat.prepare('样例', self.root / '缺失.png')
        self.body.write_bytes(png(np.tile(np.arange(90, dtype=np.uint8), (100, 1))))
        with self.assertRaises(ValueError):
            mat.prepare('样例', body=self.body)


if __name__ == '__main__':
    unittest.main()
