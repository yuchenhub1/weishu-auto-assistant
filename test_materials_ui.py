"""Offline import review. Use a temporary roster, synthetic PNGs and a hidden Tk root."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from PIL import Image

import materials
import materials_ui as ui


class ImportDialog(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.base = base
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.errors = []
        self.root.report_callback_exception = lambda *args: self.errors.append(args)
        rng = np.random.default_rng(9)
        self.card, self.body = base/'文字.png', base/'本体.png'
        for path in (self.card, self.body):
            Image.fromarray(rng.integers(0,256,(110,100,3),np.uint8)).save(path)
        font = ('Microsoft YaHei UI',10)
        self.app = app = SimpleNamespace(
            root=self.root, px=int, templates_dir=base/'templates', f_section=font, f_button=font,
            f_body=font, f_body_bold=font, f_small=font,
            _bench_editing=False, _capture_overlay=None, _hotkey_capture=None, _screen_panel=None,
            _closing=False, _cancel_countdown=Mock(), _is_busy_ui=Mock(return_value=False),
            _refresh_template_tree=Mock(), _ensure_template_lists=Mock(), _log=Mock(),
            _save_config_silent=Mock(return_value=True),
            template_paths=[self.card], template_bodies=[str(self.body)],
            template_names=['Test'],template_kind=['operator'],template_enabled=[True],
            template_auto_sell=[True], template_elite_sell=[False],template_min_funds=[12],
            template_roles=['stack'], template_use_coins=[True])
        app._template_name_full = lambda i:app.template_names[i]
        app._template_kind_at = lambda i:app.template_kind[i]
        app._is_template_enabled = lambda i:app.template_enabled[i]
        self.d = ui.open_dialog(app)
        self.d.withdraw()

    def tearDown(self):
        self.root.update_idletasks()
        self.assertFalse(self.errors)

    def preview(self, name='测试干员', card=True, body=True):
        d = self.d
        d.name.set(name)
        d.set_file('card',self.card if card else None)
        d.set_file('body',self.body if body else None)
        d.prepare()

    def pack(self, items):
        source = self.base/'素材.zip'
        with zipfile.ZipFile(source,'w') as z:
            z.writestr('materials.json',json.dumps(dict(version=1,items=items)))
            z.write(self.card,'card.png')
            z.write(self.body,'body.png')
        with patch.object(ui.filedialog,'askopenfilename',return_value=str(source)):
            self.d.pick_pack()
        until = time.monotonic()+5
        while self.d.busy and time.monotonic()<until:
            self.root.update()
            time.sleep(.01)
        self.assertFalse(self.d.busy)

    def test_single_preview_is_frozen_and_new_entry_is_off(self):
        self.preview()
        self.app._save_config_silent.assert_not_called()
        self.assertFalse(self.app.templates_dir.exists())
        self.assertIn('不能自动出售',self.d.identity['text'])
        self.assertTrue(self.d.tiles[1,'body'][0].photo)
        self.body.unlink()
        self.d.apply()
        self.assertEqual(self.app.template_names,['Test','测试干员'])
        self.assertEqual(self.app.template_enabled,[True,False])
        self.assertTrue(Path(self.app.template_bodies[1]).is_file())
        self.app._save_config_silent.assert_called_once()
        self.assertEqual(self.d.confirm['state'],'disabled')

    def test_replacing_body_requires_selection_and_consent(self):
        self.preview('test',card=False)
        d = self.d
        self.assertEqual(d.rows[0].target,ui.WAIT)
        self.assertEqual(d.confirm['state'],'disabled')
        d.target.current(1)
        d.choose_target()
        self.assertEqual(d.rows[0].target,0)
        self.assertEqual(d.images[1,'card'],self.card)
        with patch.object(ui.messagebox,'askokcancel',side_effect=[False,True]):
            d.apply()
            self.app._save_config_silent.assert_not_called()
            d.apply()
        self.assertEqual(self.app.template_paths,[self.card])
        self.assertTrue(self.body.exists())
        self.assertNotEqual(self.app.template_bodies[0],str(self.body))
        self.assertEqual(self.app.template_enabled,[False])
        self.assertEqual(self.app.template_roles,['none'])
        self.assertEqual(self.app.template_min_funds,[12])
        self.assertEqual(self.app.template_auto_sell,[False])
        self.assertEqual(self.app.template_use_coins,[False])

    def test_changes_invalidate_previous_preview(self):
        self.preview()
        self.d.name.set('另一个名字')
        self.d.apply()
        self.assertFalse(self.d.rows)
        self.preview(card=False)
        self.assertEqual(self.d.confirm['state'],'disabled')
        self.preview('Test',body=False)
        self.d.skin.set('新时装')
        self.d.prepare()
        self.assertIn('时装名',self.d.status.get('1.0','end'))
        self.app._save_config_silent.assert_not_called()

    def test_failed_commit_rolls_back_and_keeps_preview(self):
        self.preview()
        self.app._save_config_silent.return_value=False
        self.d.apply()
        self.assertIn('保存失败',self.d.status.get('1.0','end'))
        self.assertFalse(list(self.app.templates_dir.rglob('*.png')))
        self.assertEqual(self.app.template_names,['Test'])
        self.assertEqual(len(self.d.rows),1)
        self.app._save_config_silent.return_value=True
        self.d.apply()
        self.assertEqual(self.app.template_names,['Test','测试干员'])

    def test_same_names_new_profile_requires_fresh_selection(self):
        self.preview('Test',card=False)
        d=self.d
        d.target.current(d.target_ids.index(0))
        d.choose_target()
        new_path=self.base/'新方案卡面.png'
        new_path.write_bytes(self.card.read_bytes())
        self.app.template_paths[0]=new_path
        with patch.object(ui.messagebox,'askokcancel',return_value=True):
            d.apply()
        self.app._save_config_silent.assert_not_called()
        self.assertEqual(d.rows[0].target,ui.WAIT)
        self.assertEqual(d.images[1,'card'],new_path)
        self.assertIn('重新核对',d.status.get('1.0','end'))

    def test_pack_skip_and_no_stale_import_after_bad_zip(self):
        d = self.d
        d.switch('batch')
        another = self.base/'other.png'
        with Image.open(self.card) as im:
            im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(another)
        source=self.base/'离线包.zip'
        entries=[dict(name='Test',card='other.png'),dict(name='新增',card='card.png',body='body.png')]
        with zipfile.ZipFile(source,'w') as z:
            z.writestr('materials.json',json.dumps(dict(version=1,items=entries)))
            z.write(another,'other.png')
            z.write(self.card,'card.png')
            z.write(self.body,'body.png')
        d.present(materials.read_pack(source))
        self.assertEqual(d.confirm['state'],'disabled')
        d.target.current(d.target_ids.index(ui.SKIP))
        d.choose_target()
        d.apply()
        self.assertEqual(self.app.template_names,['Test','新增'])
        self.assertTrue(self.app.template_enabled[0])
        self.pack([dict(name='错误包',card='missing.png')])
        self.assertIn('不存在',d.status.get('1.0','end'))
        self.assertEqual(d.confirm['state'],'disabled')

    def test_pack_async_and_busy_guard(self):
        self.d.switch('batch')
        self.pack([dict(name='测试',card='card.png',body='body.png')])
        self.assertEqual(self.d.confirm['state'],'normal')
        self.app._is_busy_ui.return_value=True
        self.d.apply()
        self.app._save_config_silent.assert_not_called()
        self.d.close()
        self.assertFalse(self.app._bench_editing)
        self.assertIsNone(ui.open_dialog(self.app))

    def test_one_dialog_and_close_during_pack_check(self):
        d = self.d
        self.assertIs(ui.open_dialog(self.app),d)
        d.withdraw()
        d.switch('batch')
        with patch.object(ui.filedialog,'askopenfilename',return_value='test.zip'),patch.object(ui,'Thread'):
            d.pick_pack()
        job=d.poll_job
        d.close()
        self.assertNotIn(job,self.root.tk.call('after','info'))
        self.assertIsNone(self.app._materials_dialog)
        self.assertFalse(self.app._bench_editing)
        self.app._save_config_silent.assert_not_called()

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()

