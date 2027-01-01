"""Use hidden Tk windows and local temporary files only. No desktop capture or input."""
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import core
import profiles
import stack_cards
import test_profiles as fixture


class HomeSettings(unittest.TestCase):
    setUp = fixture.UI.setUp
    clean = fixture.UI.clean

    def test_direct_transfer_keeps_pending_edits_and_self_contained_images(self):
        a = self.a
        destination = Path(self.enterContext(TemporaryDirectory())) / '我的设置.zip'
        stack_cards.apply(a, {'忍冬'}, True, False)
        a.template_enabled[0] = False
        a.template_min_funds[0] = 36
        coin = Path(__file__).parent/'assets/coin_templates/coin_1.png'
        self.assertEqual(a._add_template_paths([coin], kind='equipment'), 1)
        self.assertEqual(a._add_reward_exclude_paths([a.template_paths[1]], copy=False), 1)
        self.assertEqual(a._add_coin_template_paths([a.template_paths[1]], copy=False), 1)
        a.strategy.update(dict(limit=33, protected_slots=[2, 8]))
        a.var_click_interval.set('202')
        a.var_detect_interval.set('55')
        a.var_hit_clicks.set('3')
        a.var_verify_delay.set('42')
        a.var_offset_x.set('-9')
        a.var_hotkey_stop.set('F7')
        a.ui.show('home')
        before = self.store.names()
        def choose(**kwargs):
            self.assertTrue(a._offline_dialog)
            return str(destination)
        def button(index, label):
            widget = a.ui.settings_buttons[index]
            self.assertEqual(widget['text'], label)
            widget.invoke()
        with patch.object(profiles.filedialog, 'asksaveasfilename', side_effect=choose):
            button(2, '导出设置')
        self.assertFalse(a._offline_dialog)
        with zipfile.ZipFile(destination) as z:
            cfg = json.loads(z.read('config.json'))
            self.assertEqual(cfg['click_interval_ms'], 202)
            self.assertEqual(cfg['template_enabled'], [False, True])
            self.assertEqual(cfg['template_kind'], ['operator','equipment'])
            self.assertEqual(cfg['template_min_funds'][0],36)
            self.assertEqual(cfg['templates'][1],cfg['coin_templates'][0])
            self.assertEqual(cfg['templates'][1],cfg['reward_exclude_templates'][0])
            self.assertNotIn(str(self.base),str(cfg))
            self.assertEqual(len(z.namelist()), 4)
        for path in {*a.template_paths,Path(a.template_bodies[0])}:
            path.unlink()
        a.var_click_interval.set('333')
        a.ui.show('welcome')
        with patch.object(profiles.filedialog,'askopenfilename',side_effect=choose), \
                patch.object(a.ui,'initialize') as init:
            button(1, '导入设置')
            init.assert_called_once()
        destination.unlink()
        self.assertEqual(self.store.names(), before)
        self.assertFalse(a._offline_dialog)
        self.assertTrue(a.ui.pending)
        self.assertFalse(a.ui.ready)
        self.assertEqual(a.var_click_interval.get(),'202')
        self.assertEqual(a.var_hotkey_stop.get(),'F7')
        self.assertEqual(a.template_min_funds[0],36)
        self.assertEqual(a.template_kind,['operator','equipment'])
        self.assertEqual(a.template_enabled,[False,True])
        self.assertEqual(stack_cards.current(a.template_paths), {'忍冬':0})
        self.assertEqual(a.strategy['protected_slots'],[2,8])
        self.assertEqual(a.var_offset_x.get(),'-9')
        self.assertEqual(core.load_config_file(self.base/'config.json.bak').click_interval_ms,333)
        restored=core.load_config_file(a.config_file)
        self.assertEqual((restored.hit_clicks,restored.detect_interval_ms,restored.verify_delay_ms),(3,55,42))
        self.assertTrue((self.base/restored.template_bodies[0]).is_file())
        self.assertEqual((self.base/restored.coin_templates[0]).read_bytes(),coin.read_bytes())
        self.assertEqual(a._saved_form,a._read_config_from_ui())

    def test_cancel_invalid_archive_and_conflicts_never_apply(self):
        a = self.a
        old = a.config_file.read_bytes()
        f = self.base/'普通文件.zip'
        f.write_bytes(b'other data')
        with patch.object(profiles.filedialog,'askopenfilename',side_effect=['',str(f)]):
            self.assertFalse(profiles.import_settings(a))
            self.assertFalse(profiles.import_settings(a))
        with patch.object(profiles.filedialog,'asksaveasfilename',return_value=str(f)):
            self.assertFalse(profiles.export_settings(a))
        self.assertEqual(f.read_bytes(),b'other data')
        with patch.object(profiles.filedialog,'askopenfilename') as ask:
            for holder, flag in ((a, '_offline_dialog'),(a, '_screen_panel'),(a.ui, 'warming')):
                with patch.object(holder,flag,True):
                    self.assertFalse(profiles.import_settings(a))
            ask.assert_not_called()
        self.assertFalse(a._offline_dialog)
        self.assertEqual(a.config_file.read_bytes(),old)
        self.assertFalse(a.ui.pending)

    def test_wrong_prts_pair_is_rejected_without_leaving_new_files(self):
        stack_cards.apply(self.a, {'忍冬','摆渡人'}, True, False)
        old=self.a.config_file.read_bytes()
        changed=profiles._current(self.a)
        changed.template_bodies.reverse()
        path=self.base/'错位.zip'
        path.write_bytes(self.store.bundle(changed))
        with patch.object(profiles.filedialog,'askopenfilename',return_value=str(path)):
            self.assertFalse(profiles.import_settings(self.a))
        self.assertIn('本体',self.a.ui.message[1])
        self.assertFalse(list((self.base/'templates/方案').rglob('*.png')))
        self.assertEqual(self.a.config_file.read_bytes(),old)

    def test_overwrite_requires_consent_and_unchanged_archive(self):
        a=self.a
        dest=self.store.path('主力')
        other=self.store.bundle(core.ClickerConfig(click_interval_ms=310))
        original=dest.read_bytes()
        def changed(*args,**kwargs):
            dest.write_bytes(other)
            return True
        with patch.object(profiles.filedialog,'asksaveasfilename',return_value=str(dest)):
            with patch.object(profiles.messagebox,'askyesno',return_value=False):
                self.assertFalse(profiles.export_settings(a))
                self.assertEqual(dest.read_bytes(),original)
            with patch.object(profiles.messagebox,'askyesno',side_effect=changed):
                self.assertFalse(profiles.export_settings(a))
                self.assertEqual(dest.read_bytes(),other)
            with patch.object(profiles.messagebox,'askyesno',return_value=True):
                self.assertTrue(profiles.export_settings(a))
        self.assertEqual(self.store.open_file(dest).config.click_interval_ms, int(a.var_click_interval.get()))


class Integrity(unittest.TestCase):
    def test_invalid_numeric_settings_rejected_before_file_write(self):
        for field, value in [('hit_clicks',0),('threshold',1.5),('click_interval_ms',0),('detect_interval_ms',-1)]:
            cfg=core.ClickerConfig()
            setattr(cfg,field,value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                profiles._pack(cfg,{})

    def test_short_lock_can_clear_and_concurrent_edits_survive_retry(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        path=root/'config.json'
        tmp=root/'next'
        tmp.write_bytes(b'ours')
        path.write_bytes(b'previous')
        original=Path.replace
        for edited in (True,False):
            attempts=[]
            def replace(src,dst):
                attempts.append(dst)
                if len(attempts)==1:
                    if edited:
                        path.write_bytes(b'external')
                    error=PermissionError('file busy')
                    error.winerror=32
                    raise error
                return original(src,dst)
            path.write_bytes(b'previous')
            with patch.object(Path,'replace',replace),patch.object(core.time,'sleep'):
                if edited:
                    with self.assertRaises(OSError):
                        core._replace_config(tmp,path,b'previous')
                    self.assertEqual(path.read_bytes(),b'external')
                else:
                    core._replace_config(tmp,path,b'previous')
                    self.assertEqual(path.read_bytes(),b'ours')
                    self.assertEqual(len(attempts),2)


def tearDownModule():
    gc.collect()
