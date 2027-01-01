"""Offline, generated six-card rows. No OS capture, hotkey or input calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest

import cv2
import numpy as np
from PIL import Image

import auto_clicker
import core
import game_ui
import model_picker
import prts_catalog
import shop_import
import shop_names
import stack_cards
from test_materials import App


def row(names=('忍冬', '锏', '摆渡人', '霜叶', '诗怀雅', '雪猎')):
    image = np.zeros((279, 1312, 3), np.uint8)
    for i, name in enumerate(names):
        x = round(i * 218.6)
        image[12:268, x:x+208] = 74
        # Deliberately bright portrait and price above the capture area.
        image[28:124, x+79:x+193] = [255, 65, 17]
        if name:
            ref = shop_names.load()['录像_'+name]
            h,w = ref.shape[:2]
            image[251-h:251, x+8:x+8+w] = ref
    return image


def model(name, skin='默认'):
    return next(i for i,r in enumerate(prts_catalog.entries())
                if r['name']==name and r['skin']==skin)


class ShopAdd(unittest.TestCase):
    def setUp(self):
        self.detector = self.enterContext(patch('shop_import.shop_yolo.detect', return_value=[.96]*6))

    def test_source_pixels_and_all_preset_names(self):
        for i in (0,6,12):
            names=(stack_cards.NAMES+('诗怀雅', '锏', '角峰'))[i:i+6]
            img = row(names)
            for name, card in zip(names, shop_import.cards(img), strict=True):
                self.assertEqual(card.name,name)
                self.assertEqual(card.preset,name in stack_cards.NAMES)
                ref=shop_names.load()['录像_'+name]
                np.testing.assert_array_equal(np.array(card.image)[:len(ref)],ref)
                self.assertEqual(card.image.height,len(ref)+(8 if name=='诗怀雅' else 0))

    def test_bottom_stroke_preserved_for_short_economy_reference(self):
        image=row()
        # Simulate two additional white rows below the alignment template.
        x=round(218.6*4)+8
        image[251:253,x+40:x+44]=220
        card=shop_import.cards(image)[4]
        self.assertEqual(card.name,'诗怀雅')
        self.assertEqual(card.image.height,87)
        np.testing.assert_array_equal(np.array(card.image),image[172:259,x:x+193])
        image[253:267,x+40:x+44]=220
        self.assertIsNone(shop_import.cards(image)[4].image)

    def test_ui_resolution_and_context_independent(self):
        token = game_ui.active.set((100,2560))
        self.addCleanup(game_ui.active.reset,token)
        for width,pct in [(1280,90),(1920,100),(3840,100)]:
            scale=width/1920*pct/90
            rgb=cv2.resize(row(),None,fx=scale,fy=scale)
            card=shop_import.cards(rgb,client_width=width)[1]
            self.assertEqual((card.name,card.percent),('锏',pct))
            self.assertAlmostEqual(card.image.width,193*scale,delta=1)
            self.assertAlmostEqual(card.image.height,128*scale,delta=1)
            self.assertGreater(cv2.minMaxLoc(cv2.matchTemplate(
                rgb,np.array(card.image),cv2.TM_CCOEFF_NORMED))[1],.999)
            self.assertEqual(game_ui.active.get(),(100,2560))
        self.assertFalse(shop_import.cards(rgb,client_width=width,mode='off')[1].preset)

    def test_unknown_glyphs_keep_literal_name_and_alliance(self):
        img = row()
        img[213:245,40:106]=img[213:245,40:106][:,::-1].copy()
        card = shop_import.cards(img)[0]
        self.assertIsNotNone(card.image)
        self.assertFalse(card.name)
        self.assertFalse(card.preset)
        self.assertGreaterEqual(card.image.height,108)
        self.assertGreater(cv2.minMaxLoc(cv2.matchTemplate(
            img[:,:218],np.array(card.image),cv2.TM_CCOEFF_NORMED))[1],.999)

    def test_invalid_scale_stationary_row_and_nonoperator(self):
        for bad in (None, np.zeros((240,500,3),np.uint8),
                    np.zeros_like(row()),row()[:,:,0],row().astype(np.float32)):
            with self.assertRaises(ValueError):
                shop_import.cards(bad)
        with self.assertRaisesRegex(ValueError,'固定'):
            shop_import.cards(row(),mode='100')
        with patch('game_ui.cards_rising',return_value=True):
            with self.assertRaisesRegex(ValueError,'停稳'):
                shop_import.cards(row())
        self.detector.return_value=[.49]*6
        self.assertTrue(all(c.image is None for c in shop_import.cards(row())))

    def test_missing_title_pact_or_icon_and_green_confirmation(self):
        image = row()
        for j,(a,b,x,z) in enumerate(((200,260,30,194),(135,205,0,194),(210,260,0,30))):
            start=round(j*218.6)+8
            image[a:b,start+x:start+z] = 30
        image[210:255,693:853]=[36,235,172]
        for card in shop_import.cards(image)[:4]:
            self.assertIsNone(card.image)
            self.assertTrue(card.reason)

    def test_ambiguous_same_slot_text_does_not_authorize(self):
        with patch('shop_names.search',return_value=(.98,8,143,193,108)):
            self.assertTrue(all('冲突' in c.reason for c in shop_import.cards(row())))


class BindModel(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.app=App(self.root)
        self.app._closing=False
        self.app._log=Mock()
        self.card=shop_import.Card(Image.fromarray(shop_names.load()['录像_忍冬']), '忍冬', 90, True)
        self.idx=model('忍冬')

    def test_confirmed_pair_transaction(self):
        shop_import.install(self.app,self.card,self.idx)
        cfg=core.load_config_file(self.app.config)
        self.assertEqual(cfg.template_names,['忍冬'])
        self.assertEqual(cfg.template_roles,['none'])
        self.assertEqual(cfg.template_enabled,[False])
        self.assertEqual(cfg.template_auto_sell,[False])
        self.assertEqual(cfg.template_elite_sell,[False])
        self.assertEqual(cfg.template_use_coins,[False])
        self.assertEqual(prts_catalog.model_index(cfg.template_bodies[0]),self.idx)
        with Image.open(cfg.templates[0]) as saved:
            np.testing.assert_array_equal(np.asarray(saved),np.asarray(self.card.image))
            self.assertEqual(saved.info['ShopOperator'],'忍冬')
        template=core.purchase_template(core.load_template(cfg.templates[0]))
        self.assertEqual(template.shop_text,'叠层_忍冬')
        self.assertGreater(core.match_purchase(row(),template).score,.85)
        before=self.app.config.read_bytes()
        with self.assertRaisesRegex(ValueError,'已有'):
            shop_import.install(self.app,self.card,self.idx)
        self.assertEqual(before,self.app.config.read_bytes())

    def test_manual_confirmation_preserves_literal_template(self):
        manual=shop_import.Card(self.card.image, '',100,False)
        shop_import.install(self.app,manual,self.idx)
        tpl=core.purchase_template(core.load_template(self.app.template_paths[0]))
        self.assertFalse(tpl.shop_text)
        np.testing.assert_array_equal(tpl.rgb,np.asarray(self.card.image))

    def test_manual_name_blocks_duplicate_before_changing_any_presets(self):
        a = self.app
        shop_import.install(a, self.card, self.idx)
        stack_cards.apply(a, {'雪猎'}, True, False)
        before = a.config.read_bytes()
        self.assertEqual(stack_cards.manual_names(a), {'忍冬'})
        with patch.object(stack_cards, 'install') as save, self.assertRaisesRegex(ValueError, '忍冬'):
            stack_cards.apply(a, {'忍冬', '逻各斯'}, False, False)
        save.assert_not_called()
        self.assertEqual(a.template_names, ['忍冬', '雪猎'])
        self.assertEqual(a.template_enabled, [False, True])
        self.assertEqual(a.config.read_bytes(), before)

    def test_rename_does_not_unbind_preset_or_shop_identity(self):
        a = self.app
        stack_cards.apply(a, {'忍冬'}, False, False)
        a.template_names[0] = '叠层主力'
        with self.assertRaisesRegex(ValueError, '已有忍冬'):
            shop_import.install(a, self.card, self.idx)
        self.assertFalse(stack_cards.manual_names(a))
        a.template_paths[0] = self.root / 'old.png'
        self.card.image.save(a.template_paths[0])
        self.assertEqual(stack_cards.manual_names(a), {'忍冬'})  # only the model still identifies it
        a.template_kind[0] = 'equipment'
        self.assertFalse(stack_cards.manual_names(a))

    def test_preset_save_failure_restores_enabled_and_sales(self):
        a = self.app
        stack_cards.apply(a, {'雪猎'}, True, True)
        before = a.config.read_bytes()
        with patch.object(a, '_save_config_silent', return_value=False), self.assertRaises(ValueError):
            stack_cards.apply(a, {'忍冬'}, False, False)
        self.assertEqual(a.template_names, ['雪猎'])
        self.assertEqual(a.template_enabled, [True])
        self.assertEqual(a.template_elite_sell, [True])
        self.assertEqual(a.template_use_coins, [True])
        self.assertEqual(a.config.read_bytes(), before)
        stack_cards.apply(a, {'忍冬'}, False, False)
        self.assertEqual(a.template_enabled, [False, True])

    def test_rebinding_checks_both_imported_and_preset_cards(self):
        shop_import.install(self.app,self.card,self.idx)
        wrong = prts_catalog.export_body(model('雪猎'),self.root)
        photo = self.root / 'custom.png'
        self.card.image.save(photo)
        for path in (self.app.template_paths[0], stack_cards.ROOT/'忍冬.png'):
            with self.assertRaisesRegex(ValueError,'不能绑定雪猎'):
                shop_import.check_body(path,wrong)
            self.assertEqual(shop_import.check_body(path,self.app.template_bodies[0]),'')
            self.assertEqual(shop_import.check_body(path,photo),'忍冬')

    def test_wrong_identity_invalid_choice_and_busy(self):
        for index in (-1,None,True,model('雪猎')):
            with self.assertRaises(ValueError):
                shop_import.install(self.app,self.card,index)
        self.app.busy=True
        shop_import.install(self.app,self.card,self.idx)
        self.assertFalse(self.app.templates_dir.exists())
        self.assertFalse(self.app.template_paths)

    def test_save_failure_leaves_no_entries(self):
        self.app._save_config_silent=Mock(return_value=False)
        with self.assertRaisesRegex(ValueError,'配置保存失败'):
            shop_import.install(self.app,self.card,self.idx)
        self.assertEqual(list(self.app.templates_dir.iterdir()),[])
        self.assertEqual(self.app.template_paths,[])
        self.assertEqual(self.app.template_bodies,[])
        self.assertEqual(self.app.template_names,[])
        self.assertEqual(self.app.refreshes,0)

    def test_model_picker_requires_confirmation_for_advisory_hint(self):
        picker=Mock(adding=True,required='',result=None,ids=[self.idx],entries=prts_catalog.entries())
        picker.list.curselection.return_value=(0,)
        with patch.object(model_picker.messagebox,'askokcancel',return_value=False) as confirm:
            model_picker.Picker.apply(picker)
            confirm.assert_called_once()
        picker.destroy.assert_not_called()
        self.assertIsNone(picker.result)
        picker.required='雪猎'
        model_picker.Picker.apply(picker)
        self.assertIsNone(picker.result)
        picker.required='忍冬'
        model_picker.Picker.apply(picker)
        self.assertEqual(picker.result,self.idx)

    def test_cancel_does_not_write_unnamed_enabled_template(self):
        a = Mock(_closing=False)
        a.var_target.get.return_value='fixture'
        a.var_region.get.return_value='362, 800, 1312, 279'
        a.var_relative.get.return_value=True
        a.game_ui_mode.get.return_value='auto'
        backend=a._view_backend.return_value
        backend.client_size.return_value=(1920,1080)
        backend.client_origin.return_value=(-50,25)
        backend.grab.return_value=row()
        with patch('model_picker.inspect_shop',return_value=None) as inspect, patch('shop_import.install') as save:
            auto_clicker.AutoClickerApp._read_shop(a)
            inspect.assert_called_once()
            backend.grab.assert_called_once_with((312,825,1312,279))
            save.assert_not_called()
            a._add_template_paths.assert_not_called()
            self.assertFalse(a._bench_editing)
            backend.is_foreground.side_effect=(True,False)
            auto_clicker.AutoClickerApp._read_shop(a)
            inspect.assert_called_once()
            save.assert_not_called()
            a.ui.error.assert_called_once()
            self.assertEqual(a._restore_after_capture.call_count,2)


if __name__ == '__main__':
    unittest.main()
