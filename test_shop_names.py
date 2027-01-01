"""Offline checks for shop strips and the separation from reward portraits."""
import unittest
import numpy as np
import core, shop_names, stack_cards


class ShopText(unittest.TestCase):
    def test_presets_and_second_capture(self):
        for n in stack_cards.NAMES:
            with self.subTest(name=n):
                original = core.load_template(stack_cards.ROOT / (n+'.png'))
                ref = core.purchase_template(original)
                self.assertTrue(ref.shop_text)
                for rgb in (ref.rgb, shop_names.load()['录像_'+n]):
                    shot = np.zeros((279,1312,3),np.uint8)
                    h,w = rgb.shape[:2]
                    shot[126:126+h,883:883+w] = rgb
                    hit = core.best_match(shot,[ref])
                    self.assertGreater(hit.score,.98)
                    self.assertEqual(hit.center[0]//219,4)
                    self.assertEqual(core.match_purchase(shot,ref).center,hit.center)
                self.assertFalse(original.shop_text)

    def test_portrait_only_will_not_buy(self):
        face = core.load_template(stack_cards.ROOT/'忍冬.png')
        shot = np.zeros((279,1312,3),np.uint8)
        shot[40:40+face.height,95:95+face.width] = face.rgb
        self.assertGreater(core.best_match(shot,[face]).score,.99)
        self.assertLess(core.best_match(shot,[core.purchase_template(face)]).score,.85)

    def test_legacy_and_custom(self):
        old = core.TemplateImage('old',shop_names.load()['原版_诗怀雅'])
        for econ, key in ((True,'经济_诗怀雅'),(False,'叠层_诗怀雅')):
            ref = core.purchase_template(old,econ)
            self.assertEqual(ref.shop_text,key)
            shot = np.zeros((279,1312,3),np.uint8)
            shot[165:165+ref.height,5:5+ref.width] = ref.rgb
            self.assertGreater(core.match_purchase(shot,ref).score,.98)
        custom = core.TemplateImage('custom',old.rgb.copy())
        custom.rgb[0,0] = 0
        self.assertIs(core.purchase_template(custom),custom)

    def test_other_name_with_identical_pacts(self):
        ref = core.purchase_template(core.load_template(stack_cards.ROOT/'忍冬.png'))
        shot = np.zeros((279,1312,3),np.uint8)
        crop = ref.rgb.copy()
        crop[-35:,28:111] = shop_names.load()['叠层_哈洛德'][-35:,28:111]
        shot[140:140+ref.height,8:8+ref.width] = crop
        self.assertLess(core.match_purchase(shot,ref).score,.85)
