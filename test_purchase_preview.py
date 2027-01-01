"""Purchase thumbnails must represent the actual lookup, even with a renamed card."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import core
import shop_names
import stack_cards
from workspace_ui import purchase_preview


class PurchasePreviewTests(unittest.TestCase):
    def test_preset_shows_name_strip_instead_of_portrait(self):
        for name in stack_cards.NAMES:
            with self.subTest(name=name):
                src = stack_cards.ROOT / (name + '.png')
                preview, label = purchase_preview(src, 'stack', (400, 400))
                self.assertIn(name, label)
                self.assertIn('盟约', label)
                np.testing.assert_array_equal(np.asarray(preview),
                                              core.purchase_template(core.load_template(src)).rgb[:, :111])

    def test_economy_role_without_assuming_file_name(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'foo.png'
            Image.fromarray(shop_names.load()['原版_诗怀雅']).save(path)
            for role, key in [('economy','经济'), ('stack','叠层')]:
                preview, label = purchase_preview(path, role, (400,400))
                self.assertIn('诗怀雅', label)
                np.testing.assert_array_equal(np.asarray(preview),shop_names.load()[key+'_诗怀雅'][:, :111])

    def test_legacy_capture_warns_without_replacing_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / '商店_1798765432111122222.png'
            rgb = shop_names.load()['叠层_忍冬'][:65,:52]
            Image.fromarray(rgb).save(path)
            before = path.read_bytes()
            preview, label = purchase_preview(path,'none',(100,100))
            self.assertIn('头像',label)
            np.testing.assert_array_equal(np.asarray(preview),rgb)
            self.assertEqual(path.read_bytes(),before)
            renamed = path.with_name('自定义.png')
            path.rename(renamed)
            small,label = purchase_preview(renamed,'none',(75,54))
            self.assertIn('原图',label)
            self.assertLessEqual(small.height,54)
            renamed.write_bytes(b'broken')
            self.assertIsNone(purchase_preview(renamed,'none',(75,54))[0])
