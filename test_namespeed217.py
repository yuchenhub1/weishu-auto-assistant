"""Shop text regression tests. Use only in-memory copies of the bundled strips."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import game_ui
import shop_names as names


class ShopNameSpeed(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset, token)
        self.shot = np.zeros((279, 1312, 3), np.uint8)

    def insert(self, key, j):
        text = names.load()[key]
        h, w = text.shape[:2]
        x = round(j * 1312/6) + 5
        self.shot[254-h:254, x:x+w] = text

    def test_shared_and_direct_agree(self):
        keys = [k for k in names.load() if not k.startswith('原版_')]
        for i in range(0, len(keys), 6):
            self.shot.fill(0)
            for j, key in enumerate(keys[i:i+6]):
                self.insert(key, j)
            shared = names.prepare(self.shot)
            direct = names.prepare(self.shot, single=True)
            np.testing.assert_array_equal(shared.area, self.shot[-171:].min(axis=2))
            for key in keys:
                self.assertEqual(names.search(shared, key), names.search(direct, key), key)

    def test_same_frame_reuses_video_and_new_frame_is_fresh(self):
        self.insert('录像_诗怀雅', 3)
        p = names.prepare(self.shot)
        with patch.object(p, 'coarse', wraps=p.coarse) as coarse:
            for key in ['经济_诗怀雅', '叠层_诗怀雅', '录像_诗怀雅']:
                scores = [names.search(p, key, j)[0] for j in range(6)]
                self.assertEqual(np.argmax(scores), 3)
                self.assertGreater(scores[3], .98)
            self.assertEqual(coarse.call_count, 3)
        self.shot.fill(0)
        for single in (False, True):
            blank = names.prepare(self.shot, single=single)
            self.assertEqual(names.search(blank, '经济_诗怀雅'), (0., 0, 0, 0, 0))

    def test_borderline_or_tied_coarse_peak_rechecked(self):
        key = '录像_忍冬'
        for a, b in ((.7301, 0.), (.9, .8999)):
            p = names.prepare(self.shot)
            fake = np.zeros((22, 401), np.float32)
            fake[3, 2:4] = a, b
            with patch.object(p, 'coarse', return_value=fake):
                self.assertEqual(p.locate(key, names.variants(key)[0][1]), [None]*6)


if __name__ == '__main__':
    unittest.main()
