"""v2.12.0 offline shop-text checks. No game, window or input backend."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import game_ui
import shop_names as names


def scene(width=1313):
    shot = np.zeros((279, width, 3), np.uint8)
    labels = ('忍冬', '摆渡人', '逻各斯', '锏', '诗怀雅', '霜叶')
    for slot, label in enumerate(labels):
        strip = names.load()['录像_' + label]
        h, w = strip.shape[:2]
        x = round(slot*width/6) + 5 + slot % 3
        shot[255-h:255, x:x+w] = strip
    return shot, labels


class TextChecks218(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset, token)

    def test_compact_six_slots_against_full_width_opencv(self):
        for width in (1298, 1312, 1313, 1360):
            shot, labels = scene(width)
            compact = names.prepare(shot)
            direct = names.prepare(shot, single=True)
            for i, label in enumerate(labels):
                key = names.key_for(label, None, False)
                # Looking across the strip first computes all six full-width peaks.
                hit = names.search(direct, key)
                self.assertGreater(hit[0], .98)
                self.assertEqual(hit, names.search(compact, key))
                for j in range(6):
                    self.assertEqual(names.search(direct, key, j), names.search(compact, key, j))
                self.assertEqual(hit, names.search(names.prepare(shot, single=True), key, i))

    def test_aliases_share_hits_and_misses_only_within_one_frame(self):
        shot, _ = scene()
        p = names.prepare(shot)
        with patch.object(p, 'locate', wraps=p.locate) as locate:
            hit = names.search(p, '叠层_逻各斯')
            miss = names.search(p, '叠层_逻各斯', 0)
            count = locate.call_count
            self.assertGreater(hit[0], .98)
            self.assertLess(miss[0], .85)
            for role in ('经济', '叠层'):
                self.assertEqual(hit, names.search(p, role+'_逻各斯'))
                self.assertEqual(miss, names.search(p, role+'_逻各斯', 0))
            self.assertEqual(count, locate.call_count)
        self.assertNotEqual(names._canonical('叠层_诗怀雅'), names._canonical('经济_诗怀雅'))
        shot.fill(0)
        self.assertEqual(names.search(names.prepare(shot), '经济_逻各斯')[0], 0.)

    def test_locked_verification_does_not_follow_a_neighbour(self):
        shot, _ = scene()
        text = names.load()['录像_忍冬']
        h, w = text.shape[:2]
        shot[255-h:255, 226:226+w] = text
        key = '叠层_忍冬'
        shot[210:, :200] = 0
        self.assertGreater(names.search(names.prepare(shot), key)[0], .98)
        self.assertLess(names.search(names.prepare(shot, single=True), key, 0)[0], .85)

    def test_dark_clipping_and_occlusion_keep_reference_scores(self):
        shot, _ = scene()
        for drop in (90, 124, 130, 160, 225, 255):
            image = cv2.subtract(shot, (drop, drop, drop, 0))
            for name in ('忍冬', '摆渡人'):
                key = '叠层_' + name
                with patch.object(names, '_aligned', return_value=None):
                    expected = names.search(names.prepare(image, single=True), key)
                self.assertEqual(expected, names.search(names.prepare(image), key))
        shot[-75:] = 0
        self.assertLess(names.search(names.prepare(shot), '叠层_忍冬')[0], .85)

    def test_aligned_estimate_never_decides_a_flat_patch(self):
        a = names.variants('录像_忍冬')[0][0]
        self.assertIsNone(names._aligned(a, np.zeros_like(a)))
        rng = np.random.default_rng(218)
        for width in (79, 111):
            b = rng.integers(0, 256, size=a.shape, dtype=np.uint8)
            x, y = a[:, :width], b[:, :width]
            self.assertAlmostEqual(names._aligned(x, y),
                                   float(cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0]),
                                   delta=.0001)


if __name__ == '__main__':
    unittest.main()
