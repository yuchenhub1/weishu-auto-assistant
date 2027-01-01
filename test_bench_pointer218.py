"""Verify rendered cursor rejection without an input backend or screen grabs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import bench_editor
from reward_bench import DEFAULT_BOXES
from shop_cursor import _TIP


class BenchPointer(unittest.TestCase):
    def setUp(self):
        self.image = np.full((1080, 1920, 3), (222, 183, 145), np.uint8)
        x, y, w, h = DEFAULT_BOXES[7]
        self.tile = self.image[y:y+h, x:x+w]
        self.tile[63:103, 38:76][_TIP > 0] = 255

    def filter(self):
        return bench_editor._pointer_on_floor(self.image, 1199.5, 669)

    def test_tip_on_bare_floor_is_not_an_operator(self):
        self.assertTrue(self.filter())
        self.tile[63:103, 38:76] = 170
        self.assertFalse(self.filter())

    def test_badge_body_or_feet_protect_a_detection(self):
        for x, y, w, h in ((10, 15, 24, 22), (28, 58, 13, 48), (31, 149, 10, 9)):
            with self.subTest(x=x, y=y):
                before = self.tile.copy()
                self.tile[y:y+h, x:x+w] = 35
                self.assertFalse(self.filter())
                self.tile[:] = before
        self.tile[147:165, 30:80:3] = 130
        self.assertFalse(self.filter())

    def test_pointer_removed_before_grid_alignment(self):
        # A false hit in the eighth cell would move the entire row five pixels.
        pred = np.full((5, 6, 40), -20., np.float32)
        pred[:, 3, 25] = (2., np.log(5/43), -12., 0., 0.)
        blank = np.full_like(pred, -20.)
        model = Path(__file__).parent / 'assets' / 'bench_yolo.onnx'
        with patch('regions.onnx_forward', side_effect=[pred, blank] * 2):
            boxes, hits = bench_editor.detect(self.image, model)
            self.assertFalse(hits)
            self.assertEqual(tuple(boxes), DEFAULT_BOXES)
            self.tile[15:39, 10:34] = 35
            _, hits = bench_editor.detect(self.image, model)
            self.assertEqual(set(hits), {7})


if __name__ == '__main__':
    unittest.main()
