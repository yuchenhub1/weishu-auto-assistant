"""Regional width head regression. Neither ONNX training tools nor video required."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import calibrate_bench_width
import regions


class BenchWidth(unittest.TestCase):
    def test_weighted_fit_is_contracting(self):
        solve = calibrate_bench_width.solve
        self.assertAlmostEqual(solve([(1., .25, 3.), (1., .75, 1.)]), .375)
        self.assertEqual(solve([(1., -1., 1.)]), 0.)
        self.assertEqual(solve([(1., 2., 1.)]), 1.)
        for invalid in [[], [(0., 1., 1.)], [(1., float('nan'), 1.)]]:
            with self.assertRaises(ValueError):
                solve(invalid)

    def test_crowded_bench_still_contains_first_slot(self):
        # Last-layer activation at cell (11,3) from a real cropped UI. The old
        # width head predicted x=324 and cut into the first slot at x=291.
        feature = np.float32([
            .38753, -.09214, .11148, -.14828, -.09936, -.08030, .41524, -.01516,
            -.17534, 1.61924, .41510, 6.79812, -.27008, 1.84327, -.01311, -.00197,
            .40159, -.22407, -.23944, -.16807, .15530, -.10625, -.10781, -.09400,
            -.17640, -.16640, -.04849, -.07993, 4.15576, 2.06107, -.24741, -.14466,
            -.10979, 1.70603, -.02549, .85788, 1.01957, .45848, -.14451, 6.29367,
            -.18929, -.09013, .02167, 3.81418, 1.80627, -.17874, -.10246, -.15126])
        model = Path(__file__).parent/'assets'/'regions_yolo.onnx'
        net = cv2.dnn.readNetFromONNX(np.fromfile(model, np.uint8))
        conv = [layer for name in net.getLayerNames()
                if (layer := net.getLayer(net.getLayerId(name))).type in ('Convolution', 'Conv2')][-1]
        if not conv.blobs:
            self.skipTest('OpenCV 5.x no longer exposes convolution weights in Layer.blobs')
        weights, bias = conv.blobs
        raw = weights[:, :, 0, 0] @ feature + bias.ravel()
        logits = np.full((1, 25, 8, 24), -20., np.float32)
        logits[0, 5:10, 3, 11] = raw[5:10]
        image = np.zeros((1080, 1920, 3), np.uint8)
        with patch('regions.onnx_forward', return_value=logits):
            boxes, scores = regions.detect(image, model)
        self.assertEqual(boxes[1], regions.REFERENCE[1])
        self.assertAlmostEqual(scores[1], .80114, places=4)
