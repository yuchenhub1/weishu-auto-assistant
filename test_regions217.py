"""Offline calibration regressions. No screen capture or input backend."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import bench_editor
import game_ui
import regions


ASSETS = Path(__file__).parent / 'assets'
MODEL = ASSETS / 'regions_yolo.onnx'


def scene(percent=90):
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    k = percent / 90
    pitch = 218.6*k
    left = 363 if percent == 90 else 203
    for i in range(6):
        x = left + round(i*pitch)
        rgb[820:1070, x:x+round(pitch-11*k)] = 100
    def scale(x,y):
        return round(1920-(1920-x)*k), round(1080-(1080-y)*k)
    def fill(l,t,r,b,color):
        x,y = scale(l,t)
        u,v = scale(r,b)
        rgb[y:v,x:u] = color
    fill(1504,694,1698,760,(70,187,242))
    fill(1704,694,1898,760,(255,207,28))
    fill(1744,673,1868,708,(0,15,7))
    fill(1725,710,1767,750,(40,30,15))
    fill(1802,708,1819,760,(245,245,245))
    fill(1734,801,1856,840,(17,12,7))
    cv2.putText(rgb, '6', scale(1802,831), cv2.FONT_HERSHEY_SIMPLEX,
                .82*k, (255,199,0), 2, cv2.LINE_AA)
    return rgb


class RegionTests217(unittest.TestCase):
    def test_separated_button_and_short_amount(self):
        for pct in (90,100):
            rgb = scene(pct)
            cx,cy = (1810,821) if pct == 90 else (1798,792)
            predictions = {3: ((1700,669,1892,756), .96),
                           4: ((cx-15,cy-11,cx+15,cy+11), .95)}
            for width in (1280,1920,2560):
                with self.subTest(pct=pct,width=width), patch.object(regions,'predict',return_value=predictions):
                    frame = cv2.resize(rgb, (width,width*9//16))
                    boxes,scores = regions.detect(frame, MODEL)
                    ev = game_ui.detect(frame)
                    self.assertEqual(ev.percent, pct)
                    self.assertIsNotNone(boxes[0])
                    self.assertIsNone(scores[0])  # Gap geometry does not produce a model score.
                    self.assertAlmostEqual(boxes[0][2]-boxes[0][0], 6*ev.pitch, delta=2)
                    self.assertIsNotNone(boxes[3])
                    self.assertAlmostEqual(boxes[3][2]-boxes[3][0],194*pct/90*width/1920,delta=3)
                    self.assertIsNotNone(boxes[4])
                    x,y,r,b = boxes[4]
                    self.assertGreaterEqual(r-x, round(43*width/1920))
                    self.assertAlmostEqual((x+r)/2, cx*width/1920, delta=2)

    def test_freeze_disabled_and_badge(self):
        rgb = scene()
        for color in ((70,187,242),(156,156,156),(27,30,38)):
            rgb[694:760,1704:1898] = color
            rgb[672:692,1744:1868] = (255,207,28)
            self.assertIsNone(regions.locate_button(rgb,regions.REFERENCE[3]))
        self.assertIsNone(regions.locate_button(rgb,(1504,694,1698,760)))

    def test_glowing_money(self):
        rgb = np.full((80,200,3),(170,114,20),np.uint8)
        cv2.putText(rgb,'40',(84,49),cv2.FONT_HERSHEY_SIMPLEX,.82,(255,248,183),2,cv2.LINE_AA)
        self.assertEqual(regions.money_region(rgb,1,100,40),(78,27,122,53))
        rgb[:] = (240,180,20)
        self.assertIsNone(regions.money_region(rgb,1,100,40))

    def test_startup_models_reused_and_outputs_independent(self):
        rgb = np.zeros((1080,1920,3),np.uint8)
        regions._network.cache_clear()
        self.addCleanup(regions._network.cache_clear)
        with patch.object(cv2.dnn,'readNetFromONNX',wraps=cv2.dnn.readNetFromONNX) as load:
            for _ in range(2):
                self.assertEqual(regions.predict(rgb,MODEL),{})
                self.assertFalse(bench_editor.detect(rgb,ASSETS/'bench_yolo.onnx')[1])
            self.assertEqual(load.call_count,2)
            a = regions.onnx_forward(MODEL,rgb[:128,:384])
            b = regions.onnx_forward(MODEL,rgb[:128,:384])
            self.assertFalse(np.shares_memory(a,b))
            np.testing.assert_array_equal(a,b)


if __name__ == '__main__':
    unittest.main()
