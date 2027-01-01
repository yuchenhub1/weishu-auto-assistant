"""Regression tests for resized HUD glyphs and detector-independent crop handling."""
from pathlib import Path
import unittest

import cv2
import numpy as np
import core
import regions


class ScaleDigits(unittest.TestCase):
    def test_single_and_double_digits(self):
        folder = Path(__file__).parent / "assets" / "money_digits"
        templates = core.load_money_digit_templates(sorted(folder.glob("*.png")))
        for text in ("6", "21", "34", "88"):
            rgb = np.zeros((80,200,3), np.uint8)
            for index, ch in enumerate(text):
                tile = cv2.imdecode(np.fromfile(folder/(ch+".png"), np.uint8),0)
                width = 8 if ch == "1" else 14
                mask = cv2.resize(tile, (width,20), interpolation=cv2.INTER_AREA)
                x = 100-8*len(text)+16*index+(16-width)//2
                rgb[30:50,x:x+width] = mask[:,:,None]/255*np.float32([255,200,0])
            for width in (1280,1366,1536,1600,1920,2560,3200,3840):
                with self.subTest(text=text, width=width):
                    scale = width/1920
                    data = cv2.resize(rgb,None,fx=scale,fy=scale)
                    def grab(box):
                        x,y,w,h = box
                        return data[y:y+h,x:x+w]
                    box = tuple(round(v*scale) for v in (78,27,44,26))
                    chip = regions.money_chip(grab,box)
                    match = core.read_money_amount(chip,templates)
                    self.assertIsNotNone(match)
                    self.assertEqual(match[0],int(text))

    def test_no_digits(self):
        def blank(box):
            return np.zeros((box[3],box[2],3),np.uint8)
        self.assertIsNone(regions.money_chip(blank,(78,27,44,26)))
