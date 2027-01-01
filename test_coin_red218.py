"""The red-sum shortcut must preserve even a button right at the mean threshold."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import coin_feedback as feedback


class DestroyBounds(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((540, 960, 3), np.uint8)
        self.template = feedback._destroy_template()
        self.mask = self.template > 100
        self.h, self.w = self.template.shape

    def detect_red(self, red):
        # Inject the already blurred red plane to place exact boundary cases.
        with patch.object(cv2, "GaussianBlur", return_value=red):
            return feedback._destroy_button(self.frame)

    def test_equality_at_every_border_must_still_match(self):
        red = np.zeros((324, 768), np.uint8)
        for x, y in ((0, 0), (768-self.w, 0), (0, 324-self.h),
                     (768-self.w, 324-self.h), (303, 79), (2, 278)):
            with self.subTest(x=x, y=y):
                red.fill(0)
                red[y:y+self.h, x:x+self.w][self.mask] = 80
                self.assertTrue(self.detect_red(red))

    def test_one_less_than_threshold_and_one_hot_pixel(self):
        red = np.zeros((324, 768), np.uint8)
        red[20:20+self.h, 43:43+self.w][self.mask] = 79
        red[0, -1] = 255
        self.assertFalse(self.detect_red(red))

    def test_high_red_alone_never_authorizes_a_click(self):
        red = np.full((324, 768), 230, np.uint8)
        self.assertFalse(self.detect_red(red))
        red.fill(0)
        red[54:56] = 255
        self.assertFalse(self.detect_red(red))

    def test_negative_contrast_and_bright_background_keep_the_reference_result(self):
        rng = np.random.default_rng(218)
        for _ in range(30):
            background = int(rng.integers(0, 140))
            red = np.full((324, 768), background, np.uint8)
            y = int(rng.integers(0, 325-self.h))
            x = int(rng.integers(0, 769-self.w))
            scale = rng.uniform(.45, 1.3)
            red[y:y+self.h, x:x+self.w] = (self.template * scale).astype(np.uint8)
            scores = cv2.matchTemplate(red, self.template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (i, j) = cv2.minMaxLoc(scores)
            mean = red[j:j+self.h, i:i+self.w][self.mask].mean()
            self.assertEqual(self.detect_red(red), bool(score >= .8 and mean >= 80.))
