import unittest
from pathlib import Path
import numpy as np
import cv2
from shop_prices import price


class PriceTests(unittest.TestCase):
    def setUp(self):
        self.shop=np.zeros((279,1313,3),np.uint8)
        with np.load(Path(__file__).parent/'assets/shop_prices.npz') as z:
            for j,chip in enumerate(z['rgb']):
                x=106+219*j
                self.shop[7:47,x-25:x+25]=chip

    def test_all_prices_at_different_scales(self):
        for scale in (1.,2/3,4/3,2.):
            shot=cv2.resize(self.shop,None,fx=scale,fy=scale)
            for i in range(6):
                self.assertEqual(price(shot,(219*i+144)*scale),i)

    def test_obscured_and_invalid_are_not_free(self):
        self.shop[17:41]=0
        for i in range(6):
            self.assertIsNone(price(self.shop,106+219*i))
        for x in [-1,1313]:
            self.assertIsNone(price(self.shop,x))
        self.assertIsNone(price(None,12))
