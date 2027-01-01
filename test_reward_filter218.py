"""Boundary examples for the price-row prefilter. No template training or window."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import core
from test_reward_glow218 import reveal


def price_image(area=130, noise=0):
    image=np.zeros((279,1312,3),np.uint8)
    for x in (722,867,1012):
        # A 15x18 component, exactly on the original area threshold.
        image[16:34,x-3:x+4,1]=255
        image[16,x-7:x+8,1]=255
        image[33,x-3:x-3+134-area,:]=0
    for k in range(noise):
        image[3+(k//120)*3,3+(k%120)*4,1]=255
    return image


class RewardFilter(unittest.TestCase):
    def test_minimum_area_and_minimum_horizontal_position(self):
        for noise in [0,1,19,20,21,500,1500]:
            with self.subTest(noise=noise):
                shot=price_image(noise=noise)
                self.assertEqual(np.count_nonzero(shot),390+noise)
                self.assertEqual(core.find_reward_option_centers(shot),[(722,24),(867,24),(1012,24)])
                self.assertFalse(core.find_reward_option_centers(price_image(129,noise)))

    def test_a_fourth_aligned_blob_on_left_still_rejects_row(self):
        image=price_image(noise=128)
        image[16:34,301:316,1]=255
        self.assertFalse(core.find_reward_option_centers(image))

    def test_dark_or_unrelated_left_pixels_skip_component_search(self):
        for side in [0,1]:
            img=np.zeros((279,1312,3),np.uint8)
            if side:
                img[:116,:600,1]=255
            with patch.object(cv2,'connectedComponentsWithStats',side_effect=AssertionError('unexpected')):
                self.assertEqual(core.find_reward_option_centers(img),[])

    def test_glow_under_cutoff_can_still_veto_but_not_select(self):
        sample=reveal(81,'pointer')
        self.assertTrue(core.glowing_reward(sample))
        self.assertEqual(core.find_reward_option_centers(sample),[])

if __name__=='__main__':
    unittest.main()
