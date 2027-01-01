"""Large calibrated reward strips must keep native coordinates."""
import unittest
import cv2
import numpy as np
import core
from test_transition217 import strip
from test_reward_glow218 import reveal


class OversizedPriceRow(unittest.TestCase):
    def test_native_centres(self):
        src = strip(1080, 77)
        reference = core.find_reward_option_centers(src)
        self.assertEqual(len(reference), 3)
        for factor in (1.5, 5/3, 2, 2.5):
            with self.subTest(factor=factor):
                im = cv2.resize(src, None, fx=factor, fy=factor)
                found = core.find_reward_option_centers(im)
                self.assertEqual(len(found), 3)
                for (x, y), (i, j) in zip(found, reference):
                    self.assertAlmostEqual(x/factor, i, delta=1.5)
                    self.assertAlmostEqual(y/factor, j, delta=1.5)

    def test_weak_frames_do_not_authorize_a_choice(self):
        for src in (reveal(81), reveal(42, hue=35), reveal(26, 'pointer')):
            for scale in (1.5, 5/3, 2):
                with self.subTest(scale=scale):
                    im = cv2.resize(src, None, fx=scale, fy=scale)
                    self.assertFalse(core.find_reward_option_centers(im))
                    self.assertTrue(core.reward_pending(im))

    def test_false_layouts(self):
        for src in (reveal(26, extra=True, hue=77), reveal(26, middle='absent', hue=77),
                    np.zeros((279, 1312, 3), np.uint8)):
            for factor in (1.5, 2.0):
                sample = cv2.resize(src, None, fx=factor, fy=factor)
                self.assertFalse(core.find_reward_option_centers(sample))


if __name__ == '__main__':
    unittest.main()

