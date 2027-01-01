"""Offline reward vetoes. No game connection, desktop capture or native input."""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import core
from test_transition217 import strip


def reveal(y=81, middle='zero', extra=False, solid=False, hue=48):
    shot = np.zeros((279, 1312, 3), np.uint8)
    color = cv2.cvtColor(np.uint8([[[hue, 140, 220]]]), cv2.COLOR_HSV2RGB)[0,0].tolist()
    for x in (760,979,1198) + ((542,) if extra else ()):
        if x == 979 and middle == 'absent':
            continue
        cv2.ellipse(shot, (x,y), (22,16), 0, 0, 360, (255,175,15), 4)
        if x == 979 and middle != 'zero':
            if middle == 'pointer':
                shot[y-12:y+12,978:989] = 245
            if middle == 'white':
                shot[y-12:y+12,967:991] = 245
            continue
        cv2.ellipse(shot, (x,y), (7,8), 0, 0, 360, color, -1 if solid else 3)
    return shot


class RewardVeto(unittest.TestCase):
    def test_rising_or_occluded_row_never_supplies_centres(self):
        for shot in (reveal(), reveal(42, hue=35), reveal(26, 'pointer'), reveal(81, 'pointer')):
            for scale in (2/3, 1, 10/9, 4/3):
                sample = cv2.resize(shot, None, fx=scale, fy=scale)
                with self.subTest(scale=scale):
                    self.assertFalse(core.find_reward_option_centers(sample))
                    self.assertTrue(core.glowing_reward(sample))
                    self.assertTrue(core.reward_pending(sample))

    def test_partial_or_conflicting_evidence(self):
        shifted = reveal()
        shifted[:,949:1009] = np.roll(shifted[:,949:1009], 12, axis=0)
        no_rim = reveal(26, 'pointer')
        no_rim[:,949:966] = 0
        for shot in (reveal(middle='absent'), reveal(middle='empty'), reveal(middle='white'),
                     reveal(extra=True), reveal(solid=True), reveal(hue=26), shifted, no_rim):
            self.assertFalse(core.reward_pending(shot))

    def test_occlusion_blocks_purchase_and_times_out_without_input(self):
        backend = Mock()
        backend.client_origin.return_value = (0,0)
        backend.client_size.return_value = (1920,1080)
        backend.cursor_pos.return_value = (50,50)
        backend.is_foreground.return_value = True
        region = (362,800,1312,279)
        cfg = core.ClickerConfig(target_window='mock', foreground_only=True,
            relative_to_window=True, region_left=362, region_top=800, region_width=1312,
            region_height=279, click_x=1801, click_y=727, reward_auto_sell=False)
        engine = core.Engine(cfg, backend)
        engine._stop_event.wait = Mock(return_value=False)
        shot = reveal(26, 'pointer')
        with patch('core.match_purchase') as match:
            self.assertFalse(engine._same_purchase(shot, shot, core.MatchResult(.99,200,120),
                                                   None, .85, 3, True))
            match.assert_not_called()
        # A lone strict frame between flashes cannot start selection.
        backend.grab.side_effect = [shot, strip(1080,77)] * 6
        with patch.object(engine, '_choose_reward') as choose:
            with self.assertRaisesRegex(core.RewardSaleInterrupted, '未连续确认'):
                engine._handle_reward_screen(cfg, shot, region, [])
            choose.assert_not_called()
        backend.click.assert_not_called()
        backend.key_tap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
