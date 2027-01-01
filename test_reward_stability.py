"""Offline reward strips and an in-memory input recorder."""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

import core
import reward_stability as stability


def strip(height=1080, cards=(1, 2, 3)):
    rgb = np.zeros((279, 1312, 3), np.uint8)
    for i, seed in enumerate(cards):
        x = 760 + 219*i
        rng = np.random.default_rng(seed)
        tiles = rng.integers(16, 230, (45, 40, 3), dtype=np.uint8)
        rgb[43:253, x-102:x+102] = cv2.resize(tiles, (204, 210))
        cv2.ellipse(rgb, (x, 26), (7, 8), 0, 0, 360, (0, 240, 130), 3)
    # An exact extra match to the left must never mask a valid option.
    rgb[43:, :210] = rgb[43:, 655:865]
    return cv2.resize(rgb, (round(1312*height/1080), round(279*height/1080)),
                      interpolation=cv2.INTER_AREA)


def crop(shot, i, portrait=False):
    x = 760 + 219*i
    image = shot[50:116, x+18:x+96] if portrait else shot[175:246, x-95:x+104]
    return core.TemplateImage(f"option{i}.png", image.copy())


def matched(shot, template):
    centers = core.find_reward_option_centers(shot)
    return [i for i, hit in enumerate(core.match_reward_options(shot, [template], centers))
            if hit.score >= .82]


class Recognition(unittest.TestCase):
    def test_same_template_appearing_twice_and_stronger_left_decoy(self):
        source = strip()
        for h in (720, 1080):
            image = strip(h, (1, 2, 1))
            for face in (True, False):
                with self.subTest(height=h, portrait=face):
                    self.assertEqual(matched(image, crop(source, 0, face)), [0, 2])
                    self.assertEqual(matched(image, crop(source, 1, face)), [1])
                    self.assertFalse(matched(image, crop(source, 2, face)))

    def test_shared_class_and_background_are_not_a_name(self):
        image = strip(cards=(1, 1, 1))
        for i, text in enumerate(("A", "B", "C")):
            x = 760 + i*219
            image[220:246, x-65:x+82] = 22
            cv2.putText(image, text, (x-60, 241), cv2.FONT_HERSHEY_SIMPLEX,
                        .73, (245, 245, 245), 2)
        self.assertEqual(matched(image, crop(image, 0)), [0])
        flat = core.TemplateImage("flat", np.full((71,199,3), (217,63,116), np.uint8))
        self.assertFalse(matched(image, flat))

    def test_missing_or_solid_zero_does_not_authorize_stability(self):
        shot = strip()
        row = core.find_reward_option_centers(shot)
        self.assertIsNone(stability.observe(shot, row[:2]))
        shot[23:30, 757:764] = (0,240,130)
        self.assertIsNone(stability.observe(shot, row))


class Choice(unittest.TestCase):
    def configure(self, h=1080, cards=(1,2,3), delay=800):
        self.shot = strip(h, cards)
        x, y = round(362*h/1080), round(800*h/1080)
        self.region = (x, y, self.shot.shape[1], self.shot.shape[0])
        self.cfg = core.ClickerConfig(target_window="fake", foreground_only=True,
            relative_to_window=True, click_x=1, click_y=1, region_left=x, region_top=y,
            region_width=self.region[2], region_height=self.region[3],
            reward_auto_sell=False, reward_confirm_delay_ms=delay)
        self.api = Mock()
        self.api.client_origin.return_value = (0,0)
        self.api.client_size.return_value = (round(h*16/9), h)
        self.api.cursor_pos.return_value = (320,180)
        self.api.is_foreground.return_value = True
        self.engine = core.Engine(self.cfg, self.api)
        self.elapsed = 0
        self.clicks = []
        self.at = lambda _: self.shot
        def pause(duration):
            self.elapsed += round(duration*1000)
            return self.engine._stop_event.is_set()
        self.engine._stop_event.wait = pause
        self.api.grab.side_effect = lambda _: (np.zeros_like(self.shot) if self.clicks
                                              else self.at(self.elapsed))
        self.api.click.side_effect = lambda x,y: self.clicks.append((x,y,self.elapsed))

    def choose(self, targets=(), exclusions=()):
        return self.engine._choose_reward(self.cfg, self.shot, self.region, targets,
                                          excluded_templates=exclusions)

    def test_stable_row_can_finish_at_400ms_and_exclusions_win(self):
        source = strip()
        for h in (720, 1080):
            self.configure(h, (1,1,3))
            self.assertTrue(self.choose([crop(source,0)], [crop(source,0)]))
            self.assertEqual(len(self.clicks), 2)
            x, y, ms = self.clicks[0]
            self.assertEqual(ms, 400)
            self.assertLess(abs(x-self.region[0]-1198*h/1080), 90*h/1080)
            self.assertTrue(self.region[1] < y < h)
            self.api.key_tap.assert_not_called()

    def test_third_portrait_priority_and_custom_delay(self):
        for h in (720, 1080):
            self.configure(h, delay=950)
            self.assertTrue(self.choose([crop(strip(), 2, True)]))
            self.assertEqual(self.clicks[0][2], 950)
            self.assertGreater(self.clicks[0][0]-self.region[0], 1100*h/1080)

    def test_three_excluded_or_offset_into_another_card_never_click(self):
        self.configure(720, (1,1,1))
        with self.assertRaises(core.RewardOptionsExcluded):
            self.choose(exclusions=[crop(strip(),0)])
        self.assertFalse(self.clicks)
        self.configure(1080)
        self.cfg.offset_x = 219
        with self.assertRaisesRegex(core.RewardSaleInterrupted, "偏移"):
            self.choose()
        self.assertFalse(self.clicks)

    def test_one_unstable_card_blocks_early_choice(self):
        self.configure()
        alternate = strip(cards=(1,5,3))
        self.at = lambda t: alternate if t in (280,560,800) else self.shot
        with self.assertRaisesRegex(core.RewardSaleInterrupted, "未连续稳定"):
            self.choose()
        self.assertEqual(self.elapsed, 800)
        self.assertFalse(self.clicks)

    def test_name_change_after_stability_stops_before_click(self):
        self.configure()
        changed = self.shot.copy()
        changed[220:246, 700:840] = 255
        self.api.grab.side_effect = [self.shot]*3 + [changed]
        with self.assertRaisesRegex(core.RewardSaleInterrupted, "卡面发生变化"):
            self.choose()
        self.assertFalse(self.clicks)

    def test_flash_resets_streak_then_waits_for_three_clear_frames(self):
        self.configure()
        flash = cv2.convertScaleAbs(self.shot, alpha=1.15, beta=35)
        self.at = lambda t: flash if t==280 else self.shot
        self.assertTrue(self.choose())
        self.assertEqual(self.clicks[0][2], 680)


if __name__ == "__main__":
    unittest.main()
