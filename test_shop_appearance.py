"""Offline shop tests using only packaged name and alliance strips."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import core
import game_ui
import shop_names as names
import shop_slots


def row(strip, slot=3):
    image = np.zeros((279, 1312, 3), np.uint8)
    left = round(slot * 1312 / 6) + 7
    h, w = strip.shape[:2]
    image[143:143+h, left:left+w] = strip
    return image


class AppearanceChecks(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset, token)

    def test_recheck_uses_name_and_alliance_in_same_slot(self):
        for name in ('忍冬', '摆渡人'):
            key = '叠层_' + name
            video = row(names.load()['录像_' + name])
            base = row(names.load()[key])
            for mode, shot in (
                    ('bright', cv2.add(video, (194, 194, 194, 0))),
                    ('dark', cv2.subtract(video, (136, 136, 136, 0))),
                    ('smooth', cv2.GaussianBlur(video, (9, 9), 2.2)),
                    ('bold', cv2.dilate(base, np.ones((3, 3), np.uint8)))):
                with self.subTest(name=name, mode=mode):
                    tpl = core.TemplateImage(name, names.load()[key], shop_text=key)
                    hit = core.best_match(shot, [tpl])
                    self.assertGreaterEqual(hit.score, .85)
                    self.assertEqual(hit.center[0] * 6 // 1312, 3)
                    check = shop_slots.verify(shot, tpl, hit)
                    self.assertEqual(hit.center, check.center)
                    self.assertGreaterEqual(check.score, .85)
                    self.assertLess(shop_slots.verify(np.zeros_like(shot), tpl, hit).score, .85)

    def test_mismatched_strips_are_rejected(self):
        key = '录像_忍冬'
        correct = names.load()[key]
        other = names.load()['录像_摆渡人']
        for start, end in ((0, -40), (-35, None)):
            strip = correct.copy()
            strip[start:end] = other[start:end]
            blurred = cv2.GaussianBlur(row(strip), (9, 9), 2.2)
            self.assertLess(names.search(names.prepare(blurred), key)[0], .85)

    def test_clear_shop_keeps_original_winner_and_fallback_is_local(self):
        key = '录像_忍冬'
        text = names.load()[key]
        shot = row(text, 1)
        other = cv2.GaussianBlur(row(text, 4), (9, 9), 2.2)
        shot[:, 830:] = other[:, 830:]
        prepared = names.prepare(shot)
        with patch.object(names, '_recheck_text', wraps=names._recheck_text) as check:
            self.assertLess(names.search(prepared, key)[1], 440)
            check.assert_not_called()
            hit = names.search(prepared, key, 4)
            self.assertGreaterEqual(hit[0], .85)
            self.assertGreater(hit[1], 830)
            self.assertEqual(hit, names.search(prepared, key, 4))
            self.assertEqual(check.call_count, 1)
