"""拖动缩放复核。只使用内存画面和模拟窗口，不发出指针输入。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import core
from test_coin_feedback import fixture


class ZoomTarget(unittest.TestCase):
    def setUp(self):
        self.cfg = core.ClickerConfig(target_window="game", relative_to_window=True)
        self.backend = Mock(spec=["grab", "grab_shop", "client_size", "client_origin", "is_foreground"])
        self.backend.client_size.return_value = (1920, 1080)
        self.backend.client_origin.return_value = (-370, 64)
        self.backend.is_foreground.return_value = True
        self.frame = fixture(True, True)
        self.backend.grab.return_value = self.frame
        self.backend.grab_shop.return_value = self.frame
        self.engine = core.Engine(self.cfg, self.backend)
        self.engine._stop_event.wait = Mock(return_value=False)
        self.engine._log = Mock()
        self.body = core.BodyTemplate("sample", None, None, 107, 129)
        self.history = {}

    def adjust(self, frame=None, fast=True):
        width, height = self.backend.client_size.return_value
        x0, y0 = self.backend.client_origin.return_value
        return self.engine._adjust_coin_target_after_zoom(
            self.cfg, self.body, x0 + round(1322*width/1920), y0 + round(680*height/1080),
            fast=fast, drag_frame=self.frame if frame is None else frame, history=self.history)

    def test_real_features_follow_new_frame_and_scaled_origin(self):
        # Independent target texture and background. The second frame moves the
        # body after the search region has already been narrowed by the first.
        rng = np.random.default_rng(38)
        tile = np.zeros((132, 104), np.uint8)
        for x, y, r, level in rng.integers((4,4,2,35), (100,128,9,255), size=(165,4)):
            cv2.circle(tile, (int(x), int(y)), int(r), int(level), -1)
        kp, desc = cv2.SIFT_create().detectAndCompute(tile, None)
        self.body = core.BodyTemplate("sample", np.float32([p.pt for p in kp]), desc, 104, 132)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            self.backend.client_size.return_value = size
            sc = size[1] / 1080
            for x, y in [(1406, 865), (1391, 849)]:
                img = self.frame.copy()
                img[y-66:y+66, x-52:x+52] = tile[:,:,None]
                nx, ny = self.adjust(cv2.resize(img, size))
                self.assertAlmostEqual((nx+370) / sc, x, delta=3)
                self.assertAlmostEqual((ny-64) / sc, y-30, delta=3)
        self.backend.grab.assert_not_called()
        self.backend.grab_shop.assert_not_called()
        self.engine._stop_event.wait.assert_not_called()

    def test_frame_reuse_still_demands_a_new_match(self):
        with patch('core.find_body_match', return_value=core.BodyMatch(11,13,120,190)) as match:
            self.adjust()
            match.return_value = core.BodyMatch()
            with self.assertRaisesRegex(RuntimeError, "未在目标格确认"):
                self.adjust()
            widths = [c.args[0].shape[1] for c in match.call_args_list]
            self.assertLess(widths[1], widths[0])
            self.assertGreater(widths[2], widths[1])
            self.assertEqual(len(widths), 7)
            self.assertEqual(self.backend.grab_shop.call_count, 5)
            self.assertFalse(self.history)

    def test_neighboring_copy_cannot_be_used_after_expansion(self):
        def displaced(crop, *_):
            h, w = crop.shape[:2]
            return core.BodyMatch(23,25,w//2 + 98,h//2)
        with patch('core.find_body_match', side_effect=displaced):
            with self.assertRaisesRegex(RuntimeError, "未在目标格确认"):
                self.adjust(fast=False)
        self.assertEqual(self.backend.grab.call_count, 5)
        self.assertFalse(self.history)

    def test_four_point_homography_is_not_enough(self):
        self.cfg.sell_min_inliers = 4
        with patch('core.find_body_match', return_value=core.BodyMatch(4,4,103,168)):
            with self.assertRaisesRegex(RuntimeError, "未在目标格确认"):
                self.adjust()

    def test_zoom_animation_rechecks_fresh_frame(self):
        # First feature hit is still near the unzoomed position.
        with patch('core.find_body_match', side_effect=[
                core.BodyMatch(16,20,45,18), core.BodyMatch(17,23,158,230)]):
            nx, ny = self.adjust()
        self.assertAlmostEqual(nx+370, 1406, delta=1)
        self.assertAlmostEqual(ny-64, 862, delta=1)
        self.backend.grab_shop.assert_called_once()

    def test_retry_refuses_missing_drag_markers(self):
        self.backend.grab_shop.return_value = fixture(False, True)
        with patch('core.find_body_match', return_value=core.BodyMatch()) as match:
            with self.assertRaisesRegex(RuntimeError, "币名或销毁标志"):
                self.adjust()
            match.assert_called_once()

    def test_invalid_capture(self):
        for frame in (self.frame[:-1], self.frame[:,:,0], self.frame.astype(np.float32)):
            with self.assertRaisesRegex(RuntimeError, "截图不完整"):
                self.adjust(frame)

    def test_moving_window_during_match(self):
        def moved(*_):
            self.backend.client_origin.return_value = (0, 0)
            return core.BodyMatch(15,18,120,190)
        with patch('core.find_body_match', side_effect=moved):
            with self.assertRaisesRegex(RuntimeError, "窗口变化"):
                self.adjust()
        self.assertFalse(self.history)

    def test_stop_during_match(self):
        def stopped(*_):
            self.engine._stop_event.set()
            return core.BodyMatch(15,18,120,190)
        with patch('core.find_body_match', side_effect=stopped):
            with self.assertRaises(InterruptedError):
                self.adjust()
        self.assertFalse(self.history)
