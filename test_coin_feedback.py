"""Run with python -m unittest test_coin_feedback.
Optional recording regression: python test_coin_feedback.py path/to/original.mp4
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

from coin_feedback import _ASSETS, check, clicked


def fixture(name, trash):
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    for enabled, kind, x, y in ((name, "name", 18, 302), (trash, "trash", 1746, 852)):
        if not enabled:
            continue
        buf = np.fromfile(str(_ASSETS / (kind + ".png")), dtype=np.uint8)
        src = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        h, w = src.shape
        if kind == "name":
            rgb[y:y+h, x:x+w] = src[:, :, None]
        else:
            rgb[y:y+h, x:x+w, 0] = src
    return rgb


class CoinFeedbackTests(unittest.TestCase):
    def test_signals_independent(self):
        for name in (True, False):
            for trash in (True, False):
                rgb = fixture(name, trash)
                for size in ((1920, 1080), (1280, 720), (960, 540)):
                    self.assertEqual(check(cv2.resize(rgb, size)), (trash, name))

    def test_no_name_match_on_different_text(self):
        rgb = fixture(True, True)
        rgb[302:340, 18:144] = np.flip(rgb[302:340, 18:144], axis=1)
        self.assertEqual(check(rgb), (True, False))

    def test_only_red_trash(self):
        rgb = fixture(True, True)
        self.assertEqual(check(rgb[:, :, ::-1]), (False, True))

    def test_bad_inputs(self):
        for bad in [None, np.empty((480, 640, 3), np.uint8),
                    np.zeros((1080, 1920), np.uint8), np.zeros((0, 0, 3), np.uint8)]:
            self.assertEqual(check(bad), (False, False))
            self.assertEqual(clicked(bad), (False, False))

    def test_click_needs_red_x_button(self):
        rgb = fixture(True, False)
        self.assertEqual(clicked(rgb), (False, True))
        buf = np.fromfile(str(_ASSETS / "destroy.png"), dtype=np.uint8)
        button = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        h, w = button.shape[:2]
        for x, y in ((460, 295), (900, 473), (1361, 710)):
            shifted = rgb.copy()
            shifted[y:y+h, x:x+w] = button
            self.assertEqual(clicked(shifted), (True, True))
            self.assertEqual(clicked(cv2.resize(shifted, (1280, 720))), (True, True))
            shifted[:, :200] = 0
            self.assertEqual(clicked(shifted), (True, False))

    def test_drag_excludes_click(self):
        rgb = fixture(True, True)
        self.assertEqual(clicked(rgb), (False, True))
        buf = np.fromfile(str(_ASSETS / "destroy.png"), dtype=np.uint8)
        button = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        h, w = button.shape[:2]
        rgb[470:470+h, 900:900+w] = button
        self.assertEqual(clicked(rgb), (False, True))


def validate_recording(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open recording")
        for i, expected in [(0, (False, False)), (2031, (False, False)),
                            (2032, (False, True)), (2040, (True, True)),
                            (2196, (True, True)), (2250, (False, False)),
                            (4848, (True, True)), (8136, (True, True)),
                            (12960, (True, True)), (15882, (True, True))]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {i}")
            actual = check(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if actual != expected:
                raise AssertionError((i, expected, actual))
            if clicked(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) != (False, expected[1]):
                raise AssertionError(f"Unexpected click state on video frame {i}")
            print(i, actual)
    finally:
        cap.release()


if __name__ == "__main__":
    if len(sys.argv) == 2 and Path(sys.argv[1]).suffix.lower() == ".mp4":
        validate_recording(sys.argv[1])
    elif len(sys.argv) == 2 and Path(sys.argv[1]).suffix.lower() == ".png":
        data = np.fromfile(sys.argv[1], np.uint8)
        rgb = cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1]
        for w in (480, 640, 960, 1280, 1366, 1600, 1920, 2560):
            frame = cv2.resize(rgb, (w, round(w*9/16)), interpolation=cv2.INTER_AREA)
            if clicked(frame) != (True, True) or check(frame) != (False, True):
                raise AssertionError(f"Wrong single-click state at width {w}")
            print(w, clicked(frame))
    else:
        unittest.main()
