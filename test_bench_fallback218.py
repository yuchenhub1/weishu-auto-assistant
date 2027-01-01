"""Independent ten-slot evidence for a missing bench region at 100% game UI."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2

import game_ui
import regions
from reward_bench import DEFAULT_BOXES
from test_regions217 import scene


MODEL = Path(__file__).parent / 'assets' / 'regions_yolo.onnx'


def detections(slots=(0, 2, 4), score=.92, shift=(0, 0)):
    result = {}
    for i in slots:
        x, y, w, h = DEFAULT_BOXES[i]
        result[i] = (x+w/2+shift[0], y+h/2+shift[1], score)
    return result


class BenchFallback(TestCase):
    def test_missing_100_recovered_in_board_coordinates(self):
        guesses = {2: (regions.REFERENCE[2], .90),
                   3: ((1700, 669, 1892, 756), .96),
                   4: ((1783, 781, 1813, 803), .95)}
        frame = scene(100)
        for w in (1280, 1920, 3840):
            h = w*9//16
            image = cv2.resize(frame, (w, h))
            with (self.subTest(w=w), patch('regions.predict', return_value=guesses),
                  patch('bench_editor.detect', return_value=([], detections())) as bench):
                found, scores = regions.detect(image, MODEL)
                self.assertEqual(found[1], regions.scale_rect(regions.REFERENCE[1], w, h))
                self.assertIsNone(scores[1])
                bench.assert_called_once()
                self.assertEqual(bench.call_args.args[0].shape, (1080, 1920, 3))

    def test_no_override_or_guesses_on_incomplete_capture(self):
        base = {2: (regions.REFERENCE[2], .90),
                3: ((1700, 669, 1892, 756), .96),
                4: ((1783, 781, 1813, 803), .95)}
        existing = {**base, 1: (regions.REFERENCE[1], .77)}
        for pct, guesses in [(100, existing), (90, {2: base[2], 3: base[3]}),
                             (100, {3: base[3], 4: base[4]}), (100, {2: base[2]})]:
            with (self.subTest(pct=pct, guesses=guesses),
                  patch('regions.predict', return_value=guesses),
                  patch('bench_editor.detect') as bench):
                img = scene(pct)
                found, scores = regions.detect(img, MODEL, evidence=game_ui.detect(img))
                bench.assert_not_called()
                if 1 in guesses:
                    self.assertEqual(found[1], regions.REFERENCE[1])
                    self.assertEqual(scores[1], .77)
                else:
                    self.assertIsNone(found[1])

    def test_geometry_must_be_strong_well_spaced_and_consistent(self):
        conflict = {**detections(), **detections((6,), shift=(0, 18))}
        for hits in [{}, detections((1, 8)), detections((2, 3, 4)),
                     detections(score=.84), detections(shift=(26, 0)),
                     detections(shift=(0, 19)), conflict]:
            with self.subTest(hits=hits), patch('bench_editor.detect', return_value=([], hits)):
                self.assertIsNone(regions._bench_from_slots(None, MODEL))
        shifted = detections(shift=(8, -9))
        with patch('bench_editor.detect', return_value=([], shifted)):
            self.assertEqual(regions._bench_from_slots(None, MODEL), (281, 580, 1511, 772))

    def test_short_or_missing_90_bench_uses_independent_slots(self):
        for affected in (None, (315, 589, 1469, 781), (311, 589, 1503, 781)):
            boxes = list(regions.REFERENCE)
            boxes[1] = affected
            scores = [.9]*5
            with self.subTest(box=affected), patch('bench_editor.detect', return_value=([], detections())):
                regions._check_short_rows(None, MODEL, 1920, 1080, boxes, scores, None, {})
            self.assertEqual(boxes, list(regions.REFERENCE))
            self.assertIsNone(scores[1])

    def test_conflicting_bench_or_gear_not_overwritten(self):
        for bad in ((200, 589, 1420, 781), (319, 660, 1450, 852), (280, 589, 1240, 781)):
            boxes = list(regions.REFERENCE)
            boxes[1] = bad
            with patch('bench_editor.detect', return_value=([], detections())):
                regions._check_short_rows(None, MODEL, 1920, 1080, boxes, [.9]*5, None, {})
            self.assertEqual(boxes[1], bad)

    def test_short_gear_requires_secondary_model_and_slot_agreement(self):
        clipped = (812, 542, 1372, 669)
        primary = ((812, 547, 1375, 671), .89)
        fallback = {2: ((780, 543, 1370, 677), .82)}
        for hits, backup, candidate, accepted in [
            (detections(), fallback, primary, True),
            (detections(), {}, primary, False),
            (detections(), {2: ((810, 543, 1370, 677), .82)}, primary, False),
            (detections(), fallback, ((833, 547, 1375, 671), .89), False),
            (detections((1, 2)), fallback, primary, False),
            (detections(), fallback, None, False),
        ]:
            boxes = list(regions.REFERENCE)
            boxes[2] = clipped
            scores = [.89]*5
            with patch('bench_editor.detect', return_value=([], hits)):
                regions._check_short_rows(None, MODEL, 1920, 1080, boxes, scores, candidate, backup)
            self.assertEqual(boxes[2], regions.REFERENCE[2] if accepted else clipped)
            self.assertEqual(scores[2], .82 if accepted else .89)
