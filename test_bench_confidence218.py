"""The overlay must not infer a unit from a cursor-shaped detector box."""
from types import SimpleNamespace
import unittest
from screen_test import _bench_label


class BenchConfidenceTests(unittest.TestCase):
    def test_detector_alone_neither_authorizes_a_new_unit_nor_an_empty_slot(self):
        frame = SimpleNamespace(occupied={2,3}, empty={4}, hits={2:SimpleNamespace(label='忍冬 · 默认')})
        self.assertEqual(_bench_label(frame,7,.83),'待核')
        self.assertEqual(_bench_label(frame,7,None),'待核')
        self.assertEqual(_bench_label(frame,4,.96),'待核')
        self.assertEqual(_bench_label(frame,4,None),'空')
        self.assertEqual(_bench_label(frame,2,None),'忍冬')
        self.assertEqual(_bench_label(frame,3,None),'有干员')
