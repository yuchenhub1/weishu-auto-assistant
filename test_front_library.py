"""Offline checks for the packed index and reward decision rules."""
import unittest
from unittest.mock import Mock
import numpy as np
from test_reward import scene
import front_library as lib
import reward_bench as rb


class FrontRecognition(unittest.TestCase):
    def test_bundled_models(self):
        bank = lib.load()
        self.assertEqual(len(bank), 1012)
        self.assertEqual(len(set(bank.names)), 473)
        self.assertTrue(np.all(np.diff(bank.offset) >= 6))
        self.assertIsNone(bank.match(np.zeros((180,121), np.uint8)))
        self.assertTrue(any('乌云' in label for label in bank.labels))

    def test_game_aliases(self):
        bank = lib.load()
        group = lambda label: bank.groups[bank.labels.index(label)]
        self.assertEqual(group('盟约·辅助干员 · 默认'), group('预备干员-辅助(卫戍协议) · 默认'))
        self.assertEqual(group('Sharp · 默认'), group('Sharp(卫戍协议) · 默认'))
        self.assertNotEqual(group('暮落 · 默认'), group('暮落 · 结果'))

    def test_obscured_badge(self):
        old = scene([0])
        new = scene([0, 3])
        new[:50] = old[:50]
        before = rb.inspect(old)
        self.assertIsNone(rb.added(before,rb.inspect(new)))
        bank = Mock()
        for votes, expected in ((8,None),(9,3)):
            bank.match.return_value = lib.Match('同一干员', 11, votes, 1.)
            after = rb.inspect(new).recognize(bank)
            self.assertEqual(rb.added(before, after), expected)

    def test_identical_skin_vs_replacement(self):
        old = rb.inspect(scene([1]))
        new = rb.inspect(scene([1,3]))
        old.hits[1] = lib.Match('原干员', 2, 12, 1.)
        new.hits[1] = old.hits[1]
        new.bodies[1] = 255-new.bodies[1]
        self.assertEqual(rb.added(old,new), 3)
        new.hits[1] = lib.Match('换人', 3, 12, 1.)
        self.assertIsNone(rb.added(old,new))

    def test_effect_vs_another_candidate(self):
        old = rb.inspect(scene([1]))
        new = rb.inspect(scene([1,3]))
        new.empty = new.empty - {5}
        self.assertIsNone(rb.added(old,new))
        new.hits[3] = lib.Match('新增', 1, 15, 1.)
        self.assertEqual(rb.added(old,new), 3)
        new.weak_badges.add(5)
        self.assertIsNone(rb.added(old,new))
        new.weak_badges.clear()
        new.textured.add(5)
        self.assertIsNone(rb.added(old,new))

    def test_empty_bench(self):
        blank = scene([])
        a = rb.inspect(blank)
        self.assertFalse(rb.recognisable_baseline(a,a))
        blank[::7] = 245
        b = rb.inspect(blank)
        self.assertTrue(rb.recognisable_baseline(b,b))
        self.assertEqual(rb.added(b, rb.inspect(scene([0]))),0)
