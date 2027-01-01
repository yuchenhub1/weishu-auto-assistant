"""Regression checks for the supplemental gallery. No game access."""
import unittest
from pathlib import Path
import numpy as np
import front_library
from index_gameplay import items


class Gameplay(unittest.TestCase):
    def test_source_disjoint(self):
        entries=list(items())
        self.assertEqual(len(entries),34)
        self.assertEqual(len(set(x[3] for x in entries)),34)
        self.assertTrue(all(i<5400 or i>=8700 for _,_,i,_ in entries))
        self.assertEqual(len(set(x[1] for x in entries)),9)

    def test_index_alignment(self):
        lib=front_library.load()
        app=lib.gameplay
        self.assertEqual((app.sample_count,app.models),(34,9))
        self.assertEqual(app.des.shape,(2139,128))
        self.assertTrue(np.all((app.xy[:,1]>38)&(app.xy[:,1]<165)))
        self.assertEqual({lib.labels[i] for i in app.ids}, {x[1] for x in items()})

    def test_repeated_feature_is_not_an_operator(self):
        app=front_library.load().gameplay
        idx=np.zeros(30,dtype=int)
        self.assertIsNone(app.identify(app.xy[idx],app.des[idx]))

    def test_random_overlay(self):
        app=front_library.load().gameplay
        for seed in (222,340,581):
            sample=np.random.default_rng(seed).integers(0,255,(180,121),np.uint8)
            self.assertIsNone(app.identify(*front_library.features(sample)))

    def test_own_anchors(self):
        lib=front_library.load()
        app=lib.gameplay
        for label in set(app.ids):
            ids=np.flatnonzero(app.ids==label)
            hit=app.identify(app.xy[ids],app.des[ids])
            self.assertIsNotNone(hit)
            self.assertEqual((hit.id,hit.pose),(label,3))
