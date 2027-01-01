"""720p card spacing under resampling. No screen or input access."""
import unittest
import cv2
import numpy as np

import game_ui


def scene(pct, left):
    source=np.zeros((1080,1920,3),np.uint8)
    step=218.6*pct/90
    for j in range(6):
        x=left+round(j*step)
        source[820:1070,x:x+round(step-11*pct/90)]=43
    source[:,:975][source[:,:975]>0]=100
    return cv2.resize(source,(1280,720),interpolation=cv2.INTER_AREA)


class UI720(unittest.TestCase):
    def test_weak_edges_both_scales(self):
        for pct,left in ((90,363),(100,245)):
            rgb=scene(pct,left)
            band=cv2.resize(rgb[573:688],(1920,172))
            scores=game_ui._fit_gaps(band,np.arange(145,449))[0]
            self.assertLess(max(scores.values()),.64)
            ev=game_ui.detect(rgb)
            self.assertEqual(ev.percent,pct)
            self.assertAlmostEqual(ev.left,left*2/3,delta=3)
            box=(round(left*2/3),530,round(6*ev.pitch),185)
            self.assertEqual(game_ui.resolve(rgb,'auto',box),(pct,1280))
            with self.assertRaisesRegex(RuntimeError,'固定'):
                game_ui.resolve(rgb,'100' if pct==90 else '90',box)
            with self.assertRaisesRegex(RuntimeError,'标定'):
                game_ui.resolve(rgb,'auto',(box[0]+65,*box[1:]))

    def test_missing_pair_and_competing_layouts(self):
        for pct,left in ((90,363),(100,245)):
            rgb=scene(pct,left)
            # Four visible gaps cannot confirm a weak fifth pair.
            x=round((left+5*218.6*pct/90)*2/3)
            rgb[:,x-22:x+20]=43
            self.assertIsNone(game_ui.detect(rgb).percent)
        mixed=np.maximum(scene(90,363),scene(100,284))
        self.assertIsNone(game_ui.detect(mixed).percent)
        self.assertIsNone(game_ui.detect(np.zeros_like(mixed)).percent)


if __name__ == '__main__':
    unittest.main()
