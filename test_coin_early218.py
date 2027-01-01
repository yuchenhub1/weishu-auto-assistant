"""Economy-only early candidate checks with in-memory captures."""
import unittest
from unittest.mock import Mock

import numpy as np

import coin_passive
import test_last_coin
from test_coin_vision import builtins


class QuickCoin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs=builtins()

    def setUp(self):
        self.blank=np.full((127,586,3),(202,185,171),np.uint8)
        self.one=self.blank.copy()
        self.one[38:94,28:84]=self.refs[-1].rgb
        self.two=self.one.copy()
        self.two[38:94,145:201]=self.refs[-1].rgb
        self.waits=[]

    def scan(self,*frames,**opts):
        self.waits=[]
        return coin_passive.scan(iter(frames).__next__,self.refs,.70,self.waits.append,
                                 quick=True,**opts)

    def test_early_candidates_require_the_same_coins_in_the_final_frame(self):
        result=self.scan(self.one,self.one)
        self.assertTrue(result.early)
        self.assertEqual(self.waits,[.04])
        self.assertTrue(coin_passive.confirm_start(self.one,result.points,self.refs,.70))
        shifted=self.blank.copy()
        shifted[38:94,35:91]=self.refs[-1].rgb
        for image in (self.blank,self.two,shifted,None,self.one[:,:16]):
            self.assertFalse(coin_passive.confirm_start(image,result.points,self.refs,.70))

    def test_post_release_and_ambiguous_cells_keep_their_full_observation(self):
        hidden=self.one.copy()
        hidden[12:104,130:204]=65
        for img,opts in [(self.blank,{}),(self.one,{'selected':0}),
                         (self.one,{'recover':False}),(hidden,{})]:
            with self.subTest(options=opts):
                r=self.scan(*([img]*8),**opts)
                self.assertFalse(r.early)
                self.assertTrue(all(t==.08 for t in self.waits))

    def test_no_pair_across_a_missed_observation(self):
        r=self.scan(self.one,self.blank,self.one,self.one)
        self.assertFalse(r.early)
        self.assertEqual(self.waits,[.04,.08,.08])
        self.assertEqual(len(r.points),1)

    def test_incomplete_capture_and_changed_scene_never_confirm(self):
        for image in (None,self.one[:,:,1],self.one.astype(np.float32),self.one[:,:16]):
            with self.assertRaisesRegex(RuntimeError,'装备栏'):
                self.scan(image)
        with self.assertRaisesRegex(RuntimeError,'画面切换'):
            self.scan(self.one,np.zeros_like(self.one))
        capture=Mock(return_value=self.one)
        with self.assertRaises(InterruptedError):
            coin_passive.scan(capture,self.refs,.70,lambda _:True,quick=True)
        self.assertEqual(capture.call_count,1)

    def test_real_control_path_rejects_disappearance_before_input(self):
        f=test_last_coin.LastCoin()
        f.setUp()
        f.cfg.coin_fast_drag=True
        def vanish(box):
            if box==(0,0,1920,1080):
                f.b.coins.clear()
            return f.visible(box)
        f.b.grab_shop=vanish
        with self.assertRaisesRegex(RuntimeError,'拿取前'):
            f.run_drag()
        self.assertFalse(f.b.moves or f.b.clicks)
        f.e._fund_guard.coin.assert_not_called()


if __name__=='__main__':
    unittest.main()
