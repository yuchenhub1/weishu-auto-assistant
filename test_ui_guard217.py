"""In-memory shop geometry and runtime scale changes. No desktop integration."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import coin_probe
import game_ui
import regions
from test_regions217 import MODEL, scene


class RuntimeScale(unittest.TestCase):
    def setUp(self):
        self.small = scene(90)
        self.large = scene(100)
        self.blank = np.zeros_like(self.small)
        self.box = (362,800,1312,279)
        self.big_box = (203,769,1457,311)
        token = game_ui.active.set((90,1920))
        self.addCleanup(game_ui.active.reset,token)

    def test_stable_shop_is_sampled_sparsely(self):
        guard = game_ui.ScaleGuard('auto')
        with patch.object(game_ui,'detect',wraps=game_ui.detect) as probe:
            for i in range(15):
                self.assertTrue(guard.ready(self.small,self.box,now=i*.05))
                guard.interrupt()  # Normal refresh waits do not force a full scan.
            self.assertEqual(probe.call_count,1)
            self.assertTrue(guard.ready(self.small,self.box,now=.9))
            self.assertEqual(probe.call_count,2)
            guard.interrupt(force=True)
            self.assertTrue(guard.ready(self.small,self.box,now=.95))
            self.assertEqual(probe.call_count,3)

    def test_no_profile_or_partial_capture_cannot_authorize(self):
        guard = game_ui.ScaleGuard('auto')
        with patch.object(game_ui,'detect') as probe:
            for img in (self.large[800:,203:1660], self.large[:720,:1280], self.large[:700], None):
                self.assertFalse(guard.ready(img,self.box))
            game_ui.active.set(None)
            self.assertFalse(guard.ready(self.small,self.box))
            self.assertTrue(game_ui.ScaleGuard('off').ready(self.large,self.box))
            probe.assert_not_called()

    def test_stale_box_blocks_on_first_frame_and_stops_on_second(self):
        guard = game_ui.ScaleGuard('auto')
        self.assertFalse(guard.ready(self.large,self.box,now=1.))
        self.assertFalse(guard.ready(self.large,self.box,now=1.01))
        with self.assertRaisesRegex(RuntimeError,'重新标定'):
            guard.ready(self.large,self.box,now=1.07)
        self.assertEqual(game_ui.active.get(),(90,1920))

    def test_shifted_row_is_also_protected(self):
        guard = game_ui.ScaleGuard('auto')
        shifted = np.roll(self.small,60,axis=1)
        self.assertFalse(guard.ready(shifted,self.box,now=1.))
        with self.assertRaisesRegex(RuntimeError,'重新标定'):
            guard.ready(shifted,self.box,now=1.08)

    def test_unknown_breaks_confirmation_without_releasing_a_conflict(self):
        guard = game_ui.ScaleGuard('auto')
        self.assertFalse(guard.ready(self.large,self.box,now=1.))
        self.assertFalse(guard.ready(self.blank,self.box,now=1.1))
        self.assertFalse(guard.ready(self.large,self.box,now=1.2))
        guard.interrupt()
        self.assertFalse(guard.ready(self.large,self.box,now=1.3))
        self.assertTrue(guard.ready(self.small,self.box,now=1.4))
        self.assertEqual(game_ui.active.get(),(90,1920))

    def test_fixed_modes_stop_on_both_directions(self):
        for pct,frame,box in ((90,self.large,self.big_box),(100,self.small,self.box)):
            game_ui.active.set((pct,1920))
            guard = game_ui.ScaleGuard(str(pct))
            self.assertFalse(guard.ready(frame,box,now=1.))
            with self.assertRaisesRegex(RuntimeError,'固定'):
                guard.ready(frame,box,now=1.1)
            self.assertEqual(game_ui.active.get(),(pct,1920))

    def test_auto_only_updates_text_profile_if_existing_box_fits(self):
        for pct,frame,box in ((100,self.large,self.big_box),(90,self.small,self.box)):
            manual = list(box)
            guard = game_ui.ScaleGuard('auto')
            self.assertFalse(guard.ready(frame,manual,now=1.))
            self.assertNotEqual(game_ui.active.get()[0],pct)
            self.assertFalse(guard.ready(frame,manual,now=1.1))
            self.assertEqual(game_ui.active.get(),(pct,1920))
            self.assertTrue(guard.ready(frame,manual,now=1.2))
            self.assertEqual(tuple(manual),box)

    def test_weak_edges_after_conflict_have_a_bounded_wait(self):
        guard = game_ui.ScaleGuard('auto')
        self.assertFalse(guard.ready(self.large,self.box,now=1.))
        for i in range(1,12):
            self.assertFalse(guard.ready(self.blank,self.box,now=1.+i*.1))
        with self.assertRaisesRegex(RuntimeError,'无法确认'):
            guard.ready(self.blank,self.box,now=2.2)

    def test_freeze_anchor_can_move_before_card_scale_is_confirmed(self):
        for ratio in (1.,100/90):
            img = self.blank.copy()
            tile = cv2.resize(coin_probe._anchor(),None,fx=ratio,fy=ratio)
            h,w = tile.shape
            img[655:655+h,1440:1440+w] = tile[:,:,None]
            self.assertTrue(coin_probe.shop_visible(img))
            self.assertFalse(coin_probe.shop_visible(self.large))

    def test_engine_scale_change_during_fast_refresh(self):
        import shop_recovery
        from test_refresh217 import Replay
        self.small[704:749,1508:1695] = coin_probe._anchor()[:,:,None]
        tile = cv2.resize(coin_probe._anchor(),None,fx=100/90,fy=100/90)
        h,w = tile.shape
        self.large[655:655+h,1440:1440+w] = tile[:,:,None]
        row = self.large[860:,203:1658]
        row[row>0] = 230  # A visibly different deal, not a timeout retry.
        for mode,reason in (('auto','重新标定'),('90','固定')):
            api = Replay(interval=140)
            api.cfg.game_ui_mode = mode
            original = api.grab
            def capture(rect):
                sample = original(rect)
                x,y,width,height = rect
                if width not in (1920,1313):
                    return sample
                changed = api.refresh and api.now-api.refresh[0] >= .05
                frame = self.large if changed else self.small
                return frame[y:y+height,x:x+width].copy()
            api.grab = capture
            with patch.object(game_ui,'monotonic',api.clock):
                # Replay reports the engine's stop reason as an AssertionError.
                with self.assertRaisesRegex(AssertionError,reason):
                    api.run(state=shop_recovery.state)
            self.assertEqual(api.clicks,[(1797,725)])
            self.assertLess(api.now-api.refresh[0],.8)
            self.assertEqual(game_ui.active.get(),(90,1920))


class IndependentRegions(unittest.TestCase):
    def test_card_and_button_and_money_scales_vary_independently(self):
        images = {pct:scene(pct) for pct in (90,100)}
        for cards in (90,100):
            for button in (90,100):
                for funds in (90,100):
                    with self.subTest(cards=cards,button=button,funds=funds):
                        img = images[cards].copy()
                        img[630:770,1668:] = images[button][630:770,1668:]
                        img[770:850,1668:] = images[funds][770:850,1668:]
                        guesses = {i:(rect,.95) for i,rect in enumerate(regions.REFERENCE)}
                        guesses[3] = ((1700,669,1892,756),.96)
                        if funds == 100:
                            guesses[4] = ((1789,805,1821,827),.93)
                        with patch.object(regions,'predict',return_value=guesses):
                            boxes,_ = regions.detect(img,MODEL)
                        regions.validate(boxes,(1920,1080))
                        self.assertEqual(boxes[1:3],list(regions.REFERENCE[1:3]))
                        self.assertAlmostEqual(boxes[0][2]-boxes[0][0],1312*cards/90,delta=2)
                        self.assertAlmostEqual(boxes[3][2]-boxes[3][0],194*button/90,delta=2)
                        self.assertAlmostEqual((boxes[4][1]+boxes[4][3])/2,821 if funds==90 else 792,delta=2)

    def test_refresh_translation_does_not_move_board_or_funds(self):
        img=scene(90)
        img[620:770,1668:]=np.roll(img[620:770,1668:],-28,axis=0)
        predictions={i:(box,.95) for i,box in enumerate(regions.REFERENCE)}
        with patch.object(regions,'predict',return_value=predictions):
            boxes,_=regions.detect(img,MODEL)
        self.assertEqual(boxes[:3],list(regions.REFERENCE[:3]))
        self.assertEqual(boxes[3][1],694-28)
        self.assertEqual(boxes[4],regions.REFERENCE[4])

    def test_common_translation_keeps_original_board_alignment(self):
        img=np.roll(scene(90),(-10,-12),axis=(0,1))
        shifted=[(l-12,t-10,r-12,b-10) for l,t,r,b in regions.REFERENCE]
        predictions={i:(box,.95) for i,box in enumerate(shifted)}
        with patch.object(regions,'predict',return_value=predictions):
            boxes,_=regions.detect(img,MODEL)
        self.assertEqual(boxes[:3],shifted[:3])
        self.assertEqual(boxes[4],shifted[4])


if __name__ == '__main__':
    unittest.main()
