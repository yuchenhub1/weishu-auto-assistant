"""Independent HUD scale, complete price glyphs and pixel bounds. Memory backend only."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import core
import game_ui
import regions
import run_session
import screen_test
import shop_prices
import viewport
from test_refresh_transition import shot, resized
from test_slotsfix import preset


def shop():
    rgb = np.zeros((279,1313,3),np.uint8)
    with np.load(Path(__file__).parent / 'assets/shop_prices.npz') as z:
        for i,chip in enumerate(z['rgb']):
            x = 106 + i*219
            rgb[7:47,x-25:x+25] = chip
    return rgb


def prices(rgb):
    return [shop_prices.price(rgb,(i+.5)*rgb.shape[1]/6) for i in range(6)]


class PriceCrop(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset,token)

    def test_only_the_upper_rim_is_optional_for_paid_cards(self):
        row = shop()
        for width in (1280,1920,2560,3840):
            scale = (width/1920)*(100/90)
            for top,expected in [(0,[0,1,2,3,4,5]), (12,[None,1,2,3,4,5]), (18,[None]*6)]:
                with self.subTest(width=width,top=top):
                    rgb = cv2.resize(row[top:],None,fx=scale,fy=scale)
                    self.assertEqual(prices(rgb),expected)

    def test_erased_digit_lower_rim_and_empty_cells_stay_unknown(self):
        for a,b in ((17,38),(34,48),(0,48)):
            row = shop()
            row[a:b] = 0
            self.assertEqual(prices(row[12:]),[None]*6)

    def test_clipped_upper_border_does_not_bypass_the_reserve(self):
        row = shop()
        tpl = preset('诗怀雅')
        h,w = tpl.rgb.shape[:2]
        row[254-h:254,445:445+w] = tpl.rgb
        cfg = core.ClickerConfig(strategy={'reserve':15})
        session = run_session.Session(None,cfg,[0],[0],['诗怀雅'],{})
        for width in (1280,1920,3840):
            game_ui.active.set((100,width))
            scale = (width/1920)*(100/90)
            rgb = cv2.resize(row[12:],None,fx=scale,fy=scale)
            for funds,detection in ((16,(-1,None)), (17,(0,2))):
                hit,price = session.choose(rgb,[tpl],[0],{},False,funds)
                self.assertEqual((hit.template_index,price),detection)
                if price is not None:
                    self.assertEqual(hit.center[0]*6//rgb.shape[1],2)


class ResampledShop(unittest.TestCase):
    @staticmethod
    def blurred(pct,left):
        frame = np.zeros((1080,1920,3),np.uint8)
        pitch = 218.6*pct/90
        for i in range(6):
            x = left+round(i*pitch)
            frame[820:1070,x:x+round(pitch-11*pct/90)] = 35 if i<2 else 90
        frame[820:] = cv2.blur(frame[820:],(3,1))
        return frame

    def test_only_resampled_retry_can_use_two_pixel_edges(self):
        for pct,left,box in ((90,363,(362,800,1312,279)), (100,203,(203,769,1457,311))):
            frame = self.blurred(pct,left)
            self.assertIsNone(game_ui.resolve(frame,'auto',box))
            self.assertEqual(game_ui.resolve(frame,'auto',box,resampled=True),(pct,1920))
            with self.assertRaisesRegex(RuntimeError,'固定'):
                game_ui.resolve(frame,str(190-pct),box,resampled=True)
            with self.assertRaisesRegex(RuntimeError,'标定'):
                game_ui.resolve(frame,'auto',(left+80,*box[1:]),resampled=True)

    def test_motion_and_missing_gap_cannot_confirm_a_weak_row(self):
        for pct,left in ((90,363),(100,203)):
            frame = self.blurred(pct,left)
            moved = np.roll(frame,14,axis=1)
            self.assertIsNone(game_ui.detect(moved,resampled=True).percent)
            x = left+round(218.6*pct/90)
            frame[:,x-22:x+20] = 35
            self.assertIsNone(game_ui.detect(frame,resampled=True).percent)


class ScaledPoint(unittest.TestCase):
    def test_logical_bounds_before_rounding_keep_the_final_pixel_addressable(self):
        for size in ((960,540),(1280,720),(1920,1080),(3840,2160)):
            raw = Mock()
            a,b = (-1400,32)
            raw.client_origin.return_value = (a,b)
            raw.client_size.return_value = size
            view = viewport.Scaled(raw,'offline',(3840,2160))
            for point in [(a-1,b),(a,b-1),(a+3840,b+20),(a,b+2160)]:
                with self.assertRaises(RuntimeError):
                    view.click(*point)
                with self.assertRaises(RuntimeError):
                    view.move_cursor(*point)
                with self.assertRaises(RuntimeError):
                    view.drag(a,b,*point)
            raw.click.assert_not_called()
            raw.move_cursor.assert_not_called()
            raw.drag.assert_not_called()
            view.click(a+3839,b+2159)
            raw.click.assert_called_once_with(a+size[0]-1,b+size[1]-1)
            # Exclusive rectangle edges are distinct from the last valid pixel.
            self.assertEqual(view.physical(a+3840,b+2160),(a+size[0],b+size[1]))

    def test_preview_maps_the_same_last_pixel(self):
        c = core.ClickerConfig(relative_to_window=True,calibration_size=[3840,2160],
                               click_x=3839,click_y=2159)
        rgb = np.zeros((720,1280,3),np.uint8)
        res = screen_test.Result(game_ui.detect(rgb),'auto',None,'普通商店')
        screen_test._calibration(rgb,c,[None]*5,res)
        self.assertEqual(res.refresh_point,(1279,719))
        c.click_x = -1
        screen_test._calibration(rgb,c,[None]*5,res)
        self.assertTrue(res.review_blocked)


class RefreshPosition(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set((100,1920))
        self.addCleanup(game_ui.active.reset,token)
        self.box = (203,769,1457,311)
        self.moved = shot(100)
        self.original = self.moved.copy()
        self.original[635:765,1675:] = shot(90)[635:765,1675:]

    def test_hud_can_move_while_all_gaps_keep_their_positions(self):
        for mode in ('auto','100'):
            for width in (1280,1920,2560,3840):
                with self.subTest(mode=mode,width=width):
                    game_ui.active.set((100,width))
                    ratio = width/1920
                    box = tuple(round(v*ratio) for v in self.box)
                    point = (round(1801*ratio),round(727*ratio))
                    guard = game_ui.ScaleGuard(mode,refresh_point=point)
                    self.assertTrue(guard.ready(resized(self.original,width),box,now=1.))
                    moved = resized(self.moved,width)
                    self.assertFalse(guard.ready(moved,box,now=1.1))
                    self.assertFalse(guard.ready(moved,box,now=1.12))
                    with self.assertRaisesRegex(RuntimeError,'刷新标定点'):
                        guard.ready(moved,box,now=1.18)

    def test_missing_or_transient_button_cannot_confirm_a_contradiction(self):
        guard = game_ui.ScaleGuard('auto',refresh_point=(1801,727))
        flash = self.original.copy()
        flash[625:770,1675:] = 255
        self.assertTrue(guard.ready(self.original,self.box,now=1.))
        self.assertTrue(guard.ready(flash,self.box,now=1.1))
        self.assertFalse(guard.ready(self.moved,self.box,now=1.2))
        self.assertFalse(guard.ready(flash,self.box,now=1.3))
        self.assertFalse(guard.ready(self.moved,self.box,now=1.4))
        guard.interrupt(force=True)
        self.assertFalse(guard.ready(self.moved,self.box,now=1.5))
        self.assertTrue(guard.ready(self.original,self.box,now=1.6))

    def test_unresolved_refresh_movement_is_bounded(self):
        guard = game_ui.ScaleGuard('auto',refresh_point=(1801,727))
        self.assertFalse(guard.ready(self.moved,self.box,now=1.))
        with patch.object(regions,'locate_button',return_value=None):
            for i in range(10):
                self.assertFalse(guard.ready(self.moved,self.box,now=1.1+i*.1))
            with self.assertRaisesRegex(RuntimeError,'按钮'):
                guard.ready(self.moved,self.box,now=2.2)

    def test_hidden_refresh_cannot_authorize_freeze_or_outlying_point(self):
        for pct,box in ((90,(362,800,1312,279)),(100,self.box)):
            game_ui.active.set((pct,1920))
            frame = shot(pct)
            l,t,r,b = regions.locate_button(frame,regions.REFERENCE[3])
            x = (l+r)//2
            frame[t:b,x-18:x+18] = 128
            self.assertIsNone(regions.locate_button(frame,regions.REFERENCE[3]))
            valid = game_ui.ScaleGuard('auto',refresh_point=(x,(t+b)//2))
            self.assertTrue(valid.ready(frame,box,now=1.))
            freeze = (1601,727) if pct == 90 else (1566,688)
            edge = (1684,727) if pct == 90 else (1655,688)
            for point in (freeze,edge,(1801,785),(1797,850)):
                with self.subTest(pct=pct,point=point):
                    guard = game_ui.ScaleGuard('auto',refresh_point=point)
                    for i in range(11):
                        self.assertFalse(guard.ready(frame,box,now=1.+i*.1))
                    with self.assertRaisesRegex(RuntimeError,'刷新标定点'):
                        guard.ready(frame,box,now=2.2)
                    cfg = core.ClickerConfig(relative_to_window=True,click_x=point[0],click_y=point[1])
                    result = screen_test.Result(game_ui.detect(frame),'auto',pct,'普通商店')
                    screen_test._calibration(frame,cfg,[None]*5,result)
                    self.assertTrue(result.review_blocked)

    def test_raised_shortcut_and_freeze_together_veto_hidden_old_center(self):
        rgb = self.moved.copy()
        rgb[651:725,1680:1896] = 128
        rgb[725:758,1761:1814] = 60
        rgb[725:758,1761:1764] = 165
        rgb[755:758,1761:1814] = 165
        cv2.putText(rgb,'D',(1778,747),cv2.FONT_HERSHEY_SIMPLEX,.75,(240,240,240),2)
        for width in (1280,1920,2560,3840):
            game_ui.active.set((100,width))
            scale = width/1920
            frame = resized(rgb,width)
            box = tuple(round(v*scale) for v in self.box)
            old = (round(1801*scale),round(727*scale))
            new = (round(1788*scale),round(688*scale))
            self.assertIsNone(regions.locate_button(frame,regions.REFERENCE[3]))
            self.assertFalse(game_ui.ScaleGuard('auto',refresh_point=old).ready(frame,box,now=1.))
            self.assertTrue(game_ui.ScaleGuard('auto',refresh_point=new).ready(frame,box,now=1.))
        game_ui.active.set((100,1920))
        # A moved freeze control alone or a key-like patch alone cannot reject
        # an independently calibrated refresh key at 90%.
        for rect in ((1450,660,1671,712),(1758,725,1766,760),
                     (1760,754,1814,760),(1778,728,1803,751)):
            l,t,r,b = rect
            missing = rgb.copy()
            missing[t:b,l:r] = 60
            self.assertFalse(game_ui.refresh_outside_search(missing,(1801,727)))

    def test_review_cannot_accept_an_outdated_control(self):
        for rgb,conflict in ((self.original,False),(self.moved,True)):
            cfg = core.ClickerConfig(relative_to_window=True,click_x=1801,click_y=727)
            result = screen_test.Result(game_ui.detect(rgb),'auto',100,'普通商店')
            button = regions.locate_button(rgb,regions.REFERENCE[3])
            self.assertIsNotNone(button)
            screen_test._calibration(rgb,cfg,[None,None,None,button,None],result)
            self.assertEqual(result.refresh_conflict,conflict)
            self.assertEqual(result.review_blocked,conflict)


if __name__ == '__main__':
    unittest.main()
