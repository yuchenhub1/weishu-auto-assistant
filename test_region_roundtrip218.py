"""Isolated ROI calibration with temp settings, no game, screen or OS input."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import auto_clicker as ui
import core, regions, reward_bench, screen_test, viewport
from test_funds214 import T,render


class Value:
    def __init__(self,value=''):
        self.value=value
    def get(self):
        return self.value
    def set(self,v):
        self.value=v


class Form(ui.AutoClickerApp):
    """Use the real form serializer and callbacks without creating any windows."""
    def __init__(self,folder):
        self.root=None
        self.base_dir=Path(folder)
        self.config_file=self.base_dir/'config.json'
        self.ui=Mock(message=None)
        self.bench_status,self.game_ui_mode=Value(),Value()
        self.fund_button=Mock()
        self._refresh_hotkey_labels=Mock()
        self._log=Mock()
        self._load_config()
    def __getattr__(self,name):
        if name.startswith('var_'):
            field=Value()
            setattr(self,name,field)
            return field
        raise AttributeError(name)
    def _set_ui_font_scale(self,v,**kwargs):
        self._ui_font_scale=v


class Pixels:
    def __init__(self,size,origin=(0,0)):
        self.size=size
        self.origin=origin
        self.calls=[]
        self.rgb=np.zeros((size[1],size[0],3),np.uint8)
    def client_size(self,title):
        return self.size
    def client_origin(self,title):
        return self.origin
    def grab(self,box):
        self.calls.append(box)
        x,y,w,h=box
        x-=self.origin[0]; y-=self.origin[1]
        if not (0<=x<x+w<=self.size[0] and 0<=y<y+h<=self.size[1]):
            raise ValueError('capture crossed the client edge')
        return self.rgb[y:y+h,x:x+w]


def five(form,size,origin=(0,0),image=False):
    dummy=np.zeros((size[1],size[0],3),np.uint8)
    with patch.object(ui.region_editor,'RegionEditor') as edit:
        form._show_region_editor(dummy,False,origin,size,lambda:None,from_image=image)
        args=edit.call_args.args
        return args[2],args[4]


def ten(form,size,origin=(0,0)):
    with patch.object(ui.bench_editor,'Editor') as edit:
        form._show_ten_editor(None,False,origin,size,lambda:None)
        edit.call_args.args[4](reward_bench.DEFAULT_BOXES)


def draw(rects,size):
    """Exercise the actual canvas handlers using local event objects."""
    editor=ui.region_editor.RegionEditor.__new__(ui.region_editor.RegionEditor)
    editor.w,editor.h=size
    editor.s=1
    editor.top=int(.38*editor.h)
    editor.rects=[None]*5
    editor.history=[]
    editor.paint=Mock()
    editor.drawing=False
    for i,(x,y,r,b) in enumerate(rects):
        editor.active=i
        editor.press(SimpleNamespace(x=r,y=b-editor.top))
        editor.move(SimpleNamespace(x=x,y=y-editor.top))
        editor.release(None)
    assert editor.rects==list(rects)
    regions.validate(editor.rects,size)
    return editor.rects


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.folder=self.enterContext(TemporaryDirectory())
        self.a=Form(self.folder)
        self.a.var_target.set('offline')
        self.a.var_relative.set(True)
        self.size=(1920,1080)

    def test_five_then_reopen_and_resize(self):
        for size,origin in [((1920,1080),(0,0)),((1280,720),(-1280,87)),
                            ((1366,768),(230,-70)),((2560,1440),(0,0))]:
            with self.subTest(size=size):
                self.a.backend=Pixels(size,origin)
                view=self.a._view_backend()
                reference=view.client_size('offline')
                rects=list(regions.REFERENCE)
                rects[3]=(1703,695,1898,756)
                _,save=five(self.a,reference,origin)
                save(draw(rects,reference))
                self.a=Form(self.folder)
                cfg=self.a._read_config_from_ui()
                self.assertEqual(cfg.calibration_size,list(self.size))
                self.assertEqual(cfg.refresh_box_size,[195,61])
                self.assertEqual((cfg.click_x,cfg.click_y),(1800,725))
                self.assertTrue(cfg.follow_money_digits)
                self.assertEqual(five(self.a,reference,origin)[0],rects)
                self.a.backend=Pixels(size,origin)
                scaled=self.a._view_backend()
                for i,box in enumerate(screen_test._boxes(cfg,*size)):
                    if i==3:
                        continue
                    rect=rects[i]
                    points=[scaled.physical(x+origin[0],y+origin[1]) for x,y in (rect[:2],rect[2:])]
                    self.assertEqual(box,tuple(p[j]-origin[j] for p in points for j in (0,1)))

    def test_reopen_top_edge_exactly(self):
        rects=list(regions.REFERENCE)
        rects[2]=(786,int(.38*1080),1372,669)
        _,save=five(self.a,self.size,image=True)
        save(draw(rects,self.size))
        self.assertEqual(five(Form(self.folder),self.size,image=True)[0],rects)

    def test_five_rejects_expanded_capture_outside(self):
        for money in [(1788,1054,1832,1080),(1880,809,1920,836)]:
            rects=[*regions.REFERENCE[:4],money]
            with self.subTest(money=money),self.assertRaisesRegex(ValueError,'资金'):
                regions.validate(rects,self.size)

    def test_initial_ten_slot_region_adds_origin_once(self):
        for relative in (False,True):
            for origin in ((146,82),(-1680,96),(0,0)):
                with self.subTest(relative=relative,origin=origin):
                    self.a.var_relative.set(relative)
                    self.a.var_bench_region.set('')
                    ten(self.a,self.size,origin)
                    cfg=Form(self.folder)._read_config_from_ui()
                    expected=reward_bench.Layout(origin,self.size,reward_bench.DEFAULT_BOXES)
                    self.assertEqual(cfg.bench_screen_region(origin),expected.bounds())
                    self.assertTrue(expected.fits(cfg.bench_screen_region(origin)))

    def test_ten_from_smaller_image_uses_existing_reference(self):
        self.a.calibration_size=list(self.size)
        ten(self.a,(1280,720))
        cfg=Form(self.folder)._read_config_from_ui()
        expected=reward_bench.Layout((0,0),self.size,reward_bench.DEFAULT_BOXES)
        self.assertEqual(cfg.bench_region_tuple(),expected.bounds())
        self.a.var_bench_region.set('270,580,1244,190')
        ten(self.a,(1280,720))
        self.assertEqual(Form(self.folder)._read_config_from_ui().bench_region_tuple(),(270,580,1244,190))

    def test_rollback_changed_window_and_failed_save(self):
        origin=(211,75)
        self.a.backend=Pixels(self.size,origin)
        _,save=five(self.a,self.size,origin)
        self.a.backend.size=(1280,720)
        with self.assertRaisesRegex(ValueError,'窗口'):
            save(regions.REFERENCE)
        self.a.backend.size=self.size
        with patch.object(self.a,'_save_config_silent',return_value=False):
            with self.assertRaisesRegex(ValueError,'保存失败'):
                save(regions.REFERENCE)
        self.assertFalse(self.a.config_file.exists())
        self.assertEqual(self.a.calibration_size,[])
        self.assertEqual(self.a.var_money_region.get(),'')


class ScaledFunds(unittest.TestCase):
    def test_bad_padding_hidden_by_downscale_is_rejected(self):
        raw=Pixels((960,540))
        view=viewport.Scaled(raw,'offline',(1920,1080))
        with self.assertRaises(ValueError):
            core.read_funds(view,(1788,1053,44,26),False,T,.8)
        self.assertEqual(raw.calls,[])

    def test_incomplete_capture_and_move_during_retry_are_rejected(self):
        for fault in ('partial','partial_retry','move_retry'):
            with self.subTest(fault=fault):
                raw=Pixels((1280,720))
                view=viewport.Scaled(raw,'offline',(1920,1080))
                grab=raw.grab
                def capture(box):
                    image=grab(box)
                    if fault=='partial' or (len(raw.calls)==2 and fault=='partial_retry'):
                        return image[:,:-1]
                    if len(raw.calls)==2 and fault=='move_retry':
                        raw.origin=(10,0)
                    return image
                raw.grab=capture
                with self.assertRaises(RuntimeError):
                    core.read_funds(view,(1788,808,44,26),False,T,.8)

    def test_retry_inside_edges(self):
        for size,rect in [((1280,720),(1879,1053,40,25)),((1536,864),(1870,1052,44,26)),
                          ((2560,1440),(1870,1052,44,26))]:
            for origin in ((0,0),(-1100,120)):
                with self.subTest(size=size,origin=origin):
                    raw=Pixels(size,origin)
                    view=viewport.Scaled(raw,'offline',(1920,1080))
                    x,y,w,h=rect
                    result=core.read_funds(view,(origin[0]+x,origin[1]+y,w,h),True,T,.8)
                    self.assertIsNone(result)
                    self.assertEqual(len(raw.calls),2)
                    self.assertEqual(raw.calls[0],raw.calls[1])

    def test_locked_view_rejects_move_or_resize(self):
        for change in ('origin','size'):
            raw=Pixels((1280,720))
            view=viewport.Scaled(raw,'offline',(1920,1080))
            setattr(raw,change,(0,45) if change=='origin' else (1920,1080))
            with self.assertRaises(RuntimeError):
                core.read_funds(view,(1788,808,44,26),True,T,.8)
            self.assertFalse(raw.calls)

    def test_two_digits_in_reduced_window(self):
        for size in [(1280,720),(1366,768),(1536,864),(1920,1080),(2560,1440)]:
            raw=Pixels(size,(-1100,107))
            view=viewport.Scaled(raw,'offline',(1920,1080))
            left,top=view.physical(-1100+1788,107+808)
            right,bottom=view.physical(-1100+1833,107+835)
            for amount in (10,21,40,49,88,99):
                with self.subTest(size=size,amount=amount):
                    raw.rgb[top-107:bottom-107,left+1100:right+1100]=cv2.resize(
                        render(amount),(right-left,bottom-top),interpolation=cv2.INTER_AREA)
                    got=core.read_funds(view,(-1100+1788,107+808,45,27),False,T,.8)
                    self.assertEqual(got and got[0],amount)


if __name__=='__main__':
    cv2.setNumThreads(1)
    unittest.main()
