"""V2.16 local regressions, no OS backend."""
import unittest
import numpy as np
import cv2
import core,game_ui,shop_names,coin_probe,screen_test
from test_v212 import Shop,settings


def scene(percent,left):
    frame=np.zeros((1080,1920,3),np.uint8)
    pitch=218.6*percent/90
    for j in range(6):
        x=left+round(j*pitch)
        frame[820:1070,x:x+round(pitch-11*percent/90)]=100
    return frame


class GameUI(unittest.TestCase):
    def test_config(self):
        for mode in game_ui.MODES:
            cfg=core.ClickerConfig(game_ui_mode=mode)
            self.assertEqual(cfg.clone().game_ui_mode,mode)
        self.assertEqual(core.ClickerConfig.from_dict({}).game_ui_mode,'off')
        self.assertEqual(core.ClickerConfig.from_dict({'game_ui_mode':'?' }).game_ui_mode,'off')

    def test_scale_and_resolution_separate(self):
        for pct,left in ((90,363),(100,245)):
            for w in [1280,1920,2560,3840]:
                image=cv2.resize(scene(pct,left),(w,w*9//16))
                ev=game_ui.detect(image)
                self.assertEqual(ev.percent,pct)
                self.assertTrue(ev.matches((round(left*w/1920),0,round(w/1920*1312*pct/90),255)))
                self.assertEqual(game_ui.profile('auto',ev),(pct,w))
                self.assertIsNone(game_ui.profile('off',ev))

    def test_blank_and_ambiguous(self):
        self.assertIsNone(game_ui.detect(np.zeros((1080,1920,3),np.uint8)).percent)
        a=scene(90,363)
        a[:,1050:]=0
        self.assertIsNone(game_ui.detect(a).percent)
        self.assertIsNone(game_ui.detect(np.maximum(scene(90,363),scene(100,284))).percent)
        self.assertIsNone(game_ui.detect(np.zeros((400,400,3),np.uint8)).percent)

    def test_misaligned_window(self):
        rgb=scene(100,245)
        with self.assertRaisesRegex(RuntimeError,'标定'):
            game_ui.resolve(rgb,'auto',settings().region_tuple())
        with self.assertRaisesRegex(RuntimeError,'固定'):
            game_ui.resolve(rgb,'90',(245,780,1457,300))
        self.assertEqual(game_ui.resolve(rgb,'auto',(245,780,1457,300)),(100,1920))

    def test_text_coordinates_and_restoration(self):
        key='经济_诗怀雅'
        text=shop_names.load()[key]
        h,w=text.shape[:2]
        shot=np.zeros((279,1312,3),np.uint8)
        shot[148:148+h,445:445+w]=text
        tpl=core.TemplateImage('test',text,shop_text=key)
        enlarged=cv2.resize(shot,None,fx=100/90,fy=100/90)
        before=core.best_match(enlarged,[tpl])
        self.assertLess(before.score,.85)
        token=game_ui.active.set((100,1920))
        try:
            hit=core.best_match(enlarged,[tpl])
            self.assertGreater(hit.score,.90)
            self.assertLess(abs(hit.center[0]-(445+w/2)*100/90),3)
            self.assertLess(abs(hit.center[1]-(148+h/2)*100/90),3)
            custom=core.TemplateImage('custom',enlarged[140:245,500:666].copy())
            self.assertGreater(core.best_match(enlarged,[custom]).score,.99)
        finally:
            game_ui.active.reset(token)
        self.assertEqual(core.best_match(enlarged,[tpl]).score,before.score)

    def test_freeze_scales_separately(self):
        frame=Shop().frame
        token=game_ui.active.set((100,1920))
        try:
            self.assertTrue(coin_probe.shop_visible(frame))
            frame[:]=0
            self.assertFalse(coin_probe.shop_visible(frame))
            for f in [1.,100/90]:
                frame[:]=0
                ref=cv2.resize(coin_probe._anchor(),None,fx=f,fy=f)
                h,w=ref.shape
                frame[655:655+h,1440:1440+w]=ref[:,:,None]
                self.assertTrue(coin_probe.shop_visible(frame))
        finally:
            game_ui.active.reset(token)
        self.assertFalse(coin_probe.shop_visible(frame))

    def test_crop_capture_is_read_only(self):
        cfg=core.ClickerConfig(game_ui_mode='auto')
        strip=scene(100,245)[780:,245:1702].copy()
        orig=strip.copy()
        result=screen_test.analyze(strip,cfg)
        self.assertEqual(result.used,100)
        self.assertEqual(len(result.marks),6)
        self.assertTrue(all(m.lane=='card' for m in result.marks))
        self.assertIsNone(game_ui.active.get())
        np.testing.assert_array_equal(orig,strip)
        self.assertIn('仅商店',result.state)

    def test_bad_file_shape(self):
        with self.assertRaises(ValueError):
            screen_test.analyze(np.zeros((460,680,3),np.uint8),settings())


    def test_engine_scales_before_buy_and_checks_coordinates(self):
        from unittest.mock import Mock
        import stack_cards
        cfg=settings()
        cfg.fund_cycle=False
        cfg.game_ui_mode='auto'
        cfg.region_left,cfg.region_top,cfg.region_width,cfg.region_height=245,770,1457,310
        cfg.templates=[str(stack_cards.ROOT/'雪猎.png')]
        cfg.template_names=['雪猎']
        cfg.template_bodies=[str(stack_cards.ROOT/stack_cards.preload()['雪猎'][2])]
        cfg.template_roles=['stack']
        cfg.template_enabled=[True]
        cfg.verify_delay_ms=0
        backend=Shop()
        backend.held={0:9}
        backend.frame=scene(100,245)
        backend.frame[704:749,1508:1695]=coin_probe._anchor()[:,:,None]
        ref=core.purchase_template(core.load_template(cfg.templates[0])).rgb
        patch=cv2.resize(ref,None,fx=100/90,fy=100/90)
        x=245+486+6
        backend.frame[932:932+patch.shape[0],x:x+patch.shape[1]]=patch
        for misaligned in [True,False]:
            cfg.region_left=350 if misaligned else 245
            engine=core.Engine(cfg,backend)
            engine._stop_event.wait=Mock(side_effect=lambda t:engine._stop_event.is_set())
            def record(x,y):
                backend.clicks.append((x,y))
                engine.request_stop()
            backend.click=record
            engine.run()
            if misaligned:
                self.assertIn('重新标定',engine.state.last_error)
                self.assertEqual(backend.clicks,[])
            else:
                self.assertFalse(engine.state.last_error,engine.state.last_error)
                self.assertTrue(backend.clicks)
                self.assertLess(abs(backend.clicks[0][0]-x-patch.shape[1]/2),5)
            self.assertIsNone(game_ui.active.get())

