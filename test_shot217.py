"""Offline screenshot tests. All sources, editors and dialogs stay local."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from PIL import Image
import core,game_ui,reward_bench,screen_panel,screen_test
import viewport


class CalibrationReadback(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((720,1280,3),np.uint8)
        self.cfg=core.ClickerConfig(relative_to_window=True,game_ui_mode='auto',
                money_region_left=1192,money_region_top=539,money_region_width=29,money_region_height=17,
                click_x=1200,click_y=485)
        self.result=screen_test.Result(game_ui.Evidence(90,{90:.95,100:.1},241,146,1280),'auto',90)
        self.found=[None,None,None,(1136,463,1265,507),(1192,538,1222,556)]

    def test_native_coordinates_without_reference(self):
        boxes=screen_test._calibration(self.rgb,self.cfg,self.found,self.result)
        self.assertEqual(boxes[4],(1192,539,1221,556))
        self.assertEqual(self.result.refresh_point,(1200,485))
        self.assertFalse(self.result.warnings)
        source,region=screen_test._source_region(self.rgb,self.cfg,boxes[4],self.cfg.money_region_tuple())
        self.assertEqual(region,(1192,539,29,17))
        self.assertTrue(np.shares_memory(source.grab(region),self.rgb))

    def test_scaled_coordinates_and_native_fallback(self):
        c=self.cfg
        c.calibration_size=[1920,1080]
        c.money_region_left,c.money_region_top,c.money_region_width,c.money_region_height=1788,808,44,26
        c.click_x,c.click_y=1801,727
        boxes=screen_test._calibration(self.rgb,c,self.found,self.result)
        self.assertEqual(boxes[4],(1192,539,1221,556))
        self.assertEqual(self.result.refresh_point,(1201,485))
        source,region=screen_test._source_region(self.rgb,c,boxes[4],c.money_region_tuple())
        self.assertIsInstance(source,viewport.Scaled)
        self.assertEqual(source.grab(region).shape,(26,44,3))
        self.assertEqual(source.raw.grab((1192,539,29,17)).shape,(17,29,3))
        source,region=screen_test._source_region(self.rgb,c,self.found[4],c.money_region_tuple())
        self.assertNotIsInstance(source,viewport.Scaled)
        self.assertEqual(region,(1192,538,30,18))

    def test_wrong_refresh_and_outside_box_are_reported(self):
        self.cfg.click_x=50
        self.cfg.money_region_left=1700
        boxes=screen_test._calibration(self.rgb,self.cfg,self.found,self.result)
        self.assertEqual(boxes[4],self.found[4])
        text=self.result.report((1280,720))
        for message in ('刷新标定点在按钮外','资金数字标定超出截图','资金数字 自动检测','(50, 485)'):
            self.assertIn(message,text)

    def test_missing_or_disabled_template_cannot_star_a_hit(self):
        c=self.cfg
        c.templates=['missing.png']
        c.template_names=['诗怀雅']
        c.template_enabled=[True]
        key='经济_诗怀雅'
        text=screen_test.shop_names.load()[key]
        img=np.zeros((279,1312,3),np.uint8)
        img[148:148+text.shape[0],445:445+text.shape[1]]=text
        with patch.object(core,'load_template',side_effect=FileNotFoundError):
            screen_test._cards(img,(0,0,1312,279),c,self.result)
        self.assertIn('诗怀雅',self.result.marks[2].text)
        self.assertNotIn('★',self.result.marks[2].text)
        self.assertEqual(self.result.marks[-1].box[2:],(1312,279))
        for left,right in zip(self.result.marks,self.result.marks[1:]):
            self.assertEqual(left.box[2],right.box[0])


class RewardScreens(unittest.TestCase):
    @staticmethod
    def shot(h,hue,centres=(760,979,1198),solid=False):
        img=np.zeros((1080,1920,3),np.uint8)
        color=cv2.cvtColor(np.uint8([[[hue,120,205]]]),cv2.COLOR_HSV2RGB)[0,0].tolist()
        for x in centres:
            cv2.ellipse(img,(362+x,831),(7,8),0,0,360,color,-1 if solid else 3)
        return cv2.resize(img,(round(h*16/9),h),interpolation=cv2.INTER_AREA)

    def test_no_calibration_or_visible_refresh(self):
        cfg=core.ClickerConfig(game_ui_mode='auto')
        self.enterContext(patch('screen_test._bench'))
        self.enterContext(patch('screen_test.regions.detect',return_value=([None]*5,[None]*5)))
        self.enterContext(patch('screen_test.regions.predict',return_value={}))
        self.enterContext(patch('screen_test.shop_recovery.state',return_value='normal'))
        for h in (720,1080):
            for hue in (77,48):
                rgb=self.shot(h,hue)
                result=screen_test.analyze(rgb,cfg)
                self.assertEqual(result.state,'晋升奖励界面',(h,hue))
                self.assertFalse(any(m.lane=='card' for m in result.marks))

    def test_flash_requires_three_hollow_zeroes_in_right_slots(self):
        for rgb in (self.shot(720,48,(760,979)),self.shot(720,48,(542,760,979,1198)),
                    self.shot(720,48,(100,319,538)),self.shot(720,48,solid=True),
                    self.shot(720,26)):
            self.assertIsNone(screen_test._reward_box(rgb,None,game_ui.detect(rgb)))


class ShotTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app=a=Mock(root=self.root,px=int,game_ui_mode=tk.StringVar(self.root,'auto'),
                        f_small=('Arial',10),f_body_bold=('Arial',11),
                        _screen_panel=None,_capture_overlay=None,_bench_editing=False,_closing=False)
        a._is_busy_ui.return_value=False
        a.ui.message=None
        a._read_config_from_ui.return_value=core.ClickerConfig(game_ui_mode='auto')
        self.p=screen_panel.open_panel(a)
        self.p.withdraw()
        self.enterContext(patch.object(self.p,'deiconify'))
        self.rgb=np.zeros((360,640,3),np.uint8)
        self.evidence=game_ui.Evidence(90,{90:.98,100:.18},120,73,640)
        self.result=screen_test.Result(self.evidence,'auto',90,'普通商店')
        for i in range(6):
            self.result.add((120+i*73,265,191+i*73,359),str(i+1)+' 超长干员名称'*3+'  匹 0.999',lane='card')

    def feed(self):
        self.p.queue.put((self.rgb,Image.fromarray(self.rgb),self.result))
        self.p.poll()

    def test_invalid_frames_disallow_both_editors(self):
        for state in ('商店未确认','仅商店裁图','商店收起','详情面板','晋升奖励界面'):
            self.result.state=state
            self.feed()
            self.assertEqual(self.p.five['state'],'disabled')
            self.assertEqual(self.p.ten['state'],'disabled')
            self.p.edit('five')
            self.p.edit('ten')
        self.app._show_region_editor.assert_not_called()
        self.app._show_ten_editor.assert_not_called()

    def test_close_pending_capture_and_reopen(self):
        self.p.capture()
        job=self.p.snap_job
        self.p.close()
        self.assertNotIn(job,self.root.tk.call('after','info'))
        self.assertEqual(self.root.state(),'withdrawn')
        self.assertIsNone(self.app._screen_panel)
        self.app._view_backend.assert_not_called()
        p=screen_panel.open_panel(self.app)
        p.withdraw()
        with patch('screen_panel.Thread') as thread:
            p.start(rgb=self.rgb)
            p.start(rgb=self.rgb)
            thread.assert_called_once()
            job=p.poll_job
            p.close()
            self.assertNotIn(job,self.root.tk.call('after','info'))
        self.assertIsNone(self.app._screen_panel)

    def test_edit_cancel_save_and_export(self):
        p=self.p
        folder=Path(self.enterContext(TemporaryDirectory()))
        source=folder/'本地示例.png'
        Image.fromarray(self.rgb).save(source)
        def launch(target,args,daemon):
            return Mock(start=lambda:target(*args))
        self.enterContext(patch('screen_panel.Thread',side_effect=launch))
        self.enterContext(patch('screen_test.analyze',return_value=self.result))
        def collect():
            p.after_cancel(p.poll_job)
            p.poll()
        p.start(path=source)
        collect()
        image=p.source
        source.unlink()
        p.edit('five')
        self.app._show_region_editor.call_args.args[4]()
        self.assertFalse(p.saved_parts)
        self.assertFalse(p.busy)
        for part,editor in [('five',self.app._show_region_editor),('ten',self.app._show_ten_editor)]:
            p.edit(part)
            self.assertIs(editor.call_args.args[0],image)
            editor.call_args.kwargs['saved']()
            editor.call_args.args[4]()
            collect()
            self.assertEqual(p.origin,'本地截图')
            self.assertIn(part,p.saved_parts)
        self.app._view_backend.assert_not_called()
        p.edit('five')
        self.assertFalse(self.app._show_region_editor.call_args.args[1])
        self.app._show_region_editor.call_args.args[4]()
        p.edit('ten')
        self.assertFalse(self.app._show_ten_editor.call_args.args[1])
        self.app._show_ten_editor.call_args.args[4]()
        png,txt=folder/'标注.png',folder/'明细.txt'
        with patch.object(screen_panel.filedialog,'asksaveasfilename',side_effect=[png,txt]):
            p.save()
            p.save_details()
        with Image.open(png) as im:
            self.assertIn(self.result.marks[-1].text,im.info['Description'])
            self.assertIn('本地截图',im.info['Description'])
        report=txt.read_text(encoding='utf-8-sig')
        self.assertIn(source.name,report)
        self.assertIn(self.result.marks[-1].text,report)
        p.start(rgb=self.rgb)
        collect()
        self.assertEqual(p.origin,'窗口截图')
        self.assertFalse(p.file_name)
        self.assertFalse(p.saved_parts)

    def test_mismatched_fixed_mode_and_failed_change(self):
        self.result.mode='100'
        self.result.used=100
        self.feed()
        self.assertEqual(self.p.finish['state'],'disabled')
        self.p.accept()
        self.app.ui.finish_scan.assert_not_called()
        self.app._save_config_silent.return_value=False
        self.app.game_ui_mode.set('90')
        self.p.change()
        self.assertEqual(self.app.game_ui_mode.get(),'auto')
        self.assertFalse(self.p.busy)
        self.assertIn('未保存',self.p.msg.get())

    def test_export_does_not_replace_input(self):
        self.feed()
        folder=Path(self.enterContext(TemporaryDirectory()))
        source=folder/'截图.png'
        Image.fromarray(self.rgb).save(source)
        self.p.source_path=source
        original=source.read_bytes()
        with patch.object(screen_panel.filedialog,'asksaveasfilename',return_value=source):
            self.p.save()
            self.p.save_details()
        self.assertEqual(source.read_bytes(),original)

    def test_bench_cache_is_frame_and_layout_specific(self):
        cfg=core.ClickerConfig()
        token=screen_test.bench_cache.set({})
        self.addCleanup(screen_test.bench_cache.reset,token)
        self.enterContext(patch('screen_test.bench_editor.detect',return_value=(reward_bench.DEFAULT_BOXES,{})))
        self.enterContext(patch('screen_test.front_library.load',return_value=None))
        capture=self.enterContext(patch.object(reward_bench.Layout,'capture'))
        capture.return_value.recognize.return_value=Mock(hits={},occupied=set(),empty=set())
        for rgb in (self.rgb,self.rgb,self.rgb.copy()):
            screen_test._bench(rgb,cfg,self.result)
        self.assertEqual(capture.call_count,2)
        cfg.reward_boxes=[(x+2,y,w,h) for x,y,w,h in reward_bench.DEFAULT_BOXES]
        screen_test._bench(rgb,cfg,self.result)
        self.assertEqual(capture.call_count,3)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()

