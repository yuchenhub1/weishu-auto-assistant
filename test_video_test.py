"""Offline video regressions. All video pixels and detector results are local fixtures."""
import csv
from pathlib import Path
import tempfile
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

import game_ui
import screen_test
import video_test as vt


def result(*,state='普通商店',money=True,refresh=True,extras=True):
    ev=game_ui.Evidence(90,{90:.965,100:.2},121,72.87,640)
    r=screen_test.Result(ev,'auto',90,state)
    r.add((500,234,560,252),'冻结  匹 0.950',screen_test.BLUE,'above')
    r.add((565,234,625,252),'刷新  检 0.92' if refresh else '刷新候选  检 0.82',
          screen_test.BLUE if refresh else screen_test.AMBER,'above')
    r.add((590,270,616,281),'资金 0  匹 0.885' if money else '资金未确认',
          screen_test.TEAL if money else screen_test.AMBER,'below')
    r.add((122,270,190,350),'1 干员？  检 0.95',screen_test.AMBER,'card')
    if extras:
        r.add((195,270,260,350),'2 未知  检 0.04',screen_test.AMBER,'card')
        r.add((260,182,302,221),'1 疑币 匹 0.93',screen_test.AMBER,'coin')
        r.add((95,194,136,260),'1 有干员\n检 0.85',screen_test.AMBER,'bench')
    r.notes.append('自动检测分  刷新区 0.92')
    return r


def sample(i,**kwargs):
    return vt._sample(i,i-1,(i-1)*.1,17.123,result(**kwargs))


class Priorities(unittest.TestCase):
    def setUp(self):
        self.history=vt.History(None)
        self.addCleanup(self.history.close)

    def test_amber_card_and_equipment_are_informational(self):
        row=sample(1)
        self.assertEqual(row['level'],'一般提示')
        self.assertEqual(row['issues'],['卡名未确认','装备待核','备战待核'])
        self.assertFalse(row['review'])
        self.assertEqual(row['funds'],'0')
        self.assertIn('0.95  [待核对]',row['marks'][3][1])
        self.history.append(row)
        self.assertIsNone(self.history.next_review(0))
        self.assertEqual(self.history.next_review(0,'装备待核'),1)
        self.assertEqual(self.history.funds,1)

    def test_transition_suppresses_obscured_buttons_and_digits(self):
        for i,(kind,expected) in enumerate((('晋升奖励界面','晋升奖励'),('详情面板','详情或拖动'),
                                             ('商店收起','商店收起'),('商店未确认','商店未确认')),1):
            r=result(state=kind,money=False,refresh=False)
            r.warnings.extend(('冻结未通过 0.45 < 0.78','卡间距不明确，无法判断 UI'))
            row=vt._sample(i,i-1,i/10,40,r)
            self.assertFalse(row['review'])
            self.assertEqual(row['issues'],[expected])
            self.history.append(row)
        self.assertEqual(self.history.segments['界面变化'],4)
        self.assertEqual(self.history.next_review(3,'界面变化'),4)
        self.assertEqual(self.history.next_review(4,'晋升奖励'),1)

    def test_concurrent_causes_have_independent_first_frames(self):
        h=self.history
        for i in range(1,10):
            h.append(sample(i,money=i not in (2,3,4,8,9),refresh=i not in (4,5,6,8),extras=i%2==0))
        self.assertEqual(h.review,7)
        self.assertEqual(h.segments['关键问题'],3)
        self.assertEqual([h.next_review(i) for i in (0,2,3,4,8)],[2,4,4,8,2])
        self.assertEqual(h.next_review(2,'资金未确认'),8)
        self.assertEqual(h.next_review(6,'刷新未通过'),8)
        self.assertEqual(h.get(4)['starts']['资金未确认'],2)
        self.assertEqual(h.get(4)['starts']['刷新未通过'],4)
        self.assertEqual(h.segments['卡名未确认'],1)
        self.assertIn('关键问题 7 帧 / 3 段',h.summary())

    def test_calibration_and_corrupted_templates_have_priority(self):
        r=result()
        r.warnings.extend(('刷新标定点在按钮外，请校正五区','模板未载入 示例.png'))
        row=vt._sample(1,0,0,2,r)
        self.assertTrue(row['review'])
        self.assertEqual(row['issues'][:2],['标定或比例冲突','识别错误'])
        self.history.append(row)
        self.assertEqual(self.history.segments['关键问题'],1)
        self.assertEqual(self.history.next_review(0,'识别错误'),1)


class Timing(unittest.TestCase):
    def test_seconds_and_end_exclusion(self):
        v=vt.Video(Path('example.mp4'),1280,720,10,5000,(0,0))
        self.assertEqual(vt.seconds('1:02.30'),62.3)
        self.assertEqual(vt.timestamp(3600.056),'01:00:00.056')
        self.assertEqual(list(v.plan('.01','.31','0')),[1,2,3])
        self.assertEqual(list(v.plan('0:02.0','00:00:03','.3')),[20,23,26,29])
        self.assertEqual(list(v.plan('499.9','','.001')),[4999])
        for bad in ('-2','nan','inf','00:60','1:2:3:4','a',''):
            with self.assertRaises(ValueError):v.plan(bad,'',1)
        for start,end in ((1,1),(0.01,.03),(8,1),(501,'')):
            with self.assertRaises(ValueError):v.plan(start,end,1)

    def test_large_plan_is_lazy_and_fractional_fps_does_not_drift(self):
        v=vt.Video(Path('example.mp4'),1280,720,29.97,20_000_000,(0,0))
        plan=v.plan(0,'',0)
        self.assertEqual(len(plan),20_000_000)
        self.assertEqual(next(iter(plan)),0)
        self.assertEqual(list(v.plan(0,102,1))[100],2997)

    def test_url_device_and_disguised_playlist_never_reach_decoder(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(cv2,'VideoCapture') as capture:
            path=Path(temp)/'playlist.mp4'
            path.write_text('#EXTM3U\n',encoding='utf8')
            for source in (path,'https://example.invalid/sample.mp4','0','missing.m3u8'):
                with self.assertRaises(ValueError):vt.inspect_video(vt.Job(),source)
            capture.assert_not_called()


class VideoPipeline(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.path=self.folder/'录像样本.avi'
        stream=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(640,360))
        self.assertTrue(stream.isOpened())
        try:
            for i in range(12):
                stream.write(np.full((360,640,3),(4+i,22,31+10*i),np.uint8))
        finally:
            stream.release()
        self.video=vt.inspect_video(vt.Job(),self.path)
        self.h=vt.History(self.video)
        self.addCleanup(self.h.close)

    def test_real_decode_review_and_export(self):
        job=vt.Job()
        with patch.object(screen_test,'analyze',side_effect=lambda rgb,cfg:result()) as analyze:
            vt.scan(job,self.h,self.video.plan(.2,.9,.2),object())
            self.assertEqual(analyze.call_count,4)
            self.assertEqual([self.h.get(i)['frame'] for i in range(1,5)],[2,4,6,8])
            self.assertEqual(job.preview[1]['index'],4)
            vt.review(job,self.h,1)
            self.assertEqual(analyze.call_count,4)
            self.assertLess(abs(job.preview[0].getpixel((0,0))[0]-51),5)
        dest=self.folder/'明细.csv'
        vt.export_csv(job,self.h,dest)
        with dest.open(encoding='utf-8-sig',newline='') as data:
            records=list(csv.DictReader(data))
        self.assertEqual(len(records),4)
        self.assertEqual(records[0]['视频帧号（从1起）'],'3')
        self.assertEqual(records[0]['待核对'],'否')
        self.assertIn('0.95',records[0]['商店1'])
        self.assertIn('0.93',records[0]['装备1'])
        self.assertIn('0.92',records[0]['区域分数与说明'])
        self.assertIn('卡名未确认 1',records[3]['各类连续段起始样本'])
        self.assertEqual(len(vt.HEADER),len(vt._csv_row(self.h.get(1),self.video)))

    def test_checkpoint_and_final_csv_agree(self):
        row=sample(1,money=False)
        self.h.append(row)
        self.assertEqual(vt._csv_row(row,self.video),vt._csv_row(self.h.get(1),self.video))

    def test_cancel_preserves_completed_rows_and_destination(self):
        job=vt.Job()
        def analyze(rgb,cfg):
            if self.h.count==1:job.cancel.set()
            return result()
        with patch.object(screen_test,'analyze',side_effect=analyze):
            vt.scan(job,self.h,self.video.plan(0,'',0),object())
        self.assertEqual(self.h.count,2)
        self.assertEqual(job.preview[1]['index'],2)
        dest=self.folder/'export.csv'
        dest.write_bytes(b'previous')
        vt.export_csv(job,self.h,dest)
        self.assertEqual(dest.read_bytes(),b'previous')
        self.assertFalse(list(self.folder.glob('*.tmp')))
        with self.assertRaises(ValueError):vt.export_csv(vt.Job(),self.h,self.path)
        self.path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'录像已经更改'):vt.review(vt.Job(),self.h,1)

    def test_hidden_dialog_navigation_and_state_lock(self):
        root=tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        errors=[]
        root.report_callback_exception=lambda *args:errors.append(args)
        app=SimpleNamespace(root=root,f_small=('Microsoft YaHei UI',10),
                            f_body_bold=('Microsoft YaHei UI',11,'bold'),px=int,
                            _bench_editing=False,_capture_overlay=None,_cancel_countdown=Mock(),
                            _video_panel=None,_read_config_from_ui=object)
        app._is_busy_ui=lambda:app._video_panel is not None
        d=vt.open_dialog(app)
        d.withdraw()
        self.addCleanup(d.shutdown)
        self.assertIs(vt.open_dialog(app),d)
        def finish():
            limit=time.monotonic()+5
            while d.busy and not errors and time.monotonic()<limit:
                root.update()
                time.sleep(.01)
            self.assertFalse(errors)
            self.assertFalse(d.busy)
        with patch.object(vt.filedialog,'askopenfilename',return_value=str(self.path)):
            d.choose()
            finish()
        for var,value in zip(d.vars,('0','.4','0')):var.set(value)
        with patch.object(screen_test,'analyze',side_effect=[result(),result(money=False),
                                                              result(money=False),result()]):
            d.start()
            finish()
        self.assertEqual(d.index,4)
        d.issue()
        finish()
        self.assertEqual(d.index,2)
        d.filter.set('卡名未确认')
        d.filter_changed()
        finish()
        self.assertEqual(d.index,1)
        d.close()
        self.assertIsNone(app._video_panel)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__=='__main__':
    unittest.main()
