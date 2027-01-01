"""Offline regressions for video-only single-frame work sharing."""
from contextlib import nullcontext
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import core
import regions
import screen_test as st
import video_test as vt


class VideoFrames(unittest.TestCase):
    def setUp(self):
        self.cfg=core.ClickerConfig(game_ui_mode='auto')
        self.rgb=np.zeros((360,640,3),np.uint8)

    def test_no_state_or_frame_leak_after_errors_and_cancel(self):
        self.assertIsNone(st._video.get())
        video=Mock(fps=30)
        history=Mock(video=video)
        with patch.object(vt,'_reader',return_value=nullcontext(Mock())), \
             patch.object(vt,'_rgb',return_value=self.rgb),patch.object(vt,'_time',return_value=0):
            def abort(*args):
                self.assertEqual(st._video.get(),{})
                st._video.get()['test']=True
                raise RuntimeError('decoder stopped')
            with patch.object(st,'analyze',side_effect=abort):
                with self.assertRaisesRegex(RuntimeError,'decoder stopped'):
                    vt.scan(vt.Job(),history,[0],self.cfg)
            self.assertIsNone(st._video.get())
            job=vt.Job()
            job.cancel.set()
            vt.scan(job,history,[0],self.cfg)
            self.assertIsNone(st._video.get())

    def test_no_duplicate_observations_or_model_when_refresh_fails(self):
        self.enterContext(patch.object(st,'_bench'))
        self.enterContext(patch.object(st,'_cards'))
        signals=[(st.coin_probe,'freeze_match'),(st.coin_feedback,'check'),
                 (st.coin_probe,'detail_visible'),(st.shop_recovery,'_range_label')]
        mocks=[self.enterContext(patch.object(obj,name,wraps=getattr(obj,name))) for obj,name in signals]
        primary={3:(regions.REFERENCE[3],.94)}
        predict=self.enterContext(patch.object(regions,'predict',
            side_effect=lambda frame,model: primary.copy() if model.name=='regions_yolo.onnx' else {}))
        a=st.analyze(self.rgb,self.cfg)
        self.assertEqual([fn.call_count for fn in mocks],[2]*4)
        self.assertEqual(predict.call_count,3)
        for mock in [*mocks,predict]:
            mock.reset_mock()
        with st.video_scan():
            b=st.analyze(self.rgb,self.cfg)
        self.assertEqual([fn.call_count for fn in mocks],[1]*4)
        self.assertEqual(predict.call_count,2)
        self.assertEqual(a,b)
        self.assertTrue(any('刷新候选' in m.text for m in b.marks))
        self.assertEqual(st.analyze(self.rgb,self.cfg),a)
        self.assertEqual([fn.call_count for fn in mocks],[3]*4)

    def test_fallback_never_supplies_a_raw_primary_candidate(self):
        diag={}
        with patch.object(regions,'predict',side_effect=[{},{3:(regions.REFERENCE[3],.96)}]):
            rects,_=regions.detect(self.rgb,st.ASSETS/'regions_yolo.onnx',diagnostic=diag)
        self.assertIsNone(rects[3])
        self.assertIsNone(diag['refresh'])
        np.testing.assert_array_equal(diag['reference'],regions._reference_frame(self.rgb))

    def test_drag_detail_expansion_and_threshold_parity(self):
        self.enterContext(patch.object(st,'_bench'))
        self.enterContext(patch.object(st,'_cards'))
        self.enterContext(patch.object(st,'_reward_box',return_value=None))
        self.enterContext(patch.object(st.regions,'predict',return_value={}))
        self.enterContext(patch.object(st.coin_probe,'detail_visible',return_value=False))
        self.enterContext(patch.object(st.shop_recovery,'_range_label',return_value=False))
        for drag,detail,expanded,clicked,opened in itertools.product([False,True],repeat=5):
            with self.subTest(flags=(drag,detail,expanded,clicked,opened)), \
                 patch.object(st.coin_feedback,'check',return_value=(drag,detail)), \
                 patch.object(st.coin_feedback,'clicked',return_value=(clicked,False)), \
                 patch.object(st.shop_recovery,'_expanded_control',return_value=expanded), \
                 patch.object(st.coin_probe,'freeze_match',return_value=(.78 if opened else .779,(1,2,3,4))):
                a=st.analyze(self.rgb,self.cfg)
                with st.video_scan():
                    b=st.analyze(self.rgb,self.cfg)
                self.assertEqual(a,b)


class TemplateCache(unittest.TestCase):
    def test_changes_even_if_time_length_and_path_are_unchanged(self):
        with tempfile.TemporaryDirectory() as folder,st.video_scan():
            p=Path(folder)/'模板.png'
            images=[np.full((6,8,3),k,np.uint8) for k in [5,70]]
            for image in images:
                image[2:4]=220
            files=[cv2.imencode('.png',a,[cv2.IMWRITE_PNG_COMPRESSION,0])[1].tobytes() for a in images]
            self.assertEqual(len(files[0]),len(files[1]))
            p.write_bytes(files[0])
            stamp=p.stat().st_mtime_ns
            first=st._load_template(p)
            self.assertIs(first,st._load_template(p))
            p.write_bytes(files[1])
            os.utime(p,ns=(stamp,stamp))
            second=st._load_template(p)
            self.assertIsNot(first,second)
            np.testing.assert_array_equal(second.rgb,images[1])
            p.write_bytes(b'broken')
            with self.assertRaises(ValueError):
                st._load_template(p)
            p.unlink()
            with self.assertRaises(FileNotFoundError):
                st._load_template(p)
            p.write_bytes(files[0])
            self.assertIsNot(first,st._load_template(p))
        self.assertIsNone(st._video.get())


if __name__=='__main__':
    unittest.main()
