"""Tail overestimate, genuine corruption and cancellation are distinct events."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import cv2
import video_test as v
from test_video_test import result


class MemoryReader:
    def __init__(self, times, broken_at=None, shape_at=None):
        self.times=times
        self.broken_at=broken_at
        self.shape_at=shape_at
        self.pos=0
    def get(self,prop):
        if prop==cv2.CAP_PROP_POS_FRAMES:
            return self.pos
        if prop==cv2.CAP_PROP_POS_MSEC:
            return self.times[self.pos-1] if self.pos else 0.
        return 0.
    def set(self,prop,n):
        self.pos=n
        return True
    def grab(self):
        if self.pos==self.broken_at or self.pos>=len(self.times):return False
        self.pos+=1
        return True
    def read(self):
        if not self.grab():return False,None
        h=364 if self.shape_at==self.pos-1 else 360
        return True,np.zeros((h,640,3),np.uint8)


class VideoTail(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f=Path(tmp.name)/'synthetic.mkv'
        f.touch()
        self.video=v.Video(f,640,360,60.,6,(0,f.stat().st_mtime_ns))
        self.h=v.History(self.video)
        self.addCleanup(self.h.close)
        self.job=v.Job()
    def scan(self,reader,plan=range(6)):
        with patch.object(v,'_reader',return_value=nullcontext(reader)),patch.object(v.screen_test,'analyze',return_value=result()):
            v.scan(self.job,self.h,plan,object())
    def test_missing_tail_matches_last_time_slot(self):
        self.scan(MemoryReader([0,17,33,50,83]))
        self.assertEqual(self.h.count,5)
        self.assertEqual(self.h.get(5)['frame'],4)
        self.assertEqual(self.job.preview[1]['index'],5)
        self.assertEqual(self.job.progress[:2],(5,5))
        self.assertIn('片尾',self.h.summary())
    def test_sampled_gap_keeps_previous_complete_frame(self):
        self.scan(MemoryReader([0,17,33,50,83]),[1,3,5])
        self.assertEqual(self.h.count,2)
        self.assertEqual(self.job.progress[:2],(2,2))
        self.assertEqual(self.job.preview[1]['frame'],3)
    def test_ordinary_video_includes_final_frame(self):
        self.scan(MemoryReader([0,17,33,50,67,83]))
        self.assertEqual(self.h.count,6)
        self.assertNotIn('片尾',self.h.summary())
    def test_corruption_before_end_still_fails(self):
        with self.assertRaisesRegex(ValueError,'解码失败'):
            self.scan(MemoryReader([0,17,33,50,67,83],broken_at=3))
        self.assertEqual(self.h.count,3)
    def test_uncorroborated_missing_frame_still_fails(self):
        with self.assertRaisesRegex(ValueError,'解码失败'):
            self.scan(MemoryReader([0,17,33,50,67]))
    def test_size_change_at_end_still_fails(self):
        with self.assertRaisesRegex(ValueError,'尺寸'):
            self.scan(MemoryReader([0,17,33,50,83,101],shape_at=5))
    def test_bad_time_is_not_end_evidence(self):
        with self.assertRaisesRegex(ValueError,'解码失败'):
            self.scan(MemoryReader([0,17,33,50,float("nan")]))
    def test_no_rows_cannot_be_reported_as_success(self):
        with self.assertRaises(ValueError):
            self.scan(MemoryReader([0,17,33,50,83]),[5])
    def test_cancel_preserved(self):
        self.job.cancel.set()
        self.scan(MemoryReader([0,17,33,50,83]))
        self.assertEqual(self.h.count,0)
