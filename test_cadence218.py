"""Clock and guard checks for the optional cadence branch. All frames are synthetic."""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import shop_recovery as sr
import viewport

class Cadence(unittest.TestCase):
    def test_frame_uses_pixels_before_recorder_delay(self):
        raw=np.zeros((8,16,3),np.uint8)
        api=SimpleNamespace(grab=lambda box:raw)
        layout=SimpleNamespace(origin=(1,2),size=(16,8))
        with patch('time.perf_counter',return_value=10.) as current:
            def record(frame):
                current.return_value+=.014
            token=viewport.observer.set(record)
            try:
                sample=viewport.Frame(api,layout,clock=current)
            finally:
                viewport.observer.reset(token)
            self.assertEqual(sample.captured_at,10.)
            self.assertGreater(current.return_value,sample.captured_at)

    def test_processing_time_cannot_substitute_for_two_spaced_frames(self):
        row=np.zeros((36,120),np.uint8)
        recovery=sr.Recovery()
        with patch('shop_recovery.monotonic',return_value=1.) as clock:
            self.assertTrue(recovery._watch(None,row))
            recovery.refreshed()
            first=SimpleNamespace(captured_at=1.110)
            clock.return_value=1.122
            self.assertFalse(recovery._watch(None,row+120,first))
            self.assertAlmostEqual(recovery.sample_delay(.002),.023)
            clock.return_value=1.171
            # Late output of the second analysis cannot authorise an early pair.
            self.assertFalse(recovery._watch(None,row+120,SimpleNamespace(captured_at=1.141)))
            final=SimpleNamespace(captured_at=1.174)
            self.assertTrue(recovery._watch(None,row+120,final))
            self.assertIs(final.prior,first)
            self.assertEqual(recovery.deal,1)

    def test_replay_waiter_receives_original_delay(self):
        stop=threading.Event()
        stop.wait=Mock(return_value=True)
        with patch('shop_recovery.sleep') as snooze:
            self.assertTrue(sr.wait_refresh(stop,.028))
            stop.wait.assert_called_once_with(.028)
            snooze.assert_not_called()

    def test_short_wait_uses_sleep_and_returns_on_stop(self):
        stop=threading.Event()
        slept=[]
        def sleep(seconds):
            slept.append(seconds)
            stop.set()
        with patch.object(sr.sys,'platform','win32'),patch.object(sr.sys,'version_info',(3,12)), \
             patch.object(sr,'perf_counter',return_value=1.),patch.object(sr,'sleep',sleep):
            self.assertTrue(sr.wait_refresh(stop,.014))
            self.assertEqual(slept,[.003])

    def test_oversleep_never_restarts_wait(self):
        stop=threading.Event()
        with patch.object(sr.sys,'platform','win32'),patch.object(sr.sys,'version_info',(3,12)), \
             patch.object(sr,'perf_counter',side_effect=[1.,1.004,1.010]),patch.object(sr,'sleep') as nap:
            self.assertFalse(sr.wait_refresh(stop,.009))
            nap.assert_called_once_with(.003)

    def test_signal_before_long_wait_does_not_sleep(self):
        stop=threading.Event()
        stop.set()
        with patch.object(sr,'sleep') as snooze:
            self.assertTrue(sr.wait_refresh(stop,.080))
            snooze.assert_not_called()
