"""Offline tests. All Win32 copies originate in memory, never on the desktop."""
import sys
import unittest
from unittest.mock import Mock,patch
import numpy as np
import shop_recovery as sr
import viewport


class Timing(unittest.TestCase):
    def test_capture_cost_reduces_sleep_but_stability_still_required(self):
        row=np.random.default_rng(140).integers(0,240,(36,120),dtype=np.uint8)
        new=np.roll(row,5,axis=1)
        recovery=sr.Recovery()
        with patch('shop_recovery.monotonic',return_value=1.) as now:
            self.assertTrue(recovery._watch(None,row))
            recovery.refreshed()
            now.return_value=1.1
            self.assertFalse(recovery._watch(None,new))
            self.assertLess(recovery.sample_delay(.025),.015)
            now.return_value=1.13
            self.assertFalse(recovery._watch(None,new))
            now.return_value=1.14
            self.assertTrue(recovery._watch(None,new))
            self.assertTrue(recovery.still_current(np.repeat(new[:,:,None],3,axis=2)))

    def test_learned_wakeup_bounded(self):
        recovery=sr.Recovery()
        for d in [.01,.06,.14,.2,.5]:
            recovery._last=4.016
            for delay in [.003,.025,.065,.15]:
                recovery._arrival=None
                base=recovery.first_sample(4,4+d,.08,delay)
                recovery._arrival=.7
                actual=recovery.first_sample(4,4+d,.08,delay)
                self.assertTrue(4<=base<=actual<=4+d)
                self.assertLessEqual(actual-base,.016667)

    def test_preview_scaling_matches_normal_capture(self):
        rng=np.random.default_rng(140)
        frame=rng.integers(256,size=(1073,1908,3),dtype=np.uint8)
        class Backend:
            def client_size(self,title): return (1908,1073)
            def client_origin(self,title): return (-1800,130)
            def grab(self,box):
                x,y,w,h=box
                return frame[y-130:y-130+h,x+1800:x+1800+w]
        raw=Backend()
        raw.grab_shop=Mock(wraps=raw.grab)
        view=viewport.Scaled(raw,'game',(1920,1080))
        for box in [(-1800,130,1920,1080),(-1438,930,1312,279)]:
            np.testing.assert_array_equal(view.grab_shop(box),view.grab(box))
        self.assertEqual(raw.grab_shop.call_count,2)


@unittest.skipUnless(sys.platform=='win32','Only for Windows')
class NativeCapture(unittest.TestCase):
    def test_memory_dib_channel_order_bounds_and_lifetime(self):
        import shop_capture as sc
        pixels=np.random.default_rng(99).integers(256,size=(185,381,4),dtype=np.uint8)
        with sc.surface(None,381,185) as (src,view):
            view[:]=pixels
            for bbox in [(0,0,381,185),(24,6,313,152),(380,184,1,1)]:
                x,y,w,h=bbox
                result=sc.copy_rect(src,bbox)
                self.assertTrue(result.flags.c_contiguous)
                np.testing.assert_array_equal(result,pixels[y:y+h,x:x+w,2::-1])
            view[:]=0
        np.testing.assert_array_equal(result,pixels[-1:,-1:,2::-1])

    def test_fallback_after_native_failure(self):
        import winapi
        api=winapi.WindowsBackend()
        api.grab=Mock(return_value=object())
        with patch('shop_capture.capture',side_effect=OSError('test')) as fast:
            for _ in range(2):
                self.assertIs(api.grab_shop((1,2,300,250)),api.grab.return_value)
            fast.assert_called_once()
            self.assertEqual(api.grab.call_count,2)
