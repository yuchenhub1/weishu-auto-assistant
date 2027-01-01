"""Virtual shop timing and in-memory Windows DIBs only. No desktop inputs."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

import core
import shop_recovery
from test_refresh217 import Replay


class Timing218(unittest.TestCase):
    def test_adaptive_polling_keeps_fresh_checks_and_deadlines(self):
        # Six consecutive intervals. Each step still requires two distinct
        # settled observations and a separate capture immediately before click.
        for lag,capture,budget in ((.040,.008,13),(.320,.008,50),
                                   (.530,.008,70),(.530,.025,54),(.830,.065,61)):
            with self.subTest(lag=lag,capture=capture):
                api=Replay(lag,capture)
                api.run()
                full=[t for t,w in api.captures if w==1920]
                self.assertLessEqual(len(full),budget)
                self.assertEqual(len(api.refresh),7)
                self.assertEqual([t for t,w in api.captures if w==1313],api.refresh)
                for start,end in zip(api.refresh,api.refresh[1:]):
                    self.assertGreaterEqual(end-start,.140-1e-8)
                    new=[t for t in full if start+lag-1e-8<=t<end]
                    self.assertGreaterEqual(len(new),2)
                    self.assertGreaterEqual(new[-1]-new[0],.035-1e-8)
                if lag==.040:
                    self.assertLess(np.median(np.diff(api.refresh)),.145)

    def test_speed_changes_do_not_skip_a_deal(self):
        lags=[.530,.530,.040,.320,.830,.110]
        api=Replay()
        click=api.click
        def adjust(x,y):
            if len(api.refresh)<len(lags):
                api.lag=lags[len(api.refresh)]
            click(x,y)
        api.click=adjust
        api.run()
        self.assertEqual(len(api.refresh),7)
        for lag,elapsed in zip(lags,np.diff(api.refresh)):
            self.assertGreaterEqual(elapsed,max(.140,lag+.035)-1e-8)
            self.assertLess(elapsed,lag+.170)

    def test_early_final_capture_is_rechecked_after_deadline(self):
        api=Replay(.040,.008)
        api.limit=4
        finals=[]
        grab=api.grab
        def accelerate(rect):
            if rect[2]==1313 and len(api.refresh)==2:
                api.capture=.001
                shot=grab(rect)
                finals.append(api.now-api.refresh[-1])
                return shot
            return grab(rect)
        def match(shot,*args):
            if len(finals)>=2:
                return core.MatchResult(.99,95,150,0,24,24)
            return core.MatchResult()
        api.grab=accelerate
        api.run(match)
        self.assertLess(finals[0],.140)
        self.assertGreaterEqual(finals[1],.140)
        self.assertEqual(api.clicks,[(1797,725)]*2+[(468,962)]*2)

    def test_foreground_loss_during_overlap_cancels_click(self):
        api=Replay(.040,.008)
        grab=api.grab
        def lose_focus(rect):
            if rect[2]==1313 and len(api.refresh)==2:
                api.active=False
            return grab(rect)
        api.grab=lose_focus
        with self.assertRaisesRegex(AssertionError,'前台'):
            api.run()
        self.assertEqual(api.clicks,[(1797,725)]*2)

    def test_stop_always_releases_native_buffers(self):
        api=Replay()
        api.limit=1
        with patch.object(shop_recovery,'release_captures') as close:
            api.run()
            close.assert_called_once_with()


@unittest.skipUnless(sys.platform=='win32','Windows GDI')
class Scratch218(unittest.TestCase):
    def setUp(self):
        import shop_capture
        self.sc=shop_capture
        self.sc.release_captures()
        self.addCleanup(self.sc.release_captures)

    def test_reuse_is_bounded_and_returns_independent_frames(self):
        sc=self.sc
        with sc.surface(None,160,100) as (source,view):
            view[:]=[8,9,10,255]
            with patch.object(sc,'_MemoryDC',wraps=sc._MemoryDC) as created, \
                    patch.object(sc,'_DeleteDC',wraps=sc._DeleteDC) as closed:
                first=sc._capture_rect(source,(0,0,160,100))
                view[:]=[33,22,11,0]
                second=sc._capture_rect(source,(0,0,160,100))
                self.assertEqual(created.call_count,1)
                self.assertFalse(np.shares_memory(first,second))
                sc._capture_rect(source,(1,2,60,40))
                sc._capture_rect(source,(3,4,70,30))
                self.assertEqual(created.call_count-closed.call_count,2)
                sc.release_captures()
                self.assertEqual(created.call_count,closed.call_count)
        self.assertTrue(np.all(first==[10,9,8]))
        self.assertTrue(np.all(second==[11,22,33]))

    def test_capture_failure_clears_cached_handles(self):
        sc=self.sc
        with sc.surface(None,40,30) as (source,view):
            sc._capture_rect(source,(0,0,40,30))
            with patch.object(sc,'_Copy',return_value=False):
                with self.assertRaises(OSError):
                    sc._capture_rect(source,(0,0,20,20))
            self.assertFalse(sc._local.buffers)
