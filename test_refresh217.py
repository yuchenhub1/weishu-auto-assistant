"""Engine replay with an in-memory shop and a virtual clock. No OS inputs."""
import unittest
from unittest.mock import patch

import numpy as np

import core
import shop_recovery
from test_v212 import Shop, settings


class Replay(Shop):
    def __init__(self, lag=.110, capture=.008, interval=140):
        super().__init__()
        cfg=settings()
        cfg.fund_cycle=False
        cfg.templates=['A']
        cfg.template_kind=['equipment']
        cfg.money_templates=[]
        cfg.click_interval_ms=interval
        cfg.detect_interval_ms=80
        cfg.verify_delay_ms=0
        self.now=10.
        self.lag,self.capture=lag,capture
        self.refresh=[]
        self.captures=[]
        self.engine=core.Engine(cfg,self)
        self.cfg=self.engine.config
        self.engine._stop_event.wait=self.wait
        self.limit=7

    def clock(self):
        return self.now

    def wait(self,delay):
        self.now+=max(.001,delay)
        return self.engine._stop_event.is_set()

    def grab(self,rect):
        self.now+=self.capture
        if len(self.captures)>200:
            raise RuntimeError('replay did not terminate')
        self.captures.append((self.now,rect[2]))
        deal=len(self.refresh)-int(bool(self.refresh and self.now-self.refresh[-1]<self.lag))
        self.frame[800:1079,361:1674]=60 if deal%2==0 else 170
        return super().grab(rect).copy()

    def click(self,x,y):
        self.clicks.append((x,y))
        if y<800:
            self.refresh.append(self.now)
        if len(self.clicks)>=self.limit:
            self.engine.request_stop()
        self.now+=.016

    def run(self,match=lambda *args:core.MatchResult(),state=lambda rgb:'normal'):
        tpl=core.TemplateImage('A',np.zeros((24,24,3),np.uint8))
        with patch('time.perf_counter',self.clock), patch('shop_recovery.monotonic',self.clock), \
                patch('core.front_library.load',return_value=None), patch('core.load_templates',return_value=[tpl]), \
                patch('core.find_reward_option_centers',return_value=[]), patch('shop_recovery.state',side_effect=state), \
                patch('core.best_match',side_effect=match), patch('core.match_purchase',side_effect=match):
            self.engine.run()
        if self.engine.state.last_error:
            raise AssertionError(self.engine.state.last_error)


class Refresh217(unittest.TestCase):
    def test_deadlines_fresh_last_check_and_capture_budget(self):
        for lag,capture,interval,budget in ((.110,.008,140,20),(.110,.025,140,14),
                                             (.110,.065,140,13),(.040,.008,180,13)):
            with self.subTest(capture=capture,interval=interval):
                api=Replay(lag,capture,interval)
                api.run()
                self.assertEqual(len(api.refresh),7)
                self.assertGreaterEqual(min(np.diff(api.refresh))*1000,interval-1e-6)
                self.assertEqual([t for t,w in api.captures if w==1313],api.refresh)
                self.assertLessEqual(sum(w==1920 for t,w in api.captures),budget)

    def test_pause_during_final_capture_prevents_refresh(self):
        api=Replay()
        grab=api.grab
        def stop(rect):
            if rect[2]==1313:
                api.engine.request_stop()
            return grab(rect)
        api.grab=stop
        api.run()
        self.assertEqual(api.clicks,[])

    def test_expansion_waits_once_then_observes_two_normal_frames(self):
        api=Replay()
        api.limit=2
        api.run(state=iter(['collapsed','collapsed','normal','normal']))
        self.assertEqual(api.clicks,[(1801,1015),(1797,725)])
        full=[t for t,w in api.captures if w==1920]
        self.assertEqual(len(full),4)
        self.assertAlmostEqual(full[2]-full[1],.016+.180+api.capture)
        self.assertGreaterEqual(full[3]-full[2],.035)

    def test_resume_drops_pre_pause_candidate_and_requires_stability(self):
        api=Replay()
        rec=shop_recovery.Recovery()
        a=np.zeros((36,120),np.uint8)
        b=a+120
        with patch('shop_recovery.monotonic',api.clock):
            self.assertTrue(rec._watch(api.engine,a))
            rec.refreshed()
            self.assertFalse(rec._watch(api.engine,b))
            api.wait(2.)
            rec.resumed()
            self.assertFalse(rec._watch(api.engine,b))
            api.wait(.036)
            self.assertTrue(rec._watch(api.engine,b))
            self.assertEqual(rec.deal,1)
            rec.resumed()
            self.assertFalse(rec._watch(api.engine,a))
            api.wait(.036)
            self.assertFalse(rec._watch(api.engine,b))
            api.wait(.036)
            self.assertTrue(rec._watch(api.engine,b))

    def test_held_glow_does_not_hide_second_copy_or_repeat_on_failed_refresh(self):
        api=Replay(lag=5.)
        api.cfg.template_kind=['operator']
        api.cfg.single_trigger=False
        api.limit=6
        def match(shot,*args):
            for x in (95,315):
                if shot[150,x,0]:
                    return core.MatchResult(.99,x,150,0,24,24)
            return core.MatchResult()
        with patch('run_session.Session.reconcile'), patch('run_session.Session.buy'), \
                patch.object(api.engine,'_remember_purchase'):
            api.run(match)
        self.assertEqual(api.clicks,[(468,962)]*2+[(688,962)]*2+[(1797,725)]*2)

    def test_target_arrives_only_on_final_capture(self):
        api=Replay()
        api.limit=2
        def match(shot,*args):
            if len(api.captures)>1:
                return core.MatchResult(.99,95,150,0,24,24)
            return core.MatchResult()
        api.run(match)
        self.assertEqual(api.clicks,[(468,962)]*2)
