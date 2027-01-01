"""Focused regression cases for the V2.17 maintenance build. No device access."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch,Mock

import numpy as np
from PIL import Image

import core, sale_wait, test_last_coin, test_reward, reward_bench as bench, test_v212


class TemplateSafety(unittest.TestCase):
    def test_no_spurious_peak_from_black_alpha_or_colored_crop(self):
        rng=np.random.default_rng(5)
        shot=rng.integers(0,255,(279,1312,3),np.uint8)
        for mode,color in [('RGB',(24,24,24)),('RGB',(220,85,12)),('RGBA',(190,190,0,0))]:
            with self.subTest(mode=mode,color=color), TemporaryDirectory() as tmp:
                f=Path(tmp)/'自定义图.png'
                Image.new(mode,(95,41),color).save(f)
                with self.assertRaisesRegex(ValueError,'纯色'):
                    core.load_template(f)
                t=core.TemplateImage('blank',np.full((41,95,3),color[:3],np.uint8))
                self.assertEqual(core.best_match(shot,[t]).template_index,-1)
                self.assertEqual(core.match_purchase(shot,t).score,0.)
                self.assertFalse(core.find_template_matches(shot,[t]))
                self.assertFalse(any(h.score for h in core.match_reward_options(
                    shot,[t],[(760,31),(979,31),(1198,31)])))

    def test_real_signal_passes(self):
        with TemporaryDirectory() as tmp:
            rgb=np.zeros((80,100,3),np.uint8)
            rgb[5:26,4:18]=(100,30,20)
            f=Path(tmp)/'有图案.png'
            Image.fromarray(rgb).save(f)
            self.assertGreater(core.match_one(rgb,core.load_template(f)).score,.99)


class RetryBudget(unittest.TestCase):
    def setUp(self):
        self.case=f=test_last_coin.LastCoin()
        f.setUp()
        f.cfg.coin_fast_drag=True
        f.b.grab_shop=f.visible
        self.orig=f.b.drag
        self.tries=Counter()
        self.miss=1
        def drag(*args,**kwargs):
            self.orig(*args,**kwargs)
            i=f.b.moves[-1][0]
            self.tries[i]+=1
            if self.tries[i]<=self.miss:
                f.b.coins.add(i)
        f.b.drag=drag

    def test_one_miss_each_in_a_full_bar(self):
        f=self.case
        f.b.coins=set(range(5))
        self.assertTrue(f.run_drag())
        self.assertEqual(self.tries,Counter({i:2 for i in range(5)}))
        self.assertEqual(f.e._fund_guard.coin.call_count,5)
        self.assertFalse(f.b.clicks or f.b.coins)

    def test_one_stuck_coin_does_not_exhaust_all_slots(self):
        self.miss=10
        with self.assertRaisesRegex(RuntimeError,'重复投放失败'):
            self.case.run_drag()
        self.assertEqual(len(self.case.b.moves),4)
        self.case.e._fund_guard.coin.assert_not_called()

    def test_no_retries_after_deadline(self):
        with patch('core.time.perf_counter',side_effect=[0.,33.]):
            with self.assertRaisesRegex(RuntimeError,'超时'):
                self.case.run_drag()
        self.assertFalse(self.case.b.moves or self.case.b.clicks)


class SelectionSafety(unittest.TestCase):
    def setUp(self):
        self.cfg=test_v212.settings()
        self.b=test_v212.Shop()
        self.e=core.Engine(self.cfg,self.b)
        self.e.session=Mock()
        self.waits=[]
        self.e._stop_event.wait=lambda d:self.waits.append(d) or False
        self.layout=self.b.layout

    def test_duplicate_focus_stays_inside_authorized_cell(self):
        for slot in (0,3,9):
            self.b.grab=Mock(side_effect=lambda box: np.zeros((box[3],box[2],3),np.uint8))
            def match(rgb,*_):
                h,w=rgb.shape[:2]
                return core.BodyMatch(16,20,w//2,h//2)
            with patch('core.find_body_match',side_effect=match):
                m,box=self.e._owned_body(self.cfg,Mock(),self.layout,slot)
            self.assertEqual(self.layout.sale_center(box[0]+m.x,box[1]+m.y),self.layout.target(slot))
            self.assertLess(box[2],200)
            self.assertEqual(self.b.grab.call_count,1)

    def test_duplicate_search_rejects_spill_into_neighbour(self):
        self.b.grab=Mock(side_effect=lambda box:np.zeros((box[3],box[2],3),np.uint8))
        with patch('core.find_body_match',return_value=core.BodyMatch(20,20,0,100)):
            m,_=self.e._owned_body(self.cfg,Mock(),self.layout,3)
        self.assertLess(m.inliers,self.cfg.sell_min_inliers)
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_early_check_requires_stability_and_matching_title(self):
        old=self.layout.capture(self.b)
        x,y,w,h=self.layout.bounds()
        self.b.frame[y:y+h,x:x+w]=np.roll(test_reward.scene(self.b.held),-180,axis=1)
        with patch('sale_identity.inspect',return_value=Mock(name='title')) as observe:
            observe.return_value.name='忍冬'
            self.assertTrue(sale_wait.after_selection(self.e,self.cfg,self.layout,old,'忍冬'))
            self.assertAlmostEqual(sum(self.waits),.5)
            self.waits.clear()
            self.assertTrue(sale_wait.after_selection(self.e,self.cfg,self.layout,old,'摆渡人'))
            self.assertAlmostEqual(sum(self.waits),1.)
            self.waits.clear()
            self.cfg.sell_after_select_ms=1500
            self.assertTrue(sale_wait.after_selection(self.e,self.cfg,self.layout,old,'忍冬'))
            self.assertEqual(self.waits,[1.5])
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_incomplete_early_capture_never_releases_input(self):
        old=self.layout.capture(self.b)
        self.b.grab=Mock(return_value=np.zeros((100,100,3),np.uint8))
        with self.assertRaisesRegex(RuntimeError,'完整游戏画面'):
            sale_wait.after_selection(self.e,self.cfg,self.layout,old,'忍冬')
        self.assertFalse(self.b.keys or self.b.clicks)

    def test_refresh_stats_preserve_full_history(self):
        for data in ([161.1],[170.,400.,160.,200.,160.], [155.2,162.4,171.9]*50000):
            count,mid,p95=core._interval_summary(Counter(data))
            self.assertEqual(count,len(data))
            np.testing.assert_allclose([mid,p95],np.percentile(data,[50,95]))


class ShopCursorSafety(unittest.TestCase):
    def replay(self):
        from test_refresh217 import Replay
        api=Replay()
        api.cfg.template_kind=['operator']
        api.limit=2
        api.pointer=(1074,1028)
        api.cursor_pos=lambda:api.pointer
        api.moves=[]
        def move(x,y):
            api.pointer=(x,y)
            api.moves.append((api.now,x,y))
        api.move_cursor=move
        return api

    def test_uncovered_card_supersedes_refresh(self):
        api=self.replay()
        def match(*_):
            if api.moves:
                self.assertGreaterEqual(api.now-api.moves[0][0],.065)
                return core.MatchResult(.99,710,208,0,24,24)
            return core.MatchResult()
        with patch('run_session.Session.reconcile'), patch('run_session.Session.buy'), \
                patch.object(api.engine,'_remember_purchase'):
            api.run(match)
        self.assertEqual(len(api.moves),1)
        self.assertEqual(api.clicks,[(1083,1020)]*2)

    def test_no_delay_when_clear_or_already_bought(self):
        api=self.replay()
        box=api.engine.screen_geometry()[0]
        self.assertFalse(api.engine._clear_shop_cursor(api.cfg,api.layout,box,{3}))
        api.pointer=(1797,725)
        api.run()
        self.assertEqual(api.moves,[])
        self.assertEqual(api.clicks,[(1797,725)]*2)

    def test_stop_and_blocked_move_both_veto_refresh(self):
        for stop in (False,True):
            api=self.replay()
            def move(x,y):
                api.moves.append((x,y))
                if stop:api.engine.request_stop()
            api.move_cursor=move
            with patch('run_session.Session.reconcile'):
                if stop:api.run()
                else:
                    with self.assertRaisesRegex(AssertionError,'鼠标仍挡住'):
                        api.run()
            self.assertEqual(len(api.moves),1)
            self.assertFalse(api.clicks)

    def test_scaled_window_offset_and_lost_focus(self):
        import viewport
        api=self.replay()
        api.layout=bench.Layout((210,110),(1280,720))
        backend=viewport.Scaled(api,api.cfg.target_window,(1920,1080))
        api.engine.backend=backend
        layout=api.engine._reward_layout(api.cfg)
        box=api.engine.screen_geometry()[0]
        api.pointer=backend.physical(210+1074,110+1028)
        api.active=False
        with self.assertRaises(core.RewardSaleInterrupted):
            api.engine._clear_shop_cursor(api.cfg,layout,box,set())
        self.assertFalse(api.moves)
        api.active=True
        self.assertTrue(api.engine._clear_shop_cursor(api.cfg,layout,box,set()))
        self.assertEqual(api.pointer,backend.physical(*layout.point(1530,430)))
        self.assertFalse(api.clicks)

