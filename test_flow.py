"""Replay purchase, obscured promotion, nested reward and recovery with no input APIs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

import core
from front_library import Match
import reward_bench as bench
import reward_flow as flow
import test_reward
import viewport


def snapshot(slots):
    s=bench.inspect(test_reward.scene(slots))
    for pos,model in slots.items():
        s.hits[pos]=Match(str(model),model,15,.4)
    return s


class Merges(unittest.TestCase):
    def test_same_position_and_new_position(self):
        old=snapshot({0:3,2:4,7:4})
        for target in (2,7,6):
            new=snapshot({0:3,target:4})
            self.assertEqual(flow.candidate(old,new),(target,True))

    def test_reject_replacement_missing_evidence_or_multiple_changes(self):
        old=snapshot({0:3,2:4,7:4})
        for current in ({0:5,2:4},{0:3,2:3},{0:3,4:7,8:4},{2:4}):
            self.assertIsNone(flow.promoted(old,snapshot(current)))
        new=snapshot({0:3,2:4})
        new.hits[2]=Match("4",4,8,.3)
        self.assertIsNone(flow.promoted(old,new))
        new.hits.clear()
        self.assertIsNone(flow.promoted(old,new))
        self.assertIsNone(flow.promoted(snapshot({0:3,1:3,2:3}),snapshot({0:3,1:3})))

    def test_recover_only_post_purchase_pair(self):
        raw=snapshot({0:2,4:2,8:6})
        middle=snapshot({1:2,8:6})
        missing=bench.inspect(np.zeros_like(test_reward.scene([])))
        history=flow.Purchase(bench.Layout((0,0),(1920,1080)),raw)
        e=flow.Episode(())
        history.observe(middle)
        self.assertIsNone(flow.baseline(e,missing,missing,history,None,lambda:False))
        history.observe(snapshot({1:2,8:6}))
        result=flow.baseline(e,missing,missing,history,None,lambda:False)
        self.assertEqual(result.occupied,{1,8})
        self.assertEqual(e.elites,{1})
        self.assertIsNone(flow.baseline(e,missing,snapshot({0:3}),history,None,lambda:False))
        self.assertFalse(history.valid(bench.Layout((1,1),(1920,1080))))
        history.started-=30
        self.assertFalse(history.valid(history.layout))

    def test_stationary_ambiguous_background_is_not_a_target(self):
        a=snapshot({0:1})
        b=snapshot({0:1,2:2})
        a.empty=a.empty-{4}
        b.empty=b.empty-{4}
        self.assertEqual(bench.added(a,b),2)
        b.gray[:,510:590]=0
        self.assertIsNone(bench.added(a,b))
        self.assertIsNone(bench.added(a,snapshot({0:1,4:2})))

    def test_partial_match(self):
        old=snapshot({0:1})
        x=snapshot({0:1})
        # Dark and light areas on an actual character retain local contrast.
        old.bodies[0][:] = np.random.default_rng(11).integers(0,255,old.bodies[0].shape,dtype=np.uint8)
        x.bodies[0][:] = old.bodies[0]
        x.bodies[0][:30]=0
        self.assertTrue(bench.partial_match(old,x,0))
        x.bodies[0][:60]=0
        self.assertFalse(bench.partial_match(old,x,0))


def selection_panel(frame):
    # Simulate camera movement and a visible open card. Simply removing one
    # sprite on a flat board is not sufficient confirmation of a selection.
    result=np.roll(frame,(-40,-200),axis=(0,1))
    result[:,:320]=(45,60,77)
    return result


class Integration(unittest.TestCase):
    def setUp(self):
        case=test_reward.Workflow()
        case.setUp()
        self.case=case
        self.api=case.b
        self.engine=case.engine
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine.diagnostic_root=Path(self.temp.name)
        self.engine.front_library=Mock()
        self.engine.front_library.match.return_value=Match("测试",3,15,1.)

    def test_failure_record(self):
        self.api.new=self.api.old
        self.case.handle()
        r=self.engine.latest_report
        self.assertFalse(r['success'])
        self.assertIn("未看到新增",r['reason'])
        self.assertEqual(len(list(Path(r['path']).glob("*.png"))),4)
        self.assertEqual(self.api.keys,[])

    def test_pre_capture_and_obscured_panel(self):
        self.api.old=test_reward.scene([1,3])
        self.engine._remember_purchase(self.case.cfg)
        self.api.old=test_reward.scene([1])
        for _ in range(2):
            self.engine._observe_purchase(self.case.cfg)
        restored=self.api.old
        self.api.old=np.zeros_like(restored)
        self.api.new=test_reward.scene([1,4])
        def sold(key):
            self.api.keys.append(key)
            self.api.old=restored
        self.api.key_tap=sold
        grab=self.api.grab
        def panel(box):
            if box==self.api.layout.bounds() and len(self.api.clicks)==3 and not self.api.keys:
                return selection_panel(self.api.new)
            return grab(box)
        self.api.grab=panel
        self.case.handle()
        self.assertEqual(self.api.clicks[2:],[self.api.layout.target(4)])
        self.assertEqual(self.api.keys,[88])
        self.assertTrue(self.engine.latest_report["success"])
        self.assertEqual(self.engine.latest_report["elites"],[2])
        self.assertIn("early",self.engine.latest_report["frames"])
        self.assertFalse(self.engine.latest_report["path"])

    def test_auto_merge_and_followup(self):
        for chain in (False,True):
            with self.subTest(chain=chain):
                self.api.clicks.clear()
                self.api.keys.clear()
                api=self.api
                reward=api.reward.copy()
                reward[95:,:,:]=150
                def grab(box):
                    n,k=len(api.clicks),len(api.keys)
                    if box!=api.layout.bounds():
                        if n<2:return api.reward
                        if chain and n<4:return reward
                        return api.shop
                    if n<2:return test_reward.scene([0,1])
                    if k==int(chain)+1:return test_reward.scene([])
                    frame=test_reward.scene(([1,4] if n>=4 and k==0 else [1]) if chain else [3])
                    if (chain and (n,k) in ((5,0),(6,1))) or (not chain and n==3):
                        return selection_panel(frame)
                    return frame
                api.grab=grab
                self.case.handle()
                self.assertEqual(api.keys,[88]*(1+int(chain)))
                self.assertEqual(api.clicks[-1],api.layout.target(1 if chain else 3))
                if chain:self.assertEqual(api.clicks[-2],api.layout.target(4))

    def test_no_new_rank_evidence(self):
        self.api.old=test_reward.scene([1,2])
        self.api.new=test_reward.scene([1])
        self.case.handle()
        self.assertFalse(self.api.keys)
        self.assertIn("原位",self.engine.latest_report["reason"])

    def test_unknown_auto_merge_does_not_sell(self):
        self.api.old=test_reward.scene([1,2])
        self.api.new=test_reward.scene([1])
        self.engine.front_library=None
        self.case.handle()
        self.assertFalse(self.api.keys)


class Resolution(unittest.TestCase):
    def test_mapping_roundtrip_bounds_and_drag(self):
        for size in [(1280,720),(1366,768),(1600,900),(1920,1080),(2560,1440),(3840,2160)]:
            api=Mock()
            api.client_origin.return_value=(-500,30)
            api.client_size.return_value=size
            api.grab.side_effect=lambda b: np.full((b[3],b[2],3),128,np.uint8)
            v=viewport.Scaled(api,"game",(1920,1080))
            loc=(-500+1801,30+724)
            dst=v.physical(*loc)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(v.logical(*dst),loc)),1)
            v.click(*loc)
            api.click.assert_called_once_with(*dst)
            v.drag(*loc,*loc,adjust_target=lambda:loc)
            self.assertEqual(api.drag.call_args.kwargs['adjust_target'](),dst)
            self.assertEqual(v.grab((-500+1788,30+808,44,26)).shape,(26,44,3))
            with self.assertRaises(RuntimeError):v.click(-501,100)
            api.client_size.return_value=(1100,700)
            with self.assertRaises(RuntimeError):v.key_tap(88)
            self.assertFalse(api.key_tap.called)
