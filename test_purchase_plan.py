import unittest
import numpy as np
import core
from purchase_plan import Planner


class PurchasePlanTests(unittest.TestCase):
    def setUp(self):
        self.plan=Planner([0,2,3])
        rng=np.random.default_rng(180)
        self.templates=[core.TemplateImage(str(i),rng.integers(0,256,(20,30,3),dtype=np.uint8))
                        for i in range(4)]
        self.shot=np.zeros((80,240,3),np.uint8)
        for i,tpl in enumerate(self.templates):
            self.shot[10:30,60*i:60*i+30]=tpl.rgb
        # Give operator 2 the weakest score; operator 3 is stronger.
        self.shot[10:11,120:150]=120
        self.shot[10:12,180:210]=128

    def choose(self,indices,counts,full=False,priority=None):
        return self.plan.choose(self.shot,self.templates,indices,counts,full,.85,priority)

    def test_pair_beats_score_and_priority(self):
        result=self.choose(range(4),{2:2,3:1},priority={0:100})
        self.assertEqual((result.template_index,result.center),(2,(135,20)))

    def test_affordability_and_cycle_subset(self):
        self.assertEqual(self.choose([0,3],{2:2,3:1}).template_index,3)
        self.assertEqual(self.choose([3,0],{2:2,3:1},priority={0:5}).template_index,0)
        self.assertEqual(self.choose([0],{2:2,3:1}).template_index,0)
        self.assertEqual(self.choose([],{2:2,3:1}).template_index,-1)

    def test_unmatched_pair_falls_back(self):
        self.shot[:,120:150]=0
        self.assertEqual(self.choose([2,3],{2:2,3:1}).template_index,3)
        self.assertLess(self.choose([2,3],{2:2,3:1},True).score,.85)

    def test_equipment_not_blocked(self):
        self.assertEqual(self.choose(range(4),{2:1,3:3},True).template_index,1)
        Planner([]).check_refresh([1],{},True)

    def test_no_unknown_or_elite_in_full_bench(self):
        self.assertEqual(self.choose([0,2,3],{0:3,3:1},True).template_index,-1)
        with self.assertRaisesRegex(RuntimeError,'已满'):
            self.plan.check_refresh([0,1,3],{2:2},True)
        self.plan.check_refresh([0,1,2,3],{2:2},True)

    def test_click_waits_for_confirmation(self):
        r=self.choose(range(4),{2:2},True)
        self.plan.clicked(r,True,self.shot)
        with self.assertRaises(RuntimeError):
            self.choose(range(4),{2:2},True)
        with self.assertRaises(RuntimeError):
            self.plan.check_refresh(range(4),{2:2},True)
        self.plan.confirmed()
        self.assertEqual(self.choose(range(4),{3:2},True).template_index,3)
