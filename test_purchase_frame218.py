"""Offline independent purchase-frame integration and mapping regressions."""
import unittest
from unittest.mock import Mock

import numpy as np

from bench_short_purchase import Trial, BOX
from reward_bench import Layout
import viewport


class PurchaseFrame(unittest.TestCase):
    def test_physical_union_preserves_both_scaled_crops(self):
        for size in ((1280,720), (1908,1073), (1920,1080), (2560,1440)):
            with self.subTest(size=size):
                origin=(-1370,20)
                x,y=origin
                layout=Layout(origin,(1920,1080))
                row=(x+BOX[0],y+BOX[1],*BOX[2:])
                raw=Mock()
                raw.client_size.return_value=size
                raw.client_origin.return_value=origin
                rgb=np.random.default_rng(42).integers(0,256,(*size[::-1],3),dtype=np.uint8)
                def capture(rect):
                    a,b,w,h=rect
                    return rgb[b-y:b-y+h,a-x:a-x+w].copy()
                raw.grab_shop=Mock(side_effect=capture)
                view=viewport.for_window(raw,'game',(1920,1080))
                verify=viewport.purchase_frame(view,layout,row)
                self.assertEqual(raw.grab_shop.call_count,1)
                a,b,w,h=raw.grab_shop.call_args.args[0]
                self.assertLess(w*h,size[0]*size[1]//2)
                for box in (row,layout.bounds()):
                    np.testing.assert_array_equal(verify.grab(box),view.grab_shop(box))
                with self.assertRaises(ValueError):
                    verify.grab((x,y,32,10))

    def test_incomplete_or_outside_images_stop(self):
        raw=Mock()
        layout=Layout((0,0),(1920,1080))
        raw.grab_shop.return_value=np.zeros((15,15,3),dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            viewport.purchase_frame(raw,layout,BOX)
        with self.assertRaises(ValueError):
            viewport.purchase_frame(raw,layout,(-1,800,1313,279))

    def test_buy_only_after_fresh_verification_and_inventory_evidence(self):
        for reserve in (False,True):
            case=Trial('fixed',140,200,reserve=reserve)
            self.assertEqual(case.play(),'confirmed')
            self.assertEqual(len(case.events),2)
            observed=[rect for _,state,rect in case.observations if state=='hit']
            self.assertEqual(len(observed),3 if reserve else 2)
            if reserve:
                self.assertGreaterEqual(case.funds_reads,3)
            self.assertEqual(observed[0],(0,0,1920,1080))
            self.assertEqual(observed[-1],(280,579,1394,500))

    def test_changed_card_reward_lost_focus_money_or_stop_cannot_buy(self):
        for fault in ('swap','reward','focus','stop','funds'):
            with self.subTest(fault=fault):
                case=Trial('fixed',140,200,fault=fault)
                self.assertEqual(case.play(),'miss')
                self.assertEqual(case.events,[])

    def test_vanished_card_is_never_clicked(self):
        case=Trial('fixed',140,33)
        self.assertEqual(case.play(),'miss')
        self.assertFalse(case.events)
