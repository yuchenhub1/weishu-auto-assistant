"""五区识别和资金框回归测试，不调用实际游戏。"""
import unittest
from pathlib import Path
import numpy as np
import cv2
import regions
import core


class Regions(unittest.TestCase):
    def test_model_blank(self):
        data=np.zeros((1080,1920,3),np.uint8)
        boxes,_=regions.detect(data,Path(__file__).parent/'assets'/'regions_yolo.onnx')
        self.assertEqual(boxes,[None]*5)

    def test_reserve_two_digits(self):
        for k in (1.,4/3):
            for text in ('6','21','34','88'):
                img=np.zeros((80,200,3),np.uint8)
                color=(255,199,0)
                cv2.rectangle(img,(32,19),(168,61),color,2)
                for dx,dy in ((-42,0),(-48,7),(-36,7)):
                    cv2.circle(img,(100+dx,39+dy),5,color,-1)
                for i,ch in enumerate(text):
                    x=100-8*len(text)+16*i
                    cv2.putText(img,ch,(x,49),cv2.FONT_HERSHEY_SIMPLEX,.82,color,2,cv2.LINE_AA)
                scaled=cv2.resize(img,None,fx=k,fy=k)
                box=regions.money_region(scaled,k,100*k,40*k)
                self.assertIsNotNone(box,text)
                l,t,r,b=box
                self.assertGreaterEqual(r-l,round(43*k))
                self.assertGreater(l,70*k)
                self.assertGreater(t,22*k)
                self.assertLess(b,59*k)

    def test_manual_too_narrow(self):
        rects=list(regions.REFERENCE)
        regions.validate(rects,(1920,1080))
        rects[4]=(1802,810,1819,832)
        with self.assertRaisesRegex(ValueError,'两位'):
            regions.validate(rects,(1920,1080))

    def test_config(self):
        c=core.ClickerConfig(refresh_box_size=[194,61],follow_money_digits=True)
        self.assertTrue(c.clone().follow_money_digits)
        self.assertEqual(c.clone().refresh_box_size,[194,61])
        self.assertFalse(core.ClickerConfig.from_dict({}).follow_money_digits)


if __name__=='__main__':
    unittest.main()
