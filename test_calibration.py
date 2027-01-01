"""格位校正、模型推理和配置往返。"""
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

import bench_editor
import core
import reward_bench as rb
from test_reward import scene


class Calibration(unittest.TestCase):
    def test_defaults_occupied(self):
        config = core.ClickerConfig(reward_boxes=[list(b) for b in rb.DEFAULT_BOXES])
        self.assertEqual(config.clone().reward_boxes,config.reward_boxes)
        rb.validate_boxes(config.reward_boxes)
        for size in [(1920,1080),(2560,1440)]:
            layout = rb.Layout((25,39),size,rb.DEFAULT_BOXES)
            api=Mock()
            def grab(box):
                x,y,w,h=box
                l,t,_,_=rb.Layout(layout.origin, size).bounds()
                frame=scene([0,2,7,9],size)
                return cv2.copyMakeBorder(frame,0,10,0,20,cv2.BORDER_REPLICATE)[y-t:y-t+h,x-l:x-l+w]
            api.grab=grab
            self.assertEqual(layout.capture(api).occupied,{0,2,7,9})

    def test_adjusted_screen_position(self):
        boxes=list(rb.DEFAULT_BOXES)
        x,y,w,h=boxes[2]
        boxes[2]=(x+10,y-6,w+2,h)
        rb.validate_boxes(boxes)
        layout=rb.Layout((100,200),(1920,1080),tuple(boxes))
        self.assertEqual(layout.target(2),(100+x+10+62,200+y-6+101))

    def test_invalid_boxes(self):
        with self.assertRaises(ValueError): rb.validate_boxes(rb.DEFAULT_BOXES[1:])
        with self.assertRaises(ValueError): rb.validate_boxes(rb.DEFAULT_BOXES[::-1])

    def test_model_empty(self):
        frame=np.zeros((1080,1920,3),np.uint8)
        boxes,hits=bench_editor.detect(frame,Path(__file__).parent/'assets'/'bench_yolo.onnx')
        self.assertFalse(hits)
        self.assertEqual(tuple(boxes),rb.DEFAULT_BOXES)


if __name__ == '__main__':
    unittest.main()
