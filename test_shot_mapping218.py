"""Compare frozen screenshots with the runtime coordinate adapter. No window or files."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import auto_clicker
import core
import game_ui
import regions
import reward_bench
import screen_test
import viewport


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Mapping(unittest.TestCase):
    def test_regions_use_exact_engine_edges_and_resampling(self):
        for reference,actual in (((1920,1080),(1120,630)), ((1600,900),(1760,990)),
                                 ((1280,720),(1408,792)), ((1920,1080),(1280,720))):
            cfg = core.ClickerConfig(relative_to_window=True, calibration_size=list(reference))
            rgb = np.random.default_rng(7).integers(0,256,(*actual[::-1],3),dtype=np.uint8)
            engine = viewport.Scaled(screen_test._FrozenClient(rgb),'frozen',reference)
            for i,prefix in ((0,'region'),(1,'bench_region'),(2,'coin_region'),(4,'money_region')):
                with self.subTest(reference=reference,actual=actual,region=i):
                    x,y,r,b = regions.scale_rect(regions.REFERENCE[i],*reference)
                    configured = (x,y,r-x,b-y)
                    for name,v in zip(('left','top','width','height'),configured):
                        setattr(cfg,prefix+'_'+name,v)
                    box = screen_test._boxes(cfg,*actual)[i]
                    self.assertEqual(box,(*engine.physical(x,y),*engine.physical(r,b)))
                    source,region = screen_test._source_region(rgb,cfg,box,configured)
                    self.assertIsInstance(source,viewport.Scaled)
                    np.testing.assert_array_equal(source.grab(region),engine.grab(configured))

    def test_rounding_cannot_hide_reference_overflow(self):
        rgb = np.zeros((540,960,3),np.uint8)
        cfg = core.ClickerConfig(relative_to_window=True, calibration_size=[1920,1080],
            region_left=362,region_top=800,region_width=1312,region_height=281,
            click_x=-1,click_y=720)
        result = screen_test.Result(game_ui.detect(rgb),'auto',None)
        boxes = screen_test._calibration(rgb,cfg,[None]*5,result)
        self.assertIsNone(boxes[0])
        self.assertIsNone(result.refresh_point)
        self.assertTrue(any('检测区域标定超出' in s for s in result.warnings))
        self.assertTrue(any('刷新标定点超出' in s for s in result.warnings))

    def test_bench_origin_once_and_existing_reference(self):
        for relative,origin,size,reference in (
                (True,(105,66),(1920,1080),(1920,1080)),
                (False,(105,66),(1920,1080),(1280,720)),
                (True,(-640,40),(1920,1080),()),
                (True,(0,0),(1280,720),(1920,1080))):
            with self.subTest(relative=relative,origin=origin,reference=reference):
                app = SimpleNamespace(root=None,reward_boxes=[],var_relative=Value(relative),
                    var_bench_region=Value(''),calibration_size=list(reference),
                    bench_status=Value(''),_save_config_silent=Mock(return_value=True),_log=Mock())
                with patch.object(auto_clicker.bench_editor,'Editor') as editor:
                    auto_clicker.AutoClickerApp._show_ten_editor(app,None,False,origin,size,None)
                    save = editor.call_args.args[4]
                    save(reward_bench.DEFAULT_BOXES)
                cfg = core.ClickerConfig(relative_to_window=relative)
                (cfg.bench_region_left,cfg.bench_region_top,cfg.bench_region_width,
                 cfg.bench_region_height) = core.parse_region_text(app.var_bench_region.get())
                target = reference if relative and reference else size
                expected = reward_bench.Layout(origin,target,reward_bench.DEFAULT_BOXES)
                self.assertEqual(cfg.bench_screen_region(origin),expected.bounds())
                self.assertEqual(app.calibration_size,list(reference))
                app.var_bench_region.set('270,570,1230,200')
                save(reward_bench.DEFAULT_BOXES)
                self.assertEqual(app.var_bench_region.get(),'270,570,1230,200')


if __name__ == '__main__':
    unittest.main()
