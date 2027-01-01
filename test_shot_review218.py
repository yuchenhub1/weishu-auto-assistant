"""Exercise the screenshot and startup decisions on the same in-memory frame."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import core
import game_ui
import screen_panel
import screen_test
import viewport
import workspace_ui
from test_refresh_transition import shot, resized


def config(mode, box):
    x,y,w,h = box
    return core.ClickerConfig(game_ui_mode=mode, relative_to_window=True, target_window='frozen',
        foreground_only=True,calibration_size=[1920,1080],click_x=1801,click_y=727,
        region_left=x,region_top=y,region_width=w,region_height=h,
        bench_region_left=273,bench_region_top=589,bench_region_width=1230,bench_region_height=192)


class Review(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('screen_test._bench'))
        self.enterContext(patch('screen_test._equipment'))

    def compare(self, rgb, cfg, allowed):
        original = cfg.region_tuple()
        result = screen_test.analyze(rgb,cfg)
        self.assertEqual(result.state,'普通商店')
        view = viewport.Scaled(screen_test._FrozenClient(rgb),'frozen',tuple(cfg.calibration_size))
        virtual = view.grab((0,0,*view.reference))
        if allowed:
            game_ui.resolve(virtual,cfg.game_ui_mode,original)
        else:
            with self.assertRaises(RuntimeError):
                game_ui.resolve(virtual,cfg.game_ui_mode,original)
        panel = SimpleNamespace(closed=False,busy=False,editing=False,result=result,
                                source=rgb,app=Mock(),close=Mock())
        self.assertTrue(screen_panel.Panel.can_edit(panel))
        screen_panel.Panel.accept(panel)
        self.assertEqual(panel.app.ui.finish_scan.called,allowed)
        self.assertEqual(panel.close.called,allowed)
        self.assertEqual(cfg.region_tuple(),original)
        if not allowed:
            workspace = SimpleNamespace(report=result,ready=True,warming=False,pending=True,show=Mock())
            workspace_ui.Workspace.finish_scan(workspace)
            self.assertTrue(workspace.pending)
            workspace.show.assert_called_once_with('welcome')
        return result

    def test_fixed_100_and_auto_keep_mismatches_editable(self):
        for mode in ('100','auto'):
            with self.subTest(mode=mode):
                self.compare(shot(100),config(mode,(362,800,1312,279)),False)
                self.compare(shot(100),config(mode,(203,769,1457,311)),True)
        self.compare(shot(90),config('100',(362,800,1312,279)),False)

    def test_physical_rounding_near_the_100_percent_limit(self):
        for width,left,allowed in ((1120,242,False),(1280,241,True),
                                   (1600,159,True),(2240,242,False)):
            with self.subTest(width=width,left=left):
                self.compare(resized(shot(100),width),config('100',(left,769,1457,311)),allowed)

    def test_disabled_adaptation_previews_existing_manual_box(self):
        cfg = config('off',(145,800,1312,279))
        result = self.compare(shot(90),cfg,True)
        cards = [m.box for m in result.marks if m.lane=='card']
        self.assertEqual((cards[0][0],cards[-1][2]),(145,1457))
        self.assertTrue(any('原标定框' in line for line in result.warnings))
        self.compare(shot(90),config('auto',cfg.region_tuple()),False)

    def test_fixed_mode_requires_a_complete_client(self):
        cfg = config('100',(203,769,1457,311))
        for h,w in ((1080,1600),(720,1024),(270,480)):
            img = np.zeros((h,w,3),np.uint8)
            with self.assertRaises(ValueError):
                screen_test.analyze(img,cfg)
            self.assertIsNone(game_ui.resolve(img,'100',cfg.region_tuple()))
        crop = shot(100)[769:,203:1660]
        result = screen_test.analyze(crop,cfg)
        self.assertEqual(result.state,'仅商店裁图')
        panel = SimpleNamespace(closed=False,busy=False,editing=False,result=result,source=crop)
        self.assertFalse(screen_panel.Panel.can_edit(panel))
        self.assertIsNone(game_ui.resolve(crop,'100',cfg.region_tuple()))


if __name__ == '__main__':
    unittest.main()
