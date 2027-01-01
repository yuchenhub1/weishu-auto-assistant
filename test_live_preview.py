from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import core
import live_preview


class PreviewTests(unittest.TestCase):
    def test_money_and_missing_regions(self):
        with np.load(Path(__file__).parent/'tests/funds.npz') as z:
            rgb=np.pad(z['preview'],((2,2),(0,0),(0,0)))
        cfg=core.ClickerConfig(money_region_left=0,money_region_top=2,
                               money_region_width=45,money_region_height=23)
        result=live_preview.inspect(rgb,cfg)
        self.assertEqual(set(result),{'money','coins','shop','bench','next'})
        self.assertTrue(result['money'].startswith('49'))
        self.assertEqual(result['coins'],'未标定')

    def test_unknown_ui_not_treated_as_shop(self):
        rgb=np.zeros((1080,1920,3),np.uint8)
        cfg=core.ClickerConfig(region_left=361,region_top=800,region_width=1313,region_height=279)
        result=live_preview.inspect(rgb,cfg)
        self.assertIn('等待',result['next'])

    def test_reward_before_purchase(self):
        rgb=np.zeros((1080,1920,3),np.uint8)
        cfg=core.ClickerConfig(region_left=361,region_top=800,region_width=1313,region_height=279)
        with patch.object(core,'find_reward_option_centers',return_value=[(0,1)]*3):
            self.assertIn('晋升奖励',live_preview.inspect(rgb,cfg)['next'])
