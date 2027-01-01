"""Dormant card options round-trip without blocking a valid active selection."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import core
import workspace_ui


def sample(name="a.png"):
    return core.ClickerConfig(
        templates=[name, 'disabled.png'], template_enabled=[True, False],
        template_kind=['operator', 'operator'], template_names=['当前', '停用'],
        template_elite_sell=[False, True], template_auto_sell=[False, False],
        template_bodies=['', 'missing.png'], template_use_coins=[False, True],
        click_x=1797, click_y=725, hit_clicks=2,
        region_left=361, region_top=800, region_width=1313, region_height=279,
        bench_region_left=273, bench_region_top=589, bench_region_width=1230, bench_region_height=192,
        reward_enabled=False, reward_auto_sell=False, fund_cycle=False)


class DormantOptions(unittest.TestCase):
    def test_reenable_requires_rewards_again(self):
        cfg=sample()
        cfg.validate()
        self.assertEqual(cfg.elite_sell_template_indices(), [])
        self.assertEqual(cfg.template_elite_sell,[False,True])
        cfg.template_enabled[1]=True
        with self.assertRaisesRegex(ValueError,'精锐后再卖'):
            cfg.validate()

    def test_no_inactive_dependencies_on_file_check(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'active.png'
            path.touch()
            cfg=sample(str(path))
            cfg.template_bodies[1]=''
            cfg.template_elite_sell[1]=False
            cfg.template_auto_sell[1]=True
            cfg.bench_region_top=None
            cfg.hit_clicks=1
            workspace_ui.verify(cfg)
            self.assertEqual(cfg.auto_sell_template_indices(),[])
            self.assertTrue(cfg.template_auto_sell[1])
            cfg.template_enabled[1]=True
            with self.assertRaisesRegex(ValueError,'点击'):
                workspace_ui.verify(cfg)

    def test_disabled_equipment_cannot_run_with_an_operator_option(self):
        cfg=sample()
        cfg.template_kind[1]='equipment'
        cfg.validate()
        cfg.template_enabled[1]=True
        with self.assertRaisesRegex(ValueError,'装备图像识别'):
            cfg.validate()

    def test_legacy_missing_flags_stay_enabled(self):
        for flags in ([],[True]):
            cfg=sample()
            cfg.template_enabled=flags
            self.assertEqual(cfg.elite_sell_template_indices(),[1])
            with self.assertRaisesRegex(ValueError,'精锐后再卖'):
                cfg.validate()

    def test_active_requirements_do_not_depend_on_dormant_flags(self):
        cfg=sample()
        cfg.template_enabled=[False,False]
        with self.assertRaisesRegex(ValueError,'启用'):
            cfg.validate()
        cfg=sample()
        cfg.template_elite_sell[0]=True
        with self.assertRaisesRegex(ValueError,'精锐后再卖'):
            cfg.validate()
        cfg=sample()
        cfg.reward_auto_sell=True
        with self.assertRaisesRegex(ValueError,'出售奖励'):
            cfg.validate()
        cfg.reward_auto_sell=False
        cfg.fund_cycle=True
        with self.assertRaisesRegex(ValueError,'资金切换'):
            cfg.validate()

if __name__=='__main__':
    unittest.main()
