"""Settings can be moved before the new computer has a calibrated shop."""
from dataclasses import replace
import unittest

from core import ClickerConfig


class Parameters(unittest.TestCase):
    def test_partial_setup_does_not_enable_start(self):
        cfg = ClickerConfig(target_window='', click_x=1700)
        cfg.validate_parameters()
        with self.assertRaisesRegex(ValueError, '连点位置'):
            cfg.validate()
        cfg.click_y = 710
        cfg.validate_parameters()
        with self.assertRaisesRegex(ValueError, '请先添加'):
            cfg.validate()
        cfg.templates = ['自定义装备.png']
        cfg.template_kind = ['equipment']
        cfg.validate_parameters()
        with self.assertRaisesRegex(ValueError, '检测区域'):
            cfg.validate()

    def test_boundary_values_and_invalid_settings(self):
        cfg = ClickerConfig(click_x=1700, click_y=710, templates=['卡.png'],
                            region_left=360, region_top=800, region_width=1312, region_height=278)
        for field, minimum, maximum, below, above in (
            ('click_interval_ms', 10, 60000, 9, 60001),
            ('detect_interval_ms', 10, 60000, 9, 60001),
            ('after_trigger_ms', 0, 60000, -1, 60001),
            ('hit_clicks', 1, 10, 0, 11),
            ('verify_delay_ms', 0, 5000, -1, 5001),
            ('threshold', 0, 1, -.01, 1.01),
            ('reward_match_threshold', .01, 1, 0, 1.01),
            ('reward_confirm_delay_ms', 0, 5000, -1, 5001),
            ('ui_font_scale', .8, 1.4, .79, 1.41),
        ):
            for value in (minimum, maximum):
                with self.subTest(field=field, value=value):
                    form = replace(cfg, **{field: value})
                    form.validate_parameters()
                    form.validate()
            for value in (below, above):
                with self.subTest(field=field, value=value):
                    form = replace(cfg, **{field: value})
                    with self.assertRaises(ValueError) as direct:
                        form.validate_parameters()
                    with self.assertRaises(ValueError) as runtime:
                        form.validate()
                    self.assertEqual(str(direct.exception), str(runtime.exception))
