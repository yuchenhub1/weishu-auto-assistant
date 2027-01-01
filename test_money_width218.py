"""Keep clipped units digits and unsupported glare reads out of strategy switches."""
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import core
import regions
from test_funds214 import T, render


class MoneyWidthTests(TestCase):
    def test_units_digit_cannot_stand_in_for_tens(self):
        for amount in (10, 19, 20, 23, 90, 99):
            label = render(amount)
            with self.subTest(amount=amount):
                self.assertEqual(core.read_money_amount(label, T)[0], amount)
                self.assertIsNone(core.read_money_amount(label[:, 22:], T))
                self.assertEqual(core.read_money_amount(render(amount % 10), T)[0], amount % 10)

    def test_width_uses_the_capture_and_calibration_space(self):
        for width, h, minimum in ((1920, 26, 40), (1280, 17, 27), (2560, 35, 53)):
            size = [width, round(width*9/16)]
            with self.subTest(width=width):
                with self.assertRaisesRegex(ValueError, "两位"):
                    regions.validate_money_width((200, 200, minimum-1, h), False, size)
                regions.validate_money_width((200, 200, minimum, h), False, size)
                regions.validate_money_width((200, 200, minimum-1, h), True, size)
        with self.assertRaisesRegex(ValueError, "太窄"):
            regions.validate_money_width((0, 0, 24, 26), False)

    def test_preview_narrow_box_keeps_previous_configuration(self):
        import auto_clicker as ui
        app = MagicMock()
        app.var_relative.get.return_value = True
        app.calibration_size = [1920, 1080]
        with patch.object(ui, "messagebox") as messages, patch.object(ui, "tk") as tk:
            ui.AutoClickerApp._show_region_preview_confirm(
                app, "资金数字区域", app.var_money_region, (1788, 808, 34, 26), (0, 0), None)
            tk.Toplevel.assert_not_called()
            self.assertIn("太窄", messages.showwarning.call_args.args[1])
            app._save_config_silent.assert_not_called()
            app.var_money_region.set.assert_not_called()
            app._view_backend.return_value.grab.assert_not_called()


class GlareVotesTests(TestCase):
    def setUp(self):
        self.chip = np.zeros((30, 44, 3), np.uint8)
        self.chip[:] = [245, 165, 51]
        self.chip[4:24, 18:23] = [255, 252, 227]
        self.vote = (25, .91)

    def trial(self, votes):
        with patch.object(core, "_money_pass", side_effect=votes):
            return core._diagonal_funds(self.chip, T, .80, [self.vote])

    def test_different_raw_amount_vetoes_even_when_corrected_votes_agree(self):
        self.assertIsNone(self.trial([self.vote] * 15 + [(26, .99)]))
        self.assertIsNone(self.trial([self.vote] * 15 + [None] * 15))

    def test_only_two_corrected_votes_cannot_confirm(self):
        self.assertIsNone(self.trial([self.vote] * 32 + [None] * 11))

    def test_corrected_conflict_and_minimum_score(self):
        self.assertIsNone(self.trial([self.vote] * 55 + [(75, .98)]))
        self.assertEqual(self.trial([self.vote] * 55 + [(25, .82)]), (25, .82))

    def test_fine_raw_cuts_run_only_after_an_independently_confirmed_channel(self):
        votes = [self.vote]*7 + [None]*7 + [None]*7
        with patch.object(core, "_money_pass", side_effect=votes + [self.vote]*56):
            self.assertEqual(core.read_money_amount(self.chip, T), self.vote)
        with patch.object(core, "_money_pass", side_effect=[None]*14), \
                patch.object(core, "_diagonal_funds") as extra:
            self.assertIsNone(core.read_money_amount(self.chip, T))
            extra.assert_not_called()

