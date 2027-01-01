import unittest
from fund_guard import FundGuard


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = FundGuard()

    def confirm(self, n):
        self.assertIsNone(self.guard.check((n,.97)))
        self.assertEqual(self.guard.check((n,.93)),(n,.93))

    def test_first_and_repeat(self):
        self.assertIsNone(self.guard.check((19,.99)))
        self.confirm(91)
        self.assertEqual(self.guard.check((91,.96)),(91,.96))

    def test_no_majority_vote_against_evidence(self):
        self.confirm(89)
        self.guard.refresh()
        for _ in range(8):
            self.assertIsNone(self.guard.check((9,.99)))
        with self.assertRaisesRegex(RuntimeError, '资金异常跳变'):
            self.guard.check((9,.99))
        self.assertEqual(self.guard.balance,89)

    def test_refresh_cost_and_free_and_late_settlement(self):
        self.confirm(21)
        self.guard.refresh()
        self.confirm(21)
        self.guard.refresh()
        self.assertIsNone(self.guard.check((21,.95)))
        self.confirm(20)
        self.guard.refresh()
        self.confirm(19)

    def test_spike_at_threshold(self):
        self.confirm(90)
        self.guard.refresh()
        self.assertIsNone(self.guard.check((91,.96)))
        self.confirm(89)
        self.assertIsNone(self.guard.check((88,.96)))  # no second refresh

    def test_partial_purchase_and_economy(self):
        self.confirm(21)
        self.guard.purchase(price=2)
        self.assertIsNone(self.guard.check((18,.92)))
        self.confirm(19)
        self.guard.purchase()
        for _ in range(5):
            self.guard.coin()
        self.guard.sale()
        self.guard.sale()
        self.confirm(35)
        self.assertIsNone(self.guard.check((36,.93)))  # already settled

    def test_missing_frame_breaks_streak(self):
        self.confirm(89)
        self.guard.coin()
        self.assertIsNone(self.guard.check((91,.97)))
        self.assertIsNone(self.guard.check(None))
        self.confirm(91)

    def test_zero_and_invalid_readings(self):
        for val in (None, (-1,.9), (10000,.9), (0,float('nan'))):
            self.assertIsNone(self.guard.check(val))
        self.confirm(0)
        self.guard.sale()
        self.confirm(1)
