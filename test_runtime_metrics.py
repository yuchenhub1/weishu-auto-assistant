"""Offline v2.12.0 metrics tests. All time and balance changes are synthetic."""
from concurrent.futures import ThreadPoolExecutor
import math
import unittest
from unittest.mock import Mock

import runtime_metrics as rm


class RuntimeMetricsTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.memory = Mock(return_value=120.)
        self.m = rm.RuntimeMetrics(clock=lambda: self.now, memory_reader=self.memory)

    def test_timing_window_and_full_run_mean(self):
        initial = self.m.snapshot()['timings']
        self.assertEqual(set(initial), {'截图', '识别', '刷新', '拖币', '出售'})
        self.assertIsNone(initial['识别']['last_ms'])
        for ms in range(1, 201):
            self.m.timing('截图', ms / 1000)
        for bad in (None, -1., math.inf, math.nan, True, '0.1'):
            self.m.timing('截图', bad)
        self.m.timing('识别', .015)
        self.m.timing('出售', 0.)
        data = self.m.snapshot()['timings']
        self.assertEqual(data['截图']['count'], 200)
        self.assertEqual(data['截图']['recent_ms'], list(range(81, 201)))
        self.assertAlmostEqual(data['截图']['mean_ms'], 100.5)
        self.assertAlmostEqual(data['截图']['p50_ms'], 140.5)
        self.assertAlmostEqual(data['截图']['p95_ms'], 194.05)
        self.assertEqual(data['截图']['last_ms'], 200.)
        self.assertEqual(data['识别']['p95_ms'], 15.)
        self.assertEqual(data['出售']['p50_ms'], 0.)
        self.assertEqual(data['刷新']['count'], 0)

    def test_actual_balances_separate_modes_and_do_not_assume_coin_prices(self):
        self.m.update(active=True, mode='叠层')
        for invalid in (False, -1, '4', 2.3, 10000, None):
            self.m.update(funds=invalid)
        self.assertIsNone(self.m.snapshot()['net'])
        self.m.update(funds=40)
        self.m.update(funds=30)
        self.m.update(mode='经济', funds=19)
        self.m.update(funds=15, stats={'购买': 1, '金币': 4})
        self.m.update(funds=None)
        self.m.update(funds=18)
        self.m.update(funds=18)
        self.m.update(mode='叠层', funds=42)
        self.m.update(funds=21)
        self.m.update(mode='economy', funds=10)
        self.m.update(funds=12)
        self.m.update(funds=0)
        data = self.m.snapshot()
        self.assertEqual(data['income'], 3 + 24 + 2)
        self.assertEqual(data['net'], -40)
        self.assertEqual(data['economy_net'], (18 - 19) + (0 - 10))
        self.assertEqual(data['economy_income'], 3 + 2)

    def test_rates_use_active_time_and_cumulative_counters(self):
        self.now = 50
        self.m.update(active=True, mode='经济')
        self.now += 25
        self.m.update(busy=True)
        self.now += 5
        self.m.update(mode='叠层', busy=False, active=False)
        self.now += 600
        self.m.update(active=True)
        self.now += 90
        for _ in range(3):
            self.m.update(stats={'刷新': 120, '合成': 5})
        data = self.m.snapshot()
        self.assertEqual(data['elapsed'], 120)
        self.assertEqual(data['economy_elapsed'], 30)
        self.assertEqual(data['refresh_per_min'], 60)
        self.assertEqual(data['merge_per_min'], 2.5)
        self.assertIsNone(data['economy_income'])

    def test_pact_deltas_have_independent_confirmed_baselines(self):
        self.m.update(active=True, pacts={'奥术': 10, '远见': 0})
        self.now += 60
        self.m.update(pacts={'奥术': 20, '远见': 4, '炎': 33})
        self.m.update(pacts={'奥术': 7, '远见': None, '炎': -1, '未知': True})
        data = self.m.snapshot()['pacts']
        self.assertEqual(data['奥术'], dict(start=10, current=20, gain=10, per_min=10))
        self.assertEqual(data['远见']['gain'], 4)
        self.assertEqual(data['炎']['gain'], 0)
        self.assertNotIn('未知', data)

    def test_transaction_and_focus_pause_both_health_clocks(self):
        self.now += 10_000
        self.assertEqual(self.m.health(), [])
        self.m.update(active=True)
        self.now += 25
        self.m.update(busy=True)
        self.now += 600
        self.assertEqual(self.m.health(), [])
        self.assertEqual(self.m.snapshot()['health']['state'], '交易中')
        self.m.update(busy=False, active=False)
        self.now += 600
        self.assertEqual(self.m.health(), [])
        self.m.update(active=True)
        self.now += 4
        self.assertEqual(self.m.health(), [])
        self.now += 1
        state = self.m.snapshot()['health']
        self.assertEqual((state['idle_s'], state['stalled_s']), (30, 30))
        self.assertEqual(len(self.m.health()), 1)
        self.assertEqual(self.m.health(), [])
        self.m.update(busy=True)
        self.assertEqual(self.m.health(), [])
        self.m.update(busy=False)
        self.assertEqual(self.m.health(), [])
        self.m.update(stats={'购买': 1})
        self.assertFalse(self.m.snapshot()['health']['alerts'])
        self.now += 31
        self.assertIn('刷新', self.m.health()[0])

    def test_active_rerolls_without_progress_then_pact_growth(self):
        self.m.update(active=True, pacts={'远见': 17})
        for count in range(1, 10):
            self.now += 20
            self.m.update(stats={'刷新': count})
        self.assertIn('收益', self.m.health()[0])
        self.assertEqual(self.m.health(), [])
        self.m.update(pacts={'远见': 18})
        self.assertEqual(self.m.snapshot()['health']['idle_s'], 0)
        self.now += 180
        self.m.update(stats={'刷新': 10})
        self.assertIn('收益', self.m.health()[0])
        self.m.update(stats={'合成': 1})
        self.assertFalse(self.m.snapshot()['health']['alerts'])

    def test_economy_needs_observed_income(self):
        self.m.update(active=True, mode='经济', funds=20)
        self.now += 181
        self.m.update(stats={'购买': 4, '出售': 3, '刷新': 100}, funds=18)
        self.assertIn('收益', self.m.health()[0])
        self.m.update(funds=19)
        self.assertEqual(self.m.snapshot()['health']['alerts'], [])

    def test_repeated_errors_rearm_on_recovery_not_on_repeat_or_snapshot(self):
        self.m.update(active=True)
        for _ in range(4):
            self.m.result(False, '遮挡')
        self.assertFalse(self.m.health())
        self.m.result(False, '遮挡')
        self.assertEqual(self.m.snapshot()['health']['errors'], 5)
        self.assertIn('遮挡', self.m.health()[0])
        self.m.result(False, '仍然遮挡')
        self.assertFalse(self.m.health())
        self.m.result(True)
        self.assertEqual(self.m.snapshot()['health']['errors'], 0)
        for _ in range(5):
            self.m.result(False)
        self.assertEqual(len(self.m.health()), 1)

    def test_memory_sampling_baseline_transients_and_recovery(self):
        self.m.update(active=True)
        for _ in range(100):
            self.m.health()
            self.m.snapshot()
        self.memory.assert_called_once()
        self.assertIsNone(self.m.snapshot()['health']['growth_mb'])
        self.now = 15
        self.memory.return_value = 400.
        self.assertEqual(self.m.snapshot()['health']['growth_mb'], 0)
        for i, size in enumerate((670, 680, 410, 670, 680, 690), 1):
            self.now += 5
            self.m.update(stats={'刷新': i})
            self.memory.return_value = size
            messages = self.m.health()
            self.assertEqual(bool(messages), i == 6)
        self.assertIn('290 MiB', messages[0])
        self.assertFalse(self.m.health())
        self.now += 5
        self.memory.side_effect = PermissionError('拒绝访问')
        self.assertIsNone(self.m.snapshot()['health']['memory_mb'])
        self.assertEqual(self.m.health(), [])

    def test_frozen_result_and_no_shared_mutable_objects(self):
        self.m.update(active=True, pacts={'远见': 9}, mode='经济', funds=12)
        self.m.timing('拖币', .45)
        self.now += 15
        self.m.finish()
        baseline = self.m.snapshot()
        changed = self.m.snapshot()
        changed['timings']['拖币']['recent_ms'].clear()
        changed['pacts']['远见']['current'] = 1000
        changed['health']['alerts'].append('外部修改')
        self.now += 3600
        self.m.timing('拖币', 1)
        self.m.update(stats={'刷新': 300}, funds=200, pacts={'远见': 20})
        self.m.result(False)
        self.m.finish()
        self.assertEqual(self.m.snapshot(), baseline)
        self.assertEqual(baseline['health']['state'], '已停止')
        self.assertFalse(self.m.health())

    def test_concurrent_readers_and_producers(self):
        def record():
            for _ in range(4000):
                self.m.timing('刷新', .123)

        def inspect():
            for _ in range(100):
                data = self.m.snapshot()['timings']['刷新']
                self.assertEqual(len(data['recent_ms']), min(data['count'], rm.WINDOW))

        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(fn) for fn in (record, inspect, record, record, inspect, record)]
            for job in jobs:
                job.result()
        data = self.m.snapshot()['timings']['刷新']
        self.assertEqual(data['count'], 16000)
        self.assertEqual(data['mean_ms'], 123)
        self.assertEqual(data['recent_ms'], [123.] * rm.WINDOW)

    def test_twelve_virtual_hours_keep_fixed_history_and_rates(self):
        self.m.update(active=True, mode='经济', funds=20, pacts={'炎': 0, '奥术': 0})
        for i in range(1, 8641):
            self.now = 5. * i
            self.m.update({'刷新': 5*i, '合成': i//12}, funds=20+i%4,
                          pacts={'炎': i//50, '奥术': i//30})
            for stage in rm.STAGES:
                self.m.timing(stage, .025 + (i % 20)*.001)
            self.assertFalse(self.m.health())
        self.m.finish()
        data = self.m.snapshot()
        self.assertEqual(data['elapsed'], 12*3600)
        self.assertEqual(data['refresh_per_min'], 60)
        self.assertEqual(data['merge_per_min'], 1)
        self.assertEqual(data['pacts']['奥术']['gain'], 288)
        for row in data['timings'].values():
            self.assertEqual(row['count'], 8640)
            self.assertEqual(len(row['recent_ms']), rm.WINDOW)


if __name__ == '__main__':
    unittest.main()
