"""Offline engine/summary integration. Fixtures only use in-memory game backends."""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2

import adaptive_speed
import core
import metrics_export as export
from runtime_metrics import RuntimeMetrics
from test_refresh217 import Replay
import test_last_coin
import test_reward


def setUpModule():
    cv2.setNumThreads(1)


def read_rows(text):
    reader = csv.DictReader(StringIO(text, newline=''))
    return {(r['类别'], r['对象'], r['指标']): r for r in reader}


class Summary(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.metrics = RuntimeMetrics(clock=lambda: self.now, memory_reader=lambda: 100.)
        self.engine = SimpleNamespace(metrics=self.metrics, speed=adaptive_speed.Controller('auto'))
        self.metrics.update(active=True, mode='经济', pacts={'奥术': 8}, funds=19)
        self.now = 60.

    def test_confirmed_only_and_separate_economy_phases(self):
        m = self.metrics
        m.update(stats={'金币': 4, '出售': 5}, funds=None)
        for value in (False, 2.8, '90', -1, None):
            m.update(funds=value)
        data = read_rows(export.csv_text(self.engine))
        self.assertEqual(data['资金','全程','首次确认余额']['数值'], '19')
        self.assertEqual(data['资金','全程','确认读数']['数值'], '1')
        self.assertEqual(data['资金','全程','净变化']['数值'], '')
        self.assertEqual(data['资金','经济组','累计增加']['数值'], '')
        m.update(mode='叠层', funds=30)
        m.update(mode='经济', funds=3)
        self.assertIsNone(m.snapshot()['economy_income'])
        m.update(funds=6)
        m.update(funds=1)
        data = read_rows(export.csv_text(self.engine))
        self.assertEqual(data['资金','经济组','累计增加']['数值'], '3')
        self.assertEqual(data['资金','经济组','净变化']['数值'], '-2')
        self.assertEqual(data['资金','全程','累计增加']['数值'], '14')
        self.assertEqual(data['资金','全程','净变化']['数值'], '-18')

    def test_full_counts_recent_percentiles_health_and_snapshot_isolation(self):
        m = self.metrics
        m.update(stats={'刷新': 80, '合成': 2}, pacts={'奥术': 12}, funds=19)
        for n in range(1, 151):
            m.timing('识别', n / 1000)
        for _ in range(5):
            m.result(False, '无法确认商店')
        with patch.object(m, 'snapshot', wraps=m.snapshot) as snapshot:
            data = read_rows(export.csv_text(self.engine))
            snapshot.assert_called_once()
        self.assertEqual(float(data['效率','刷新','每分钟次数']['数值']), 80)
        self.assertEqual(float(data['盟约','奥术','每分钟增加']['数值']), 4)
        self.assertEqual(data['资金','全程','净变化']['数值'], '0')
        self.assertEqual(data['性能','识别','全程平均']['测量次数'], '150')
        self.assertEqual(data['性能','识别','中位数']['测量次数'], '120')
        self.assertEqual(float(data['性能','识别','中位数']['数值']), 90.5)
        self.assertEqual(data['性能','出售','P95']['数值'], '')
        self.assertIn('无法确认商店', data['健康','检查','当前提示']['数值'])
        text = export.text_report(self.engine)
        self.assertIn('等待前台', text)
        self.assertIn('最近 120 次', text)
        self.assertIn('测量次数 150次', text)
        self.assertIn('无法确认商店', m.health()[0])
        self.assertEqual(m.health(), [])

    def test_csv_quoted_text_is_not_an_excel_formula(self):
        self.metrics.update(pacts={'  =1+2': 1})
        for _ in range(5):
            self.metrics.result(False, '含有逗号, 双引号"及\n换行')
        rows = read_rows(export.csv_text(self.engine))
        self.assertIn(('盟约', "'  =1+2", '起始'), rows)
        self.assertIn('逗号, 双引号"及\n换行', rows['健康','检查','当前提示']['数值'])
        self.assertIn('没有刷新或成交', rows['健康','检查','当前提示']['数值'])
        self.assertTrue(all(None not in row for row in rows.values()))

    def test_local_dialog_freezes_active_run_then_supports_last_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = SimpleNamespace(root=Mock(), ui=Mock(), base_dir=Path(tmp), engine=self.engine,
                                  last_engine215=Mock())
            first = Path(tmp)/'本次.CSV'
            def select(**kwargs):
                self.metrics.update(funds=25)
                return str(first)
            with patch.object(export.filedialog, 'asksaveasfilename', side_effect=select):
                self.assertEqual(export.save_dialog(app), first)
            self.assertTrue(first.read_bytes().startswith(b'\xef\xbb\xbf'))
            self.assertNotIn(b'\r\r\n', first.read_bytes())
            self.assertEqual(read_rows(first.read_text('utf-8-sig'))['资金','全程','确认读数']['数值'], '1')
            app.last_engine215.metrics.snapshot.assert_not_called()
            self.metrics.finish()
            app.last_engine215, app.engine = app.engine, None
            last = Path(tmp)/'上次.txt'
            with patch.object(export.filedialog, 'asksaveasfilename', return_value=str(last)):
                self.assertEqual(export.save_dialog(app), last)
            self.assertIn('已停止', last.read_text('utf-8-sig'))
            self.assertIn('净变化 6', last.read_text('utf-8-sig'))

    def test_no_run_cancel_bad_extension_and_failed_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = SimpleNamespace(root=Mock(), ui=Mock(), base_dir=Path(tmp), engine=None)
            with patch.object(export.filedialog, 'asksaveasfilename') as dialog:
                self.assertIsNone(export.save_dialog(app))
                dialog.assert_not_called()
                app.engine = self.engine
                dialog.return_value = ''
                self.assertIsNone(export.save_dialog(app))
                dialog.return_value = str(app.base_dir/'config.json')
                self.assertIsNone(export.save_dialog(app))
                self.assertFalse(list(app.base_dir.iterdir()))
                dest = app.base_dir/'保留.csv'
                dest.write_bytes(b'previous')
                dialog.return_value = str(dest)
                with patch.object(Path, 'replace', side_effect=PermissionError('拒绝访问')):
                    self.assertIsNone(export.save_dialog(app))
                self.assertEqual(dest.read_bytes(), b'previous')
                self.assertEqual(list(app.base_dir.iterdir()), [dest])
                self.assertIn('拒绝访问', app.ui.error.call_args.args[1])


class Integrated(unittest.TestCase):
    def test_replay_excludes_focus_gap_and_first_click_in_each_series(self):
        api = Replay()
        click = api.click
        def pause(x, y):
            click(x, y)
            if len(api.refresh) == 1:
                api.active = False
        def wait(delay):
            if not api.active and delay == .03:
                api.now += 100
                api.active = True
            return api.wait(delay)
        api.click = pause
        api.engine._stop_event.wait = wait
        api.run()
        data = read_rows(export.csv_text(api.engine))
        self.assertGreater(api.engine.snapshot().elapsed, 100)
        self.assertLess(float(data['运行','时长','全程有效时间']['数值']), 2)
        self.assertEqual(data['效率','刷新','累计次数']['数值'], '7')
        self.assertEqual(data['性能','刷新','测量次数']['数值'], '5')
        self.assertLess(float(data['性能','刷新','P95']['数值']), 200.)
        self.assertEqual(float(data['性能','截图','全程平均']['数值']), 8.)
        self.assertGreater(int(data['性能','识别','测量次数']['数值']), 0)
        self.assertEqual(data['资金','全程','累计增加']['数值'], '')

    def test_engine_unconfirmed_digit_reading_never_creates_income(self):
        engine = Replay().engine
        engine.session = SimpleNamespace(mode='经济', stats=Counter(), log_error=Mock())
        values = [(20,.99), (20,.99), (22,.94), None, None, (22,.94), (22,.94)]
        with patch.object(core, 'read_funds', side_effect=values):
            self.assertEqual(engine._read_money(engine.config, None)[0], 20)
            engine._fund_guard.coin()
            self.assertIsNone(engine._read_money(engine.config, None))
            data = read_rows(export.csv_text(engine))
            self.assertEqual(data['资金','经济组','累计增加']['数值'], '')
            self.assertEqual(engine._read_money(engine.config, None)[0], 22)
            data = read_rows(export.csv_text(engine))
            self.assertEqual(data['资金','经济组','累计增加']['数值'], '2')
            self.assertEqual(data['资金','经济组','确认读数']['数值'], '2')

    def test_drag_timing_does_not_predict_a_balance(self):
        case = test_last_coin.LastCoin()
        case.setUp()
        self.assertTrue(case.run_drag())
        rows = read_rows(export.csv_text(case.e))
        self.assertEqual(rows['性能','拖币','测量次数']['数值'], '1')
        self.assertEqual(rows['资金','全程','累计增加']['数值'], '')

    def test_only_confirmed_sales_are_timed(self):
        for sold in (True, False):
            case = test_reward.Workflow()
            case.setUp()
            case.b.sold = sold
            if sold:
                self.assertTrue(case.handle())
            else:
                with self.assertRaises(core.RewardSaleInterrupted):
                    case.handle()
            rows = read_rows(export.csv_text(case.engine))
            self.assertEqual(rows['性能','出售','测量次数']['数值'], str(int(sold)))
            self.assertEqual(rows['资金','全程','累计增加']['数值'], '')


if __name__ == '__main__':
    unittest.main()
