"""Local state and Tk controls only. No game connection or input backend."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
import tkinter as tk
import unittest
from unittest.mock import Mock

import bench_status as status


def ledger():
    return SimpleNamespace(
        opt={'protected_slots': [3, 10]},
        row=SimpleNamespace(occupied={0, 1, 2, 3, 4, 5}, empty={6, 7, 9}),
        slots={0: '开局目标', 1: '新购', 2: '普通', 3: '精锐', 4: '旧牌', 5: '未知',
               7: '过期姓名'},
        ordinary={0, 1, 2}, elites={3}, purchased_slots={1, 3},
        protected={2, 3, 9}, new_slot=1)


def app_stub():
    return SimpleNamespace(engine=None, last_engine215=None, strategy={'reserve': 12},
                           _is_busy_ui=Mock(return_value=False),
                           _save_config_silent=Mock(return_value=True))


class Observations(unittest.TestCase):
    def test_ten_immutable_slots_without_stale_data(self):
        session = ledger()
        slots = status.snapshot(session)
        self.assertEqual(tuple(s.number for s in slots), tuple(range(1, 11)))
        self.assertFalse(slots[0].purchased)
        self.assertTrue(slots[1].purchased)
        self.assertTrue(slots[2].manual)
        self.assertTrue(slots[3].elite and slots[3].purchased and slots[3].inherited)
        self.assertTrue(slots[4].previous)
        self.assertEqual(status._description(slots[5])[0], '未知')
        self.assertEqual((slots[7].state, slots[7].name), ('empty', ''))
        self.assertEqual(slots[8].state, 'unknown')
        self.assertTrue(slots[9].manual and slots[9].protected)
        session.slots.clear()
        session.row.occupied.clear()
        session.purchased_slots.clear()
        session.protected.clear()
        self.assertEqual(slots[1].name, '新购')
        self.assertTrue(slots[3].protected and slots[3].purchased)
        with self.assertRaises(FrozenInstanceError):
            slots[0].name = '替换'

    def test_missing_row_is_not_ten_empty_slots(self):
        self.assertEqual({s.state for s in status.snapshot(None)}, {'waiting'})
        session = ledger()
        del session.purchased_slots
        self.assertEqual([s.number for s in status.snapshot(session) if s.purchased], [2])

    def test_kept_reward_is_neither_old_nor_inherited_and_manual_takes_priority(self):
        session = ledger()
        session.kept_rewards = {0, 2, 4, 5, 7}
        session.protected.update(session.kept_rewards)
        slots = status.snapshot(session)
        for i in (0, 2, 4, 5):
            s = slots[i]
            self.assertTrue(s.kept_reward and s.protected)
            self.assertFalse(s.inherited or s.previous or s.purchased)
            tag, detail, *_ = status._description(s)
            self.assertEqual(tag, '奖励')
            self.assertIn('保留奖励', detail)
            self.assertNotIn('旧牌', detail)
            self.assertNotIn('继承', detail)
        self.assertEqual(status._description(slots[2])[1].splitlines(), ['格位保护', '保留奖励'])
        self.assertIn('姓名未确认', status._description(slots[5])[1])
        self.assertFalse(slots[7].kept_reward or slots[7].protected)

    def test_merge_ends_reward_status_but_keeps_inherited_manual_protection(self):
        session = ledger()
        session.kept_rewards = {0, 2}
        session.protected.add(0)
        original = status.snapshot(session)
        session.ordinary -= {0, 2}
        session.elites.update({0, 1})
        session.kept_rewards.clear()
        session.protected.remove(0)
        session.protected.add(1)
        session.row.occupied.remove(2)
        session.row.empty.add(2)
        merged = status.snapshot(session)
        self.assertFalse(merged[0].protected)
        self.assertTrue(merged[1].inherited)
        self.assertTrue(merged[2].manual and merged[2].state == 'empty')
        self.assertFalse(any(s.kept_reward for s in merged))
        self.assertTrue(original[0].kept_reward and original[2].kept_reward)

    def test_one_based_config_and_failed_write_rollback(self):
        app = app_stub()
        for number in (10, 3, 1):
            status.set_protection(app, number, True)
        status.set_protection(app, 3, False)
        self.assertEqual(app.strategy, {'reserve': 12, 'protected_slots': [1, 10]})
        saved = app.strategy
        app._save_config_silent.return_value = False
        with self.assertRaises(OSError):
            status.set_protection(app, 10, False)
        self.assertIs(app.strategy, saved)
        app._save_config_silent.side_effect = RuntimeError('配置文件已更改')
        with self.assertRaises(RuntimeError):
            status.set_protection(app, 2, True)
        self.assertIs(app.strategy, saved)

    def test_invalid_numbers_and_running_cannot_save(self):
        app = app_stub()
        for bad in (0, 11, True, 2.5, '3'):
            with self.assertRaises(ValueError):
                status.set_protection(app, bad, True)
        app._is_busy_ui.return_value = True
        with self.assertRaises(ValueError):
            status.set_protection(app, 4, True)
        app._save_config_silent.assert_not_called()


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        a = self.app = app_stub()
        a.px = int
        a.f_section = a.f_body_bold = ('Microsoft YaHei UI', -14, 'bold')
        a.f_small = ('Microsoft YaHei UI', -12)
        a._register_config_widget = Mock()
        self.panel = status.build(self.root, a)

    def test_sync_saved_buttons_and_cancel_failed_edit(self):
        self.app.strategy = {'protected_slots': [2, 8]}
        self.panel.update()
        self.assertEqual(self.app._register_config_widget.call_count, 20)
        self.assertTrue(self.panel.variables[1].get())
        self.app._save_config_silent.assert_not_called()
        self.panel.buttons[1].invoke()
        self.assertEqual(self.app.strategy['protected_slots'], [8])
        self.app._save_config_silent.return_value = False
        self.panel.buttons[7].invoke()
        self.assertTrue(self.panel.variables[7].get())
        self.assertEqual(self.app.strategy['protected_slots'], [8])
        self.assertIn('未能保存', self.panel.notice['text'])

    def test_running_lock_late_click_and_restart(self):
        self.app.engine = SimpleNamespace(bench_status=status.snapshot(ledger()))
        self.app._is_busy_ui.return_value = True
        self.panel.buttons[0].invoke()  # Click races with the next UI update.
        self.panel.update()
        self.app._save_config_silent.assert_not_called()
        self.assertFalse(self.panel.variables[0].get())
        self.assertTrue(self.panel.variables[2].get())
        self.assertTrue(self.panel.variables[9].get())
        self.assertTrue(all(str(b['state']) == 'disabled' for b in self.panel.buttons))
        self.assertEqual(self.panel.cells[1][2]['text'], '新购')
        self.assertIn('精锐', self.panel.cells[3][3]['text'])
        self.app.last_engine215, self.app.engine = self.app.engine, None
        self.app._is_busy_ui.return_value = False
        self.panel.update()
        self.assertIn('上次运行', self.panel.source['text'])
        self.assertTrue(all(str(b['state']) == 'normal' for b in self.panel.buttons))
        self.app.engine = SimpleNamespace()
        self.app._is_busy_ui.return_value = True
        self.panel.update()
        self.assertIn('等待识别', self.panel.source['text'])
        self.assertEqual(self.panel.cells[1][2]['text'], '—')

    def test_invalid_saved_data_never_gets_silently_overwritten(self):
        self.app.strategy = {'protected_slots': [0, 10]}
        self.panel.update()
        self.assertTrue(all(str(b['state']) == 'disabled' for b in self.panel.buttons))
        self.assertTrue(all(str(b['state']) == 'disabled' for b in self.panel.map))
        self.app._save_config_silent.assert_not_called()

    def test_map_and_switch_are_synchronized_across_all_ten_slots(self):
        for i, tile in enumerate(self.panel.map):
            self.panel._highlight('_pointed', i)
            self.assertIn(f'第 {i+1} 格', self.panel.hint['text'])
            self.assertIn('点击开启', self.panel.hint['text'])
            tile.invoke()
            self.assertTrue(self.panel.variables[i].get())
            self.assertIn('●', tile['text'])
            self.assertIn('点击取消', self.panel.hint['text'])
            self.assertEqual(self.app.strategy['protected_slots'], [i+1])
            self.panel.buttons[i].invoke()
            self.assertFalse(self.panel.variables[i].get())
            self.assertNotIn('●', tile['text'])
            self.assertEqual(self.app.strategy['protected_slots'], [])
        self.assertEqual(self.app._save_config_silent.call_count, 20)
        self.panel._highlight('_pointed', None)
        self.assertIn('已保存', self.panel.hint['text'])

    def test_map_rollback_and_disable_even_before_periodic_refresh(self):
        tile = self.panel.map[9]
        tile.invoke()
        self.app._save_config_silent.return_value = False
        tile.invoke()
        self.assertEqual(self.app.strategy['protected_slots'], [10])
        self.assertTrue(self.panel.variables[9].get())
        self.assertIn('第 10 格未修改', self.panel.hint['text'])
        self.assertIn('已恢复', self.panel.notice['text'])
        self.app._is_busy_ui.return_value = True
        tile.invoke()
        self.assertEqual(self.app._save_config_silent.call_count, 2)
        self.assertTrue(all(str(b['state']) == 'disabled' for b in self.panel.map))
        self.assertTrue(self.panel.variables[9].get())
        self.assertIn('停止运行', self.panel.hint['text'])

    def test_session_only_snapshot_is_read_but_never_edited(self):
        slots = status.snapshot(ledger())
        self.app.engine = SimpleNamespace(session=SimpleNamespace(bench_status=slots))
        self.panel.update()
        self.assertIn('新购', self.panel.cells[1][2]['text'])
        self.panel._highlight('_focused', 1)
        self.assertIn('新购', self.panel.hint['text'])
        self.panel.map[1].invoke()
        self.assertEqual(self.app.strategy['protected_slots'], [2])
        self.assertIn('格位保护', self.panel.cells[1][3]['text'])
        self.assertFalse(slots[1].manual)
        self.assertIs(self.app.engine.session.bench_status, slots)
        self.panel.map[1].invoke()
        self.assertNotIn('格位保护', self.panel.cells[1][3]['text'])

    def test_manual_switch_does_not_remove_historical_reward_status(self):
        session = ledger()
        session.kept_rewards = {2}
        self.app.strategy = dict(session.opt)
        self.app.last_engine215 = SimpleNamespace(bench_status=status.snapshot(session))
        self.panel.update()
        self.panel._highlight('_pointed', 2)
        self.assertIn('保留奖励', self.panel.hint['text'])
        self.assertIn('●', self.panel.map[2]['text'])
        self.assertIn('奖励', self.panel.map[2]['text'])
        self.assertTrue(self.panel.cells[2][3]['text'].startswith('格位保护'))
        self.panel.map[2].invoke()
        self.assertEqual(self.app.strategy['protected_slots'], [10])
        self.assertEqual(self.panel.cells[2][3]['text'], '保留奖励')
        self.assertNotIn('●', self.panel.map[2]['text'])
        self.assertFalse(self.panel.variables[2].get())
        self.assertIn('1 / 10', self.panel.total['text'])

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == '__main__':
    unittest.main()
