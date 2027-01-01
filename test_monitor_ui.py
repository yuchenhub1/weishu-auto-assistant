"""Exercise monitor widgets with an isolated Tk interpreter and a fake clock only."""
import tkinter as tk
from tkinter import font as tkfont
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import adaptive_speed
import dashboard215
import metrics_export
import monitor_ui as ui
from runtime_metrics import RuntimeMetrics, STAGES, WINDOW


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.root = root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes('-alpha', 0.0)
        root.geometry('965x500+4000+2200')
        self.addCleanup(root.destroy)
        self.errors = []
        root.report_callback_exception = lambda *e: self.errors.append(e)
        self.time = 0.
        self.app = app = SimpleNamespace(engine=None, last_engine215=None, strategy={'speed_mode':'auto'},
                                         px=lambda n:max(1, round(n)))
        for name, size in [('f_body',15),('f_body_bold',15),('f_small',14),('f_title',24),
                           ('f_tiny',12),('f_section',17),('f_button',14)]:
            setattr(app,name,tkfont.Font(root=root, family='Microsoft YaHei UI', size=-size,
                                         weight='bold' if name in ('f_title','f_section','f_button','f_body_bold') else 'normal'))
        self.host = host = tk.Canvas(root, highlightthickness=0, width=1, height=1)
        host.pack(fill='both', expand=True)
        self.parent = tk.Frame(host, bg='#eef3f7')
        self.window = host.create_window(0,0,window=self.parent,anchor='nw',width=960)
        self.panel = ui.build(self.parent, app)
        root.deiconify()
        root.update()

    def tearDown(self):
        self.root.update_idletasks()
        self.assertEqual(self.errors, [])

    def engine(self):
        m = RuntimeMetrics(clock=lambda:self.time, memory_reader=lambda:103.25)
        self.app.engine = SimpleNamespace(metrics=m, speed=adaptive_speed.Controller('auto'))
        return m

    def render(self):
        self.panel.update()
        self.root.update_idletasks()
        return self.panel

    def values(self, labels):
        return [v['text'] for v in labels]

    def test_initial_missing_engine_and_missing_metrics(self):
        p = self.render()
        self.assertIn('尚未运行',p.status['text'])
        self.assertIn('自适应',p.status['text'])
        self.assertEqual(self.values(p.kpis),[ui.DASH]*4)
        self.assertEqual(p.trend.points,[])
        self.app.engine = SimpleNamespace(metrics=None,speed=None)
        p = self.render()
        self.assertIn('本次运行',p.status['text'])
        self.assertEqual(self.values(p.condition),[ui.DASH]*5)
        self.assertFalse(p.alert.winfo_manager())

    def test_first_balance_is_not_income_even_when_zero(self):
        m = self.engine()
        m.update(funds=0,active=True,mode='economy')
        p = self.render()
        self.assertIn('一笔余额',p.fund_note['text'])
        self.assertIn('当前余额  0',p.balance['text'])
        self.assertEqual(p.kpis[-1]['text'],ui.DASH)
        for row in p.balance_rows:
            self.assertEqual(self.values(row[1:]),[ui.DASH,ui.DASH])
        m.update(funds=0)
        self.render()
        self.assertEqual(p.kpis[-1]['text'],'0')
        for row in p.balance_rows:
            self.assertEqual(self.values(row[1:]),['0','0'])

    def test_economy_does_not_bridge_separate_phases(self):
        m = self.engine()
        m.update(funds=30,active=True,mode='economy')
        m.update(funds=22,mode='stack')
        m.update(funds=45,mode='economy')
        p = self.render()
        self.assertEqual(self.values(p.balance_rows[0][1:]),['23','+15'])
        self.assertEqual(self.values(p.balance_rows[1][1:]),[ui.DASH,ui.DASH])
        self.assertIn('同一阶段',p.fund_note['text'])
        m.update(funds=41)
        self.render()
        self.assertEqual(self.values(p.balance_rows[1][1:]),['0','-4'])

    def test_per_minute_pacts_and_speed(self):
        m = self.engine()
        m.update(active=True,funds=70,pacts={'奥术':45})
        self.time=120.
        m.update(stats={'刷新':45,'合成':3},funds=67,pacts={'奥术':50})
        self.app.engine.speed.level='safe'
        p = self.render()
        self.assertIn('自适应',p.status['text'])
        self.assertIn('保守',p.status['text'])
        self.assertEqual(self.values(p.kpis),['00:02:00','22.5','1.50','-3'])
        self.assertEqual(self.values(p.pact_rows['奥术']),['奥术','45','50','+5','2.50'])
        m.update(active=False)
        self.time += 40
        self.assertIn('等待前台', self.render().status['text'])
        self.assertEqual(p.kpis[0]['text'],'00:02:00')

    def test_recent_window_and_hover_show_true_sequence_ids(self):
        m = self.engine()
        for n in range(1, WINDOW+6):
            m.timing('拖币',n*.001)
        p = self.render()
        p.buttons['拖币'].invoke()
        self.root.update_idletasks()
        self.assertEqual(len(p.trend.points),WINDOW)
        self.assertEqual(self.values(p.rows['拖币'])[1:4],['125.0','63.0','65.5'])
        self.assertEqual(p.rows['拖币'][-1]['text'],'125')
        p.trend._point(SimpleNamespace(x=0))
        c=p.trend.canvas
        labels=[c.itemcget(j,'text') for j in c.find_withtag('tip') if c.type(j)=='text']
        self.assertTrue(any('第 6 次' in x and '6.00' in x for x in labels))
        p.trend._leave(None)
        self.assertFalse(c.find_withtag('tip'))
        for stage in STAGES:
            p.select(stage)
            self.assertEqual(p.trend.stage,stage)

    def test_one_sample_and_flat_line_do_not_invent_new_records(self):
        m = self.engine()
        m.timing('刷新',0.)
        p = self.render()
        self.assertEqual(len(p.trend.points),1)
        m.timing('刷新',0.)
        p = self.render()
        self.assertEqual(len(p.trend.points),2)
        self.assertEqual(p.trend.points[0][1],p.trend.points[1][1])
        count = p.trend.canvas.find_all()
        self.render()
        self.assertEqual(p.trend.canvas.find_all(),count)

    def test_health_alerts_are_not_consumed_and_can_clear(self):
        m=self.engine()
        m.update(active=True)
        for _ in range(5):
            m.result(False,'商店未确认。'*9)
        self.time=35.
        p=self.render()
        self.assertEqual(p.alert.winfo_manager(),'pack')
        self.assertIn('商店未确认',p.warning['text'])
        self.assertTrue(m.health())
        self.assertEqual(self.values(p.condition)[2:4],['5','00:00:35'])
        m.result(True)
        m.update(stats={'刷新':1})
        self.render()
        self.assertFalse(p.alert.winfo_manager())
        self.assertEqual(p.badge['text'],'暂无提示')

    def test_finished_history_and_new_run_reset(self):
        m=self.engine()
        m.update(active=True,funds=30,pacts={'远见':65})
        self.time=15
        m.update(funds=32)
        m.timing('刷新',.182)
        m.finish()
        self.app.last_engine215,self.app.engine=self.app.engine,None
        self.time+=90
        p=self.render()
        self.assertIn('上次运行',p.status['text'])
        self.assertIn('结束档位',p.status['text'])
        self.assertIn('结束余额  32',p.balance['text'])
        self.assertEqual(p.kpis[0]['text'],'00:00:15')
        self.assertEqual(p.trend.data,(182.,))
        self.engine()
        self.render()
        self.assertIn('本次运行',p.status['text'])
        self.assertFalse(p.trend.points)
        self.assertFalse(p.pact_rows)
        self.assertEqual(p.kpis[-1]['text'],ui.DASH)

    def test_transient_snapshot_failure_recovers(self):
        m=self.engine()
        m.update(active=True)
        self.app.engine.metrics=SimpleNamespace(snapshot=Mock(side_effect=[OSError('bad'),m.snapshot()]))
        self.assertIn('暂时无法',self.render().warning['text'])
        self.assertFalse(self.render().alert.winfo_manager())

    def test_stopped_runs_completed_while_away_can_reuse_an_address(self):
        # Reproduce allocator reuse deterministically, even outside CPython.
        with patch.object(ui, 'id', new=lambda obj: 101, create=True):
            for n in (7, 8, 9):
                m = self.engine()
                m.update(active=True, funds=n, stats={'刷新':n}, pacts={'远见':n})
                self.time += 60
                m.finish()
                self.app.last_engine215, self.app.engine = self.app.engine, None
                if n == 8:
                    continue
                p = self.render()
                self.assertEqual(p.kpis[1]['text'], f'{n}.0')
                self.assertIn(f'结束余额  {n}', p.balance['text'])
                self.assertEqual(p.pact_rows['远见'][2]['text'], str(n))

    def test_rates_match_export_before_foreground_and_after_focus_loss(self):
        m = self.engine()
        m.update(pacts={'远见':3})
        p = self.render()
        self.assertEqual(self.values(p.kpis[1:3]), [ui.DASH, ui.DASH])
        self.assertEqual(p.pact_rows['远见'][-1]['text'], ui.DASH)
        m.update(active=True)
        self.time = 60
        m.update(active=False, stats={'刷新':30})
        self.time += 120
        m.finish()
        engine = self.app.engine
        engine.snapshot = lambda: SimpleNamespace(running=False, elapsed=180, funds=None,
                                                  last_error='', stop_reason='停止')
        engine.session = SimpleNamespace(stats={'刷新':30})
        summary = dashboard215.summary(engine)
        self.assertIn('00:03:00', summary['status'])
        rate = next(row[3] for row in metrics_export._rows(engine)
                    if row[:3] == ('效率','刷新','每分钟次数'))
        self.assertEqual(rate, 30.)
        self.assertEqual(self.render().kpis[1]['text'], str(rate))
        self.assertIn(f'每分钟刷新  {rate}', summary['rate'])

    def test_narrow_screen_reflows_and_scrolls(self):
        m=self.engine()
        m.update(active=True,pacts={'远见':234,'奥术':321})
        for _ in range(5):
            m.result(False,'重新核对窗口标定。'*10)
        p=self.render()
        self.host.itemconfigure(self.window,width=545)
        self.root.update()
        self.assertTrue(p._compact)
        self.assertGreater(p.health.master.winfo_y(),p.funds.master.winfo_y())
        self.assertLessEqual(p.frame.winfo_reqwidth(),545)
        self.assertGreater(p.warning.winfo_height(),self.app.f_body_bold.metrics('linespace'))
        self.host.configure(scrollregion=self.host.bbox('all'))
        self.host.yview_moveto(1)
        self.assertGreater(self.host.yview()[0],0)
        self.host.itemconfigure(self.window,width=960)
        self.root.update()
        self.assertFalse(p._compact)
        self.assertEqual(p.health.master.winfo_y(),p.funds.master.winfo_y())

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__=='__main__':
    unittest.main()
