"""V2.17 UI checks. Never register global hotkeys or open a game window."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import tkinter as tk

import auto_clicker as ac
import core,workspace_ui as ui
import stack_cards


class Messages(unittest.TestCase):
    def test_routing(self):
        for text,page in [('持续无法确认商店','cal'),('已开启卖牌，缺少本体','cards'),
                          ('请先核对分组','rules'),('连点间隔不正确','prefs'),('写入磁盘失败','logs')]:
            self.assertEqual(ui.advice(text)[0],page)

    def test_frozen_clock_retains_newest(self):
        import run_session
        from datetime import datetime
        with tempfile.TemporaryDirectory() as folder,patch('run_session.datetime',wraps=datetime) as clock:
            clock.now.return_value=datetime(2026,12,31,13,42,15,990000)
            for i in range(58):
                run_session.sample(folder,f'reason-{i}',{},{})
            reports=sorted(Path(folder).rglob('case-*.html'))
            self.assertEqual(len(reports),50)
            for i,file in enumerate(reports,8):
                self.assertIn(f'<h2>reason-{i}</h2>',file.read_text('utf8'))

    def test_severity(self):
        self.assertEqual(ui.severity('出错，已停止：购买失败'),'error')
        self.assertEqual(ui.severity('刷新后商店未变化，允许再次检查并重试刷新。'),'warn')
        self.assertEqual(ui.severity('已停止（运行 52 秒）'),'info')


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base=Path(folder.name)
        self.root=tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.enterContext(patch.object(ac,'app_dir',return_value=self.base))
        self.enterContext(patch.object(ac.AutoClickerApp,'_setup_hotkeys'))
        self.backend=self.enterContext(patch.object(ac.winapi,'WindowsBackend')).return_value
        self.foreground=self.enterContext(patch.object(ac.winapi,'is_foreground'))
        self.origin=self.enterContext(patch.object(ac.winapi,'get_client_origin'))
        self.engine=self.enterContext(patch.object(ac,'Engine'))
        self.app=ac.AutoClickerApp(self.root)
        self.ui=self.app.ui
        self.errors=[]
        self.root.report_callback_exception=lambda *e:self.errors.append(e)
        self.addCleanup(self.clean)

    def clean(self):
        self.root.update_idletasks()
        for job in self.root.tk.call('after','info'):
            self.root.after_cancel(job)
        self.assertFalse(self.backend.mock_calls)
        self.foreground.assert_not_called()
        self.origin.assert_not_called()
        self.engine.assert_not_called()
        self.assertFalse(self.errors)

    def test_pages_without_configuration(self):
        for key in ui.PAGES:
            self.ui.show(key)
            self.root.update_idletasks()
            self.assertEqual(self.ui.title['text'],ui.PAGES[key])
        self.assertFalse(self.ui.check())
        self.assertTrue(self.ui.message)
        self.ui.dismiss()
        self.assertTrue(self.ui.dismissed)

    def test_inputs_toggles_and_save(self):
        a=self.app
        a.var_money_region.set('1788,808,44,26')
        a.var_threshold.set(.94)
        a.game_ui_mode.set('100')
        a.chk_corner.invoke()
        self.assertTrue(a._save_config_silent())
        cfg=core.load_config_file(self.base/'config.json')
        self.assertEqual(cfg.threshold,.94)
        self.assertEqual(cfg.money_region_tuple(),(1788,808,44,26))
        self.assertEqual(cfg.game_ui_mode,'100')
        self.assertFalse(cfg.corner_stop)
        a.var_click_interval.set('??')
        self.assertFalse(a._save_config_silent())
        self.assertEqual(self.ui.message[0],'配置未保存')
        a.var_click_interval.set('140')
        self.assertTrue(a._save_config_silent())
        self.assertTrue(self.ui.dismissed)

    def test_start_guards(self):
        self.assertIn('等待初始化',self.app.var_status.get())
        with patch.object(self.app,'_read_config_from_ui') as read:
            self.app._start_clicking()
            self.assertIn('初始化',self.ui.local_status.get())
            self.ui.warming=True
            self.app._handle_hotkey('start')
            self.ui.warming=False
            self.ui.ready=True
            self.app._handle_hotkey('start')
            self.assertIn('截图',self.ui.local_status.get())
            self.app._enqueue_hotkey('start')
            self.ui.pending=False
            self.app._drain_events()
            read.assert_not_called()
        self.app._start_clicking()
        self.assertEqual(self.ui.message[0],'启动失败')
        self.assertIsNone(self.app.engine)
        self.ui.show('prefs')
        self.assertFalse(self.ui.dismissed)
        self.ui.dismiss()
        self.app._set_running_ui(True)
        self.assertEqual(self.app.btn_screen_test['state'],'disabled')
        self.assertEqual(self.app.btn_stop['state'],'normal')
        with patch.object(self.app,'_screen_panel',Mock()),patch.object(self.app,'_stop_clicking') as stop:
            self.app._handle_hotkey('stop')
            stop.assert_called_once()
        self.app._set_running_ui(False)
        self.assertEqual(self.app.btn_start['state'],'normal')
        self.assertEqual(self.app.btn_coin_builtin['state'],'disabled')

    def test_local_roster(self):
        a=self.app
        stack_cards.apply(a,{'雪猎'},True,False)
        self.assertTrue(a._is_template_enabled(0))
        a._template_cards[0]['controls'][1].invoke()
        self.assertFalse(a._is_template_enabled(0))
        a._template_cards[0]['controls'][1].invoke()
        a.var_region.set('362,800,1312,279')
        a.var_click_x.set('1801')
        a.var_click_y.set('727')
        a.var_bench_region.set('273,589,1230,192')
        self.assertTrue(self.ui.check(),self.ui.message)
        Path(a.template_bodies[0]).unlink()
        self.assertFalse(self.ui.check())
        self.assertIn('本体',self.ui.message[1])

    def test_counting_and_filtered_log(self):
        a=self.app
        a._append_log('已恢复')
        a._append_log('刷新后商店未变化，允许再次检查并重试刷新。')
        a._append_log('出错，已停止：测试错误')
        self.ui.filter('error')
        self.assertIn('测试错误',a.log_text.get('1.0','end'))
        self.assertNotIn('重试',a.log_text.get('1.0','end'))
        self.assertTrue(any('重试' in l for l in a._log_history))
        self.ui.filter('warn')
        self.assertIn('重试',a.log_text.get('1.0','end'))
        self.assertNotIn('已恢复',a.log_text.get('1.0','end'))
        self.assertEqual(self.ui.errors,1)
        self.assertEqual(self.ui.warns,1)

    def test_stopped_state(self):
        eng=Mock()
        eng.is_alive.return_value=False
        eng.snapshot.return_value=core.EngineState(last_error='无法确认商店')
        eng.session.stats={'出售':3,'奖励出售':2}
        self.app.engine=eng
        self.app._on_engine_finished(self.app._engine_generation)
        self.assertEqual(self.ui.message[0],'运行已停止')
        self.assertEqual(self.ui.metrics['出售次数']['text'],'3')


    def test_unverified_hotkey_and_review_flow(self):
        from types import SimpleNamespace
        self.assertEqual(self.ui.page,'welcome')
        self.ui.ready=True
        with patch.object(ui,'verify') as verify:
            self.app._handle_hotkey('start')
            verify.assert_not_called()
            self.assertIsNone(self.app.engine)
        result=SimpleNamespace(state='仅商店裁图',warnings=[],headline=lambda:'裁图')
        self.ui.record_scan(result,'本地截图')
        self.ui.finish_scan()
        self.assertTrue(self.ui.pending)
        result.state='普通商店'
        self.ui.record_scan(result,'本地截图')
        self.ui.finish_scan()
        self.assertFalse(self.ui.pending)
        self.assertEqual(self.ui.page,'home')
        self.assertIsNone(self.app.engine)
        self.assertTrue(self.ui.start_allowed())
        self.ui.record_scan(result,'本地截图')
        self.assertFalse(self.ui.reviewed)
        self.assertFalse(self.ui.start_allowed())
        self.assertIn('资金未确认',self.ui.holdings['text'])

    def test_all_names_and_complete_errors(self):
        a=self.app
        stack_cards.apply(a,set(stack_cards.NAMES),True,False)
        a.var_target.set('明日方舟 测试窗口'*14)
        self.ui.show('home')
        self.assertIn(a.var_target.get(),self.ui.steps[0][1]['text'])
        for name in stack_cards.NAMES:
            self.assertIn(name,self.ui.steps[2][1]['text'])
        text='配置错误，具体原因\n'*45+'完整显示'
        self.ui.error('测试',text)
        self.assertEqual(self.ui.long_error.get('1.0','end-1c'),text)
        self.assertIn(text,self.ui.latest['text'])

    def test_startup_worker_reports_and_recovers(self):
        import startup_check
        from queue import SimpleQueue
        queue=SimpleQueue()
        cfg=self.app._read_config_from_ui()
        with patch.object(startup_check.regions,'predict',side_effect=ValueError('模型不可用')):
            startup_check.check(cfg,self.ui.assets,queue)
        self.ui.jobs=queue
        self.ui.poll_check()
        self.assertFalse(self.ui.ready)
        self.assertIn('模型不可用',self.ui.message[1])
        self.assertEqual(self.ui.stage_rows[4][2]['text'],'待设置')
        startup_check.check(cfg,self.ui.assets,queue)
        self.ui.poll_check()
        self.assertTrue(self.ui.ready)
        self.assertTrue(self.ui.dismissed)
        self.assertTrue(self.ui.pending)
        self.assertEqual(self.ui.stage_rows[3][2]['text'],'已就绪')

    def test_initialization_failure_and_retry(self):
        u=self.ui
        u.ready=True
        self.app.var_click_interval.set('??')
        u.initialize()
        self.assertFalse(u.ready)
        self.assertFalse(u.warming)
        self.assertEqual(u.retry_btn['state'],'normal')
        self.assertEqual(u.snap_btn['state'],'disabled')
        self.assertIn('初始化失败',self.app.var_status.get())
        u.dismiss()
        self.app._handle_hotkey('start')
        self.assertFalse(u.dismissed)
        self.app.var_click_interval.set('140')
        with patch.object(ui,'Thread') as thread:
            thread.return_value.start.side_effect=RuntimeError('线程启动失败')
            u.initialize()
            self.assertIn('线程启动失败',u.message[1])
            self.assertFalse(u.warming)
            thread.return_value.start.side_effect=None
            thread.return_value.is_alive.return_value=False
            u.initialize()
            u.jobs.put((0,'active','载入中'))
            u.poll_check()
            self.assertIn('检查意外中断',u.message[1])
            u.initialize()
            u.initialize()
            self.assertEqual(thread.call_count,3)
            self.assertEqual(u.retry_btn['state'],'disabled')
            self.assertTrue(u.warming)
            for i in range(len(u.stage_rows)):
                u.jobs.put((i,'active','载入中'))
                u.jobs.put((i,'ok','已载入'))
            u.jobs.put((None,'done',''))
            u.poll_check()
        self.assertTrue(u.ready)
        self.assertTrue(u.dismissed)
        self.assertEqual(u.snap_btn['state'],'normal')
        self.assertIn('待核对',self.app.var_status.get())

    def test_small_window_large_font(self):
        a,u=self.app,self.ui
        # Process native map events without running the launch timer or hotkey poll.
        for job in self.root.tk.call('after','info'):
            if self.root.tk.call('after','info',job)[1]=='timer':
                self.root.tk.call('after','cancel',job)
        self.root.attributes('-alpha',0.0)
        self.root.geometry(f'{a.px(830)}x{a.px(535)}+0+0')
        self.root.deiconify()
        a._set_ui_font_scale(1.30,persist=False)
        self.root.update()
        for key in ui.PAGES:
            u.show(key)
            self.root.update()
            self.assertTrue(a.content.winfo_ismapped(),key)
            self.assertEqual(len(a.scroll_canvas.find_all()),1,key)
            self.assertGreaterEqual(a.content.winfo_width(),a.scroll_canvas.winfo_width(),key)
        u.show('welcome')
        u.error('初始化失败','区域定位  模型文件不可用，无法载入本地识别模块。'*6)
        self.root.update_idletasks()
        self.assertGreater(u.body.winfo_height(),a.px(60))
        for w in (a.lbl_status,u.title,a.btn_start,a.btn_stop,a.btn_screen_test,u.retry_btn,u.skip,u.saved):
            self.assertTrue(w.winfo_ismapped(),w)
            self.assertGreaterEqual(w.winfo_width(),w.winfo_reqwidth(),w)

    def test_read_only_panel_strip_and_details(self):
        import screen_panel,screen_test,game_ui
        import numpy as np
        from PIL import Image
        panel=screen_panel.open_panel(self.app)
        rgb=np.zeros((279,1312,3),np.uint8)
        result=screen_test.Result(game_ui.detect(rgb,strip=True),'auto',None)
        result.add((1,2,3,4),'1 超长的干员名称和出现场次  匹 0.999',lane='card')
        panel.queue.put((rgb,Image.fromarray(rgb),result))
        panel.poll()
        self.assertIn(result.marks[0].text,panel.listing.get('1.0','end'))
        self.assertEqual(panel.ten['state'],'disabled')
        self.assertEqual(panel.five['state'],'disabled')
        panel.toggle_details()
        panel.toggle_details()
        panel.accept()
        self.assertTrue(self.ui.pending)
        self.assertIsNone(self.app._screen_panel)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()

