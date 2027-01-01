"""Main-window integration, isolated settings and mocked input endpoints."""
import unittest
from unittest.mock import patch, Mock
import core
import workspace_tools as tools
import test_workspace_ui as fixture


class Tools(unittest.TestCase):
    setUp = fixture.WorkspaceTests.setUp
    clean = fixture.WorkspaceTests.clean

    def saved(self):
        return core.load_config_file(self.base / "config.json").strategy

    def test_diagnostics_follow_master_and_retain_preferences(self):
        self.ui.show('tools')
        panel = self.ui.tools
        flags = panel.flags
        self.assertTrue(flags['samples'][0].get())
        self.assertTrue(flags['miss_tracking'][0].get())
        self.assertFalse(flags['replay'][0].get())
        flags['miss_tracking'][1].invoke()
        self.assertFalse(self.saved()['miss_tracking'])
        flags['miss_tracking'][1].invoke()
        flags['replay'][1].invoke()
        self.assertTrue(self.saved()['replay'])
        flags['samples'][1].invoke()
        self.assertFalse(self.saved()['samples'])
        for key in ('replay','miss_tracking'):
            self.assertEqual(str(flags[key][1]['state']),'disabled')
            flags[key][1].invoke()
            self.assertTrue(self.saved()[key])
        flags['samples'][1].invoke()
        self.assertTrue(self.saved()['samples'])
        self.assertTrue(flags['replay'][0].get())
        self.assertEqual(str(flags['replay'][1]['state']),'normal')

    def test_failed_write_restores_controls_and_flags(self):
        self.ui.show('tools')
        flags = self.ui.tools.flags
        old = dict(self.app.strategy)
        with patch.object(self.app,'_save_config_silent',return_value=False):
            flags['replay'][1].invoke()
            self.assertEqual(self.app.strategy,old)
            self.assertFalse(flags['replay'][0].get())
            self.ui.show('prefs')
            panel = self.ui.speed_panel
            panel.buttons['auto'].invoke()
            self.assertEqual(self.app.strategy,old)
            self.assertEqual(panel.mode,'manual')

    def test_speed_changes_preserve_user_intervals_and_protection(self):
        self.app.var_click_interval.set('141')
        self.app.strategy['protected_slots']=[1,10]
        self.ui.show('prefs')
        panel=self.ui.speed_panel
        self.assertEqual(panel.mode,'manual')
        for key in ('auto','safe','standard','fast','manual'):
            panel.buttons[key].invoke()
            self.assertEqual(panel.mode,key)
            cfg = core.load_config_file(self.base/'config.json')
            self.assertEqual(cfg.strategy['speed_mode'],key)
            self.assertEqual(cfg.click_interval_ms,141)
            self.assertEqual(cfg.strategy['protected_slots'],[1,10])

    def test_video_and_modal_tools_lock_start_including_delayed_hotkey(self):
        a=self.app
        self.ui.warming=self.ui.pending=False
        self.ui.ready=True
        with patch.object(a,'_read_config_from_ui') as read,patch('video_test.open_dialog') as video:
            for key in ('_video_panel','_offline_dialog'):
                setattr(a,key,True)
                a._handle_hotkey('start')
                a._start_clicking()
                a._enqueue_hotkey('start')
                tools.launch(self.ui,'video')
                self.assertFalse(tools._set(self.ui,{'speed_mode':'fast'}))
                setattr(a,key,None)
                a._drain_events()
            read.assert_not_called()
            video.assert_not_called()
            tools.launch(self.ui,'video')
            video.assert_called_once_with(a)

    def test_folder_counter_is_scoped_to_this_program_directory(self):
        self.ui.show('tools')
        p=self.ui.tools
        for directory,pattern,label in p.folders:
            root=self.base/directory
            root.mkdir(exist_ok=True,parents=True)
            (root/pattern.replace('*','test1')).write_text('test','utf8')
            (root/'notes.txt').write_text('test','utf8')
        p.update(True)
        for _,_,label in p.folders:
            self.assertEqual(label['text'],'1 份')

    def test_export_preserves_finished_run_and_never_starts_engine(self):
        a=self.app
        with patch('metrics_export.save_dialog') as export:
            tools.export(self.ui)
            export.assert_not_called()
            a.last_engine215=Mock()
            tools.export(self.ui)
            export.assert_called_once_with(a)

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == '__main__':
    unittest.main()

