"""In-memory end-to-end faults in one run must never break the next run."""
from unittest import TestCase
from unittest.mock import patch, Mock
import core, viewport, game_ui
from test_refresh217 import Replay
import tempfile


class Shutdown(TestCase):
    def test_diagnostics_fail_during_exception(self):
        api=Replay()
        e=api.engine
        done=Mock()
        log=[]
        e._finished_callback=done
        e._log_callback=log.append
        api.cfg.strategy.update(samples=True,replay=True,miss_tracking=True)
        previous=viewport.observer.get(),game_ui.active.get()
        def fail_click(*a):
            # Recorder.clear also runs during initialization. Inject its
            # failure only once the actual purchase has started.
            e.recorder.clear=Mock(side_effect=RuntimeError("回放缓存"))
            raise RuntimeError("交易取消，未确认")
        api.click=fail_click
        with tempfile.TemporaryDirectory() as folder:
            e.diagnostic_root=folder
            with patch("run_session.Session.log_error",side_effect=OSError("目录已满")), \
                    patch("transaction_replay.Recorder.error",side_effect=ValueError("时间戳")), \
                    patch("transaction_replay.Recorder.finish",side_effect=OSError("只读")), \
                    patch("miss_tracker.Tracker.close",side_effect=RuntimeError("背景复核")), \
                    patch("runtime_metrics.RuntimeMetrics.finish",side_effect=RuntimeError("末次统计")), \
                    patch("shop_recovery.release_captures",side_effect=OSError("释放")):
                with self.assertRaisesRegex(AssertionError,"交易取消，未确认"):
                    api.run(lambda *_:core.MatchResult(.99,95,150,0,24,24))
        self.assertEqual(e.state.last_error,"交易取消，未确认")
        self.assertFalse(e.state.running)
        self.assertIsNone(e.recorder)
        self.assertEqual(previous,(viewport.observer.get(),game_ui.active.get()))
        done.assert_called_once_with()
        for s in ("目录已满","时间戳","只读","回放缓存","背景复核","末次统计","释放"):
            self.assertIn(s,"".join(log))

    def test_tracking_failure_when_stopped_is_not_transaction_error(self):
        api=Replay()
        done=Mock()
        api.engine._finished_callback=done
        with patch("miss_tracker.Tracker.close",side_effect=OSError("只读")):
            api.run()
        self.assertFalse(api.engine.state.last_error)
        self.assertFalse(api.engine.state.running)
        done.assert_called_once_with()

