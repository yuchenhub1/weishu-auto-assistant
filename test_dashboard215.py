import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock,patch
from threading import Event
from queue import SimpleQueue
import numpy as np

import dashboard215 as dash
from core import EngineState


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.view=Mock()
        self.view.is_foreground.return_value=True
        self.view.client_size.return_value=(1280,720)
        self.view.client_origin.return_value=(13,37)
        self.rgb=self.view.grab.return_value=np.zeros((720,1280,3),np.uint8)
        self.cfg=SimpleNamespace(target_window='game',relative_to_window=True)

    def test_summary(self):
        self.assertEqual(dash.summary(None)['购买'],'0')
        progress=SimpleNamespace(values={'远见':14},targets={'远见':20,'炎':90})
        session=SimpleNamespace(stats=Counter(购买=7,刷新=100),progress=progress,
                                action='等待奖励',holdings='锏×2',mode='叠层')
        snap=EngineState(running=True,elapsed=120,funds=0)
        engine=SimpleNamespace(session=session,snapshot=lambda:snap)
        data=dash.summary(engine)
        self.assertEqual(data['购买'],'7')
        self.assertIn('00:02:00',data['status'])
        self.assertIn('50.0',data['rate'])
        self.assertIn('14/20',data['pacts'])
        self.assertIn('—/90',data['pacts'])
        self.assertEqual(data['holding'],'锏×2')
        snap.running=False
        snap.stop_reason='按键停止'
        self.assertEqual(dash.summary(engine)['action'],'按键停止')

    def test_foreground_required(self):
        self.view.is_foreground.return_value=False
        with self.assertRaisesRegex(ValueError,'前台'):
            dash.capture(self.view,self.cfg,(13,37))
        self.view.grab.assert_not_called()

    def test_move_during_capture(self):
        self.view.client_origin.side_effect=[(13,37),(14,38)]
        with self.assertRaisesRegex(ValueError,'变化'):
            dash.capture(self.view,self.cfg,(13,37))

    def test_worker_reads_only(self):
        queue=SimpleQueue()
        stop=Event()
        with patch.object(dash.live_preview,'inspect',return_value={'money':'49'}) as inspect:
            self.assertTrue(dash._WORKER.acquire(False))
            dash._work(self.view,self.cfg,(13,37),stop,queue)
            self.assertEqual(queue.get_nowait()[1],{'money':'49'})
            self.assertFalse(dash._WORKER.locked())
            self.view.grab.assert_called_once_with((13,37,1280,720))
            inspect.assert_called_once_with(self.rgb,self.cfg)
        self.view.click.assert_not_called()
        self.view.key_tap.assert_not_called()
        self.view.drag.assert_not_called()

    def test_closed_prevents_capture(self):
        stop=Event()
        stop.set()
        self.assertTrue(dash._WORKER.acquire(False))
        dash._work(self.view,self.cfg,(13,37),stop,SimpleQueue())
        self.assertFalse(dash._WORKER.locked())
        self.view.grab.assert_not_called()
