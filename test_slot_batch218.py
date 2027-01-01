"""Per-snapshot matching is deterministic. No external input or UI."""
import threading
from unittest import TestCase
from unittest.mock import patch, Mock

import front_library as fl
import reward_bench as rb
from test_reward import scene


class BatchCases(TestCase):
    def setUp(self):
        rb._schedule.last=None
        self.bank=fl.Library.__new__(fl.Library)
        self.stop=threading.Event()
        self.threads=set(threading.enumerate())
        self.worker=patch.object(rb,'_worker_limit',return_value=3)
        self.worker.start()
        self.addCleanup(self.worker.stop)
        self.hit=fl.Match('测试',2,16,.35)

    def tearDown(self):
        self.assertFalse([t for t in threading.enumerate() if t not in self.threads and t.name.startswith('bench-slot')])

    def test_order_and_card_identity_do_not_depend_on_finish_order(self):
        event=threading.Event()
        def identify(slot):
            if slot==5:
                self.assertTrue(event.wait(3))
            if slot==7:
                event.set()
            return fl.Match(str(slot),slot,16,.35)
        self.bank.match=identify
        out=rb._batch_match(self.bank,{i:i for i in (5,6,7,9)},3,None)
        self.assertEqual(list(out), [5,6,7,9])
        self.assertEqual([out[i].id for i in out],list(out))

    def test_cancel_discards_pending_results_and_fresh_run_works(self):
        started=[]
        def interrupted(tile):
            started.append(threading.current_thread())
            self.stop.set()
            return self.hit
        self.bank.match=interrupted
        snap=rb.inspect(scene([1,2,3,4,5,7]))
        snap.recognize(self.bank,stopped=self.stop.is_set)
        self.assertTrue(snap.incomplete)
        self.assertEqual(snap.hits,{})
        self.assertTrue(1<=len(started)<=3)
        self.stop.clear()
        self.bank.match=lambda tile:self.hit
        snap.recognize(self.bank,stopped=self.stop.is_set)
        self.assertFalse(snap.incomplete)
        self.assertEqual(sorted(snap.hits),[1,2,3,4,5,7])

    def test_error_propagates_and_drops_partial_identity(self):
        self.bank.match=Mock(side_effect=ValueError('invalid data'))
        target=rb.inspect(scene([0,1,2,3]))
        with self.assertRaisesRegex(ValueError,'invalid data'):
            target.recognize(self.bank)
        self.assertTrue(target.incomplete)
        self.assertFalse(target.hits)

    def test_custom_object_and_small_delta_remain_serial(self):
        obj=Mock()
        for bank in [self.bank,obj]:
            bank.match=Mock(return_value=self.hit)
        with patch.object(rb,'_batch_match',side_effect=AssertionError('unexpected pool')):
            snap=rb.inspect(scene([0,1,2,3])).recognize(obj)
            self.assertEqual(obj.match.call_count,4)
            row=rb.inspect(scene([0,1,2,3,6])).recognize(self.bank,snap)
            self.assertEqual(self.bank.match.call_count,1)
            self.assertEqual(row.reused,{0,1,2,3})
            self.assertEqual(list(row.hits), [0,1,2,3,6])

    def test_repeat_or_hint_collision_never_reuses_a_match(self):
        self.bank.match=Mock(return_value=self.hit)
        before=rb.inspect(scene([1,2,3])).recognize(self.bank)
        self.assertEqual(len(before.hits),3)
        self.bank.match=Mock(return_value=None)
        with patch.object(rb,'_batch_match',side_effect=AssertionError('should run serially')):
            current=rb.inspect(scene([1,2,3])).recognize(self.bank)
        self.assertEqual(self.bank.match.call_count,3)
        self.assertFalse(current.hits)
        self.assertFalse(current.incomplete)

    def test_limit_tracks_available_cores(self):
        self.worker.stop()
        for cores,threads in ((None,1),(1,1),(3,1),(4,2),(7,2),(8,4),(16,4)):
            with self.subTest(cores=cores),patch.object(rb.os,'process_cpu_count',return_value=cores,create=True):
                self.assertEqual(rb._worker_limit(),threads)

