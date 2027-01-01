"""Regression tests using synthetic images only, with no real input backend."""
import unittest
from rising_replay import Rising,Sequence

class RisingFinal(unittest.TestCase):
    def test_final_veto_recovers_without_skipping_purchase_verification(self):
        for mode,reserve in (('auto',False),('90',True)):
            with self.subTest(mode=mode):
                case=Rising('late',1,onset=155,duration=20,mode=mode,reserve=reserve)
                result=case.run()
                self.assertEqual(result['result'],'confirmed')
                self.assertEqual(case.observations[2][1],'blank94')
                self.assertEqual(case.final[0],156.)
                self.assertGreater(result['first_ms'],175.)
                self.assertEqual(result['purchase_clicks'],2)
                self.assertEqual(case.engine.session.row.occupied,{1,9})
                if reserve:self.assertGreaterEqual(case.funds_reads,3)

    def test_repeated_verified_veto_counts_capture_towards_bounded_delay(self):
        for cost in (0,1,8):
            case=Rising('verify',cost)
            result=case.run()
            self.assertEqual(result['result'],'confirmed')
            self.assertEqual(result['verification_attempts'],13)
            self.assertEqual(case.verified[1]-case.verified[0],2*cost)
            self.assertGreaterEqual(result['veto_span_ms'],156.)
            if cost<8:
                self.assertEqual(case.waited[:3],[4.-2*cost,8.-2*cost,16.-2*cost])
                self.assertLessEqual(max(case.waited),16.)
            else:
                self.assertEqual(case.waited,[])

    def test_interrupted_backoff_does_not_capture_again(self):
        case=Rising('verify',1,fault='wait')
        result=case.run()
        self.assertEqual(result['refresh_count'],1)
        self.assertEqual(result['purchase_clicks'],0)
        self.assertEqual(result['verification_attempts'],2)
        self.assertEqual(case.engine.state.stop_reason,'stop during backoff')
        self.assertEqual(case.observations[-1][1],'hit94')

    def test_stop_and_corner_abort_at_last_or_verification_frame(self):
        for what in ('late','verify'):
            for why in ('stop','corner'):
                with self.subTest(what=what,why=why):
                    case=Rising(what,1,onset=155,fault=why)
                    result=case.run()
                    self.assertEqual(result['refresh_count'],1)
                    self.assertEqual(result['purchase_clicks'],0)
                    self.assertIn('紧急停止' if why=='corner' else 'stop at capture',
                                  case.engine.state.stop_reason)

    def test_disappearance_does_not_reset_refresh_floor(self):
        for reserve in (False,True):
            case=Rising('gone',1,reserve=reserve)
            result=case.run()
            self.assertEqual(result['purchase_clicks'],0)
            self.assertGreaterEqual(result['next_refresh_ms'],155.)

    def test_disabled_profile_is_unchanged(self):
        case=Rising('late',1,onset=155,mode='off')
        self.assertEqual(case.run()['result'],'miss')
        self.assertEqual(len(case.refresh),2)
        self.assertFalse(case.events)
