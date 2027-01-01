"""F07 boundaries exercised on synthetic pixels, a fake backend and a virtual clock."""
import unittest
from unittest.mock import patch

import core
import game_ui
import safe_resume
import shop_recovery
import test_safe_resume as base
import viewport
from test_reward_stability import strip


class ResumeEdges(unittest.TestCase):
    setUp = base.SafeResume.setUp
    tearDown = base.SafeResume.tearDown

    def attempt(self, frame=None):
        return self.e._idle_recheck(self.safe, self.layout, RuntimeError(base.SHOP), frame)

    def moving(self):
        rgb = self.b.frame.copy()
        rgb[800:854,361:1674] = 0
        self.assertTrue(game_ui.cards_rising(rgb, 90))
        self.assertTrue(game_ui.detect(rgb).matches(self.cfg.region_tuple()))
        self.assertFalse(shop_recovery._changed(
            self.safe.shop, shop_recovery._signature(rgb[800:1079,361:1674])))
        return rgb

    def test_moving_frames_cannot_confirm_recovery(self):
        row = self.moving()
        self.b.grab_shop.side_effect = lambda _: row.copy()
        self.assertFalse(self.attempt())
        self.assertEqual(self.b.grab_shop.call_count, 6)
        self.assertFalse(self.s.stats['恢复'])

    def test_animation_breaks_consecutive_votes_then_still_frames_pass(self):
        stable = self.b.frame.copy
        self.b.grab_shop.side_effect = [stable(), self.moving(), stable(), stable()]
        self.assertTrue(self.attempt())
        self.assertEqual(self.b.grab_shop.call_count, 4)
        self.assertEqual(self.s.stats['恢复'], 1)

    def test_reward_during_animation_is_a_veto(self):
        reward = self.moving()
        reward[800:843,361:1673] = strip()[:43]
        self.assertTrue(game_ui.cards_rising(reward, 90))
        self.assertTrue(core.reward_pending(reward[800:1079,361:1674]))
        self.b.grab_shop.side_effect = [self.b.frame.copy(), reward, self.b.frame.copy(), self.b.frame.copy()]
        self.assertFalse(self.attempt())
        self.assertEqual(self.b.grab_shop.call_count, 2)

    def test_exit_during_second_wait_discards_the_first_frame(self):
        for obj, key, value in ((self.b,'active',False),(self.e,'_episode',object())):
            self.safe.mark(self.layout)
            self.b.grab_shop.reset_mock()
            before = getattr(obj,key)
            def wait(_):
                if self.b.grab_shop.call_count == 1:
                    setattr(obj,key,value)
                return False
            with self.subTest(key=key), patch.object(self.e._stop_event,'wait',wait):
                self.assertFalse(self.attempt())
                self.assertEqual(self.b.grab_shop.call_count, 1)
            setattr(obj,key,before)

    def check_last_guard(self, change):
        def size(_):
            if self.e.front_library.match.call_count == 2:
                change()
            return self.layout.size
        with patch.object(self.b,'client_size',size):
            self.assertFalse(self.attempt())
        self.assertEqual(self.b.grab_shop.call_count, 2)
        self.assertFalse(self.s.stats['恢复'])
        self.assertFalse(self.s.recovery._settling)

    def test_stop_during_last_window_check(self):
        self.check_last_guard(self.e.request_stop)

    def test_focus_lost_during_last_window_check(self):
        self.check_last_guard(lambda: setattr(self.b,'active',False))

    def test_reward_started_during_last_window_check(self):
        self.check_last_guard(lambda: setattr(self.e,'_episode',object()))

    def test_timeout_during_last_window_check(self):
        with patch.object(safe_resume,'monotonic',return_value=0.) as clock:
            self.check_last_guard(lambda: setattr(clock,'return_value',3.))

    def test_failed_frame_review_consumes_timeout_budget(self):
        frame = viewport.Frame(self.b,self.layout)
        self.b.grab_shop.reset_mock()
        inspect = self.safe._shop
        with patch.object(safe_resume,'monotonic',return_value=0.) as clock:
            def slow(old):
                if old is frame:
                    clock.return_value = 3.1
                return inspect(old)
            with patch.object(self.safe,'_shop',slow):
                self.assertFalse(self.attempt(frame))
        self.b.grab_shop.assert_not_called()
        self.e._stop_event.wait.assert_not_called()


if __name__ == '__main__':
    unittest.main()
