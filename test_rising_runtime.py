"""Run only virtual clocks, synthetic rows and the in-memory Replay backend."""
import unittest
from unittest.mock import patch

import core
import game_ui
from test_refresh217 import Replay
from test_refresh_transition import shot
from test_rising_cards import incoming


class RuntimeVeto(unittest.TestCase):
    def setUp(self):
        self.stable = shot()
        self.moving = incoming()
        self.box = (362,800,1312,279)
        token = game_ui.active.set((90,1920))
        self.addCleanup(game_ui.active.reset, token)

    def test_initial_and_cached_frames_require_a_fresh_row(self):
        for mode in ('auto', '90'):
            guard = game_ui.ScaleGuard(mode)
            self.assertIsNone(game_ui.resolve(self.moving, mode, self.box))
            self.assertEqual(game_ui.resolve(self.stable, mode, self.box), (90,1920))
            self.assertTrue(guard.ready(self.stable,self.box,now=1.))
            self.assertTrue(game_ui._gaps_present(self.moving,guard._columns))
            self.assertFalse(guard.ready(self.moving,self.box,now=1.01))
            self.assertFalse(guard.ready(self.stable*0,self.box,now=1.08))
            self.assertTrue(guard.ready(self.stable,self.box,now=1.16))
            self.assertEqual(game_ui.active.get(), (90,1920))
        with self.assertRaisesRegex(RuntimeError,'重新标定'):
            game_ui.resolve(self.stable,'auto',(145,800,1312,279))

    def test_bounded_wait_and_profile_isolation(self):
        guard = game_ui.ScaleGuard('auto')
        for i in range(11):
            self.assertFalse(guard.ready(self.moving,self.box,now=i*.1))
        with self.assertRaisesRegex(RuntimeError,'停稳'):
            guard.ready(self.moving,self.box,now=1.1)
        self.assertTrue(game_ui.ScaleGuard('off').ready(self.moving,self.box))
        for profile in (None, (100,1920)):
            game_ui.active.set(profile)
            self.assertFalse(game_ui.purchase_rising(self.moving[800:1079,362:1674]))

    def test_late_confirmation_vetoes_even_an_exact_match(self):
        card = core.MatchResult(.99,95,150,0,24,24)
        raw = self.moving[800:1079,362:1674]
        with patch('shop_slots.verify', return_value=card) as verify:
            self.assertFalse(core.Engine._same_purchase(raw,raw,card,None,.85,3,False))
            verify.assert_not_called()
        with patch('game_ui.purchase_rising') as moving, patch('core.reward_pending',return_value=True):
            self.assertFalse(core.Engine._same_purchase(raw,raw,card,None,.85,3,False))
            moving.assert_not_called()

    def replay(self, sequence, *, stop_at=None):
        api = Replay()
        api.cfg.game_ui_mode = 'auto'
        api.limit = 2
        grab = api.grab
        clicked_at = []
        click = api.click
        def observe(rect):
            sample = grab(rect)
            x,y,w,h = rect
            if w not in (1920,1313):
                return sample
            index = len(api.captures)
            if index == stop_at:
                api.engine.request_stop()
            img = self.moving if index in sequence else self.stable
            return img[y:y+h,x:x+w].copy()
        def record(x,y):
            clicked_at.append(len(api.captures))
            click(x,y)
        api.grab = observe
        api.click = record
        with patch('game_ui.monotonic',api.clock):
            api.run(match=lambda *args:core.MatchResult(.99,95,150,0,24,24))
        return api,clicked_at

    def test_transition_at_startup_or_at_verification(self):
        for sequence, first_allowed in (({1},3), ({2},4)):
            api, when = self.replay(sequence)
            self.assertEqual(api.clicks,[(468,962)]*2)
            self.assertGreaterEqual(when[0], first_allowed)
            self.assertFalse(api.refresh)

    def test_stop_during_hold(self):
        api, when = self.replay({1,2}, stop_at=2)
        self.assertEqual(when,[])
        self.assertEqual(api.clicks,[])
        self.assertFalse(api.keys)


if __name__ == '__main__':
    unittest.main()
