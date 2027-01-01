"""Offline checks for unique promotions and independent reward verification."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

from front_library import Match
import reward_bench as bench
import reward_flow as flow
import test_reward
from test_flow import snapshot


class PromotionEvidence(unittest.TestCase):
    def test_all_ten_targets_from_old_or_new_positions(self):
        for target in range(10):
            for start in (target, (target + 1) % 10):
                other = (target + 2) % 10
                guard = (target + 3) % 10
                before = snapshot({guard: 3, start: 1, other: 1})
                after = snapshot({guard: 3, target: 1})
                with self.subTest(target=target, start=start):
                    self.assertEqual(flow.promoted(before, after),
                                     (target, frozenset({start, other})))

    def test_obscured_prior_cannot_authorize_a_merge(self):
        before = snapshot({1: 3, 5: 1, 7: 1})
        before.occupied -= {1}
        before.hits.pop(1)
        history = flow.Purchase(bench.Layout((0, 0), (1920, 1080)), before)
        episode = flow.Episode(())
        first, second = (snapshot({1: 3, 7: 1}) for _ in range(2))
        self.assertIs(flow.baseline(episode, first, second, history, None,
                                    lambda: False), second)
        self.assertFalse(episode.elites)
        self.assertIsNone(flow.promoted(before, second))

    def test_equipment_alone_is_never_a_promotion(self):
        before = snapshot({1: 3, 2: 3})
        after = snapshot({1: 3, 2: 3})
        for i in after.occupied:
            x = bench.BADGES[i] - bench.LEFT + 24
            after.rgb[18:30, x:x+28] = (255, 230, 10)
            after.rgb[18:30, x+28:x+56] = (255, 255, 255)
        changed = bench.inspect(after.rgb)
        changed.hits.update(after.hits)
        self.assertIsNone(flow.candidate(before, changed))


class RewardEvidence(unittest.TestCase):
    def setUp(self):
        self.before = snapshot({3: 1})
        self.current = snapshot({3: 1, 6: 2})
        self.check = snapshot({3: 1, 6: 2})
        self.change = flow.candidate(self.before, self.current)

    def verdict(self, require_name=True):
        return flow.recheck(self.before, self.current, self.check, self.change,
                            require_name=require_name)

    def test_only_weak_or_missing_identity_can_retry(self):
        self.assertEqual(self.change, (6, False))
        self.assertEqual(self.verdict(), "ok")
        self.check.hits[6] = replace(self.check.hits[6], votes=7)
        self.assertEqual(self.verdict(), "retry")
        self.check.hits.pop(6)
        self.assertEqual(self.verdict(), "retry")
        self.assertEqual(self.verdict(False), "conflict")
        self.check.hits[6] = Match("2", 2, 8, .4)
        self.assertEqual(self.verdict(), "ok")

    def test_changed_name_slot_or_original_unit_aborts(self):
        for wrong in ({3: 1, 6: 3}, {3: 1, 7: 2}, {3: 1, 6: 2, 8: 4},
                      {3: 3, 6: 2}, {3: 1}):
            self.check = snapshot(wrong)
            self.assertEqual(self.verdict(), "conflict")
        self.check = snapshot({3: 1, 6: 2})
        self.check.hits[6] = Match("3", 3, 7, .4)
        self.assertEqual(self.verdict(), "conflict")
        self.check.hits[6] = Match("3", 2, 15, .4)
        self.assertEqual(self.verdict(), "conflict")

    def test_unconfirmed_streak_cannot_be_repaired_by_one_good_frame(self):
        self.current.hits[6] = replace(self.current.hits[6], votes=7)
        self.assertEqual(self.verdict(), "conflict")
        self.current.hits.pop(6)
        self.assertEqual(self.verdict(), "conflict")
        self.check.hits.pop(6)
        self.assertEqual(self.verdict(False), "ok")

    def test_follow_up_merge_keeps_nine_vote_minimum(self):
        self.before = snapshot({3: 1, 5: 2, 6: 2})
        self.change = flow.candidate(self.before, self.current)
        self.assertEqual(self.change, (6, True))
        self.assertEqual(self.verdict(), "ok")
        self.check.hits[6] = replace(self.check.hits[6], votes=8)
        self.assertEqual(self.verdict(), "conflict")

    def simulate(self, frames):
        # Stop at the first simulated selection. No operating system input.
        case = test_reward.Workflow()
        case.setUp()
        engine, backend = case.engine, case.b
        engine.session = Mock()
        engine._episode = flow.Episode(())
        backend.grab = Mock(return_value=backend.shop)
        backend.click = Mock(side_effect=lambda *_: engine.request_stop())
        engine._recognize_bench = Mock(side_effect=frames)
        engine._sell_reward(case.cfg, backend.layout, self.before, case.cfg.region_tuple())
        self.assertFalse(backend.keys)
        self.assertEqual(engine._recognize_bench.call_count, len(frames))
        return backend

    def test_weak_frame_resets_streak_and_recheck_is_independent(self):
        self.check.hits[6] = replace(self.check.hits[6], votes=7)
        backend = self.simulate([self.current, self.current, self.check] +
                                [self.current] * 3 + [self.check, self.current])
        backend.click.assert_called_once_with(*backend.layout.target(6))

    def test_conflict_stops_immediately_and_weak_retry_is_bounded(self):
        wrong = snapshot({3: 1, 6: 5})
        self.simulate([self.current] * 3 + [wrong]).click.assert_not_called()
        self.check.hits.pop(6)
        self.simulate([self.current] * 3 + [self.check] * 3).click.assert_not_called()
        self.simulate([self.check] * 12).click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
