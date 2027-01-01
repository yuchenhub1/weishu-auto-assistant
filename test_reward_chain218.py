"""Exercise the real reward stack and sale controls on a simulated ten-slot board."""
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import core
import fund_cycle
import prts_catalog
import reward_flow as flow
import run_session
from test_cycle_model218 import Table
from test_flow import snapshot
import test_protected_trades218 as trades


def chain(protected, *, enabled=True, added=4, destination=3, name=3,
          intercept=None, purchase=False):
    """Two pairs promote in succession, then one additional reward arrives."""
    start = {0: 1, 1: 1, 2: 2, 3: 2, 6: 6, 7: 7, 8: 8}
    t = Table(initial=True, protected=protected, old=start, sell_rewards=enabled)
    rows = [{1: 1, 2: 2, 3: 2, 6: 6, 7: 7, 8: 8, 9: 9},
            {1: 1, destination: 2, 6: 6, 7: 7, 8: 8, 9: 9}]
    assert destination != 1 and added not in rows[-1]
    rows.append({**rows[-1], added: name})
    if purchase:
        # Start on a full ten-slot board. The two original purchases have
        # already been counted when their third copy opens the reward screen.
        t.c.mode = fund_cycle.ECON
        t.buy(0, 4)
        t.buy(0, 5)
        t.prepare(0)
        del t.b.held[4]
        for row in rows:
            row[5] = 0
    options = [t.reward.copy() for _ in rows]
    for image, intensity in zip(options, (0, 150, 10)):
        image[95:] = intensity
    click, grab = t.b.click, t.b.grab

    def choose(x, y):
        if t.reward_clicks >= 6:
            return click(x, y)
        t.reward_clicks += 1
        if t.reward_clicks % 2 == 0:
            t.b.held = rows[t.reward_clicks // 2 - 1].copy()

    def screen(box):
        if t.reward_clicks < 6 and box == t.region:
            return options[t.reward_clicks // 2]
        return grab(box)

    t.b.click, t.b.grab = choose, screen
    if purchase:
        t.s.buy(0, t.layout, t.region)
        assert t.s.pending == 0
    if intercept:
        intercept(t)
    with patch('sale_identity.inspect', side_effect=t.name):
        assert t.e._handle_reward_screen(t.cfg, options[0], t.region, [])
    return t


class NestedRewards(unittest.TestCase):
    def test_original_purchase_remains_independent_of_protected_child(self):
        for protect_elite in (False, True):
            with self.subTest(protect_elite=protect_elite):
                t = chain([3, 6] if protect_elite else [3], added=2, purchase=True)
                self.assertEqual(t.s.promotion, (0, 5))
                self.assertEqual(t.b.clicks, [1])
                t.sell(0, 5)
                self.assertEqual(t.b.clicks, [1] if protect_elite else [1, 5])
                self.assertEqual(t.s.stats['购买'], 3)
                self.assertEqual(t.s.stats['合成'], 3)
                self.assertEqual(t.s.stats['奖励出售'], 1)
                self.assertEqual(5 in t.b.held, protect_elite)
                remaining = t.b.held.copy()
                t.step(91)
                self.assertEqual(t.b.held, remaining)
                self.assertEqual(t.c.mode, fund_cycle.STACK)

    def test_nested_protection_never_stops_an_unrelated_authorized_sale(self):
        for protect_a, protect_b, protect_new, enabled in product((False, True), repeat=4):
            mask = [protect_a, protect_b, protect_new]
            fixed = [i+1 for i, protect in zip((0, 2, 4), mask) if protect]
            with self.subTest(protected=fixed, enabled=enabled):
                t = chain(fixed, enabled=enabled)
                self.assertEqual(t.reward_clicks, 6)
                expected = [i for i, guard in zip((4, 3, 1), reversed(mask))
                            if enabled and not guard]
                self.assertEqual(t.b.clicks, expected)
                self.assertEqual(len(t.b.keys), len(expected))
                self.assertEqual(t.b.held.keys(), {1, 3, 4, 6, 7, 8, 9} - set(expected))
                self.assertEqual(t.s.slots, {i: str(j) for i, j in t.b.held.items()})
                self.assertEqual(t.s.stats['奖励出售'], len(expected))
                self.assertEqual(t.s.stats['奖励'], 3)
                self.assertEqual(t.s.stats['合成'], 2)
                self.assertEqual(t.s.elites, {1, 3} - set(expected))
                self.assertIsNone(t.e._episode)

    def test_retained_promoted_reward_may_reuse_a_vacated_slot(self):
        t = chain([3], destination=0, added=2, name=1)
        self.assertEqual(t.b.clicks, [1])
        self.assertEqual(t.b.held, {0: 2, 2: 1, 6: 6, 7: 7, 8: 8, 9: 9})
        self.assertEqual(t.s.elites, {0})
        self.assertIn(0, t.s.protected)
        self.assertIn(2, t.s.protected)

    def test_changed_identity_during_unwind_cancels_parent(self):
        for changed in (1, 3, 4, 8):
            seen = []

            def intercept(t):
                seen.append(t)
                def read(*_):
                    row = snapshot(t.b.held)
                    if t.reward_clicks == 6:
                        intercept.count += 1
                        if intercept.count > 4:
                            row.hits[changed] = replace(row.hits[changed], id=42)
                    return row
                intercept.count = 0
                t.e._recognize_bench = read

            with self.subTest(changed=changed):
                with self.assertRaises(core.RewardSaleInterrupted):
                    chain([5], intercept=intercept)
                self.assertFalse(seen[0].b.keys or seen[0].b.clicks)
                self.assertGreater(intercept.count, 4)

    def test_unwind_requires_independent_complete_identity(self):
        current = snapshot({1: 1, 3: 2})
        settled = snapshot({1: 1, 3: 2, 4: 3})
        check = settled
        def verify():
            return flow.recheck_retained(current, settled, check, 1)
        self.assertEqual(verify(), 'conflict')
        check = snapshot({1: 1, 3: 2, 4: 3})
        self.assertEqual(verify(), 'ok')
        check.reused = frozenset({3})
        self.assertEqual(verify(), 'conflict')
        check.reused = frozenset()
        check.hits[1] = replace(check.hits[1], votes=8)
        self.assertEqual(verify(), 'retry')
        check.hits[1] = replace(check.hits[1], label='另一位', votes=12)
        self.assertEqual(verify(), 'conflict')
        check = snapshot({1: 1, 3: 2})
        self.assertEqual(verify(), 'conflict')


class Identity(unittest.TestCase):
    def test_same_name_third_skin_cannot_authorize_an_apparent_promotion(self):
        entries = prts_catalog.entries()
        ids = [i for i, entry in enumerate(entries) if entry['name'] == '诗怀雅']
        self.assertGreaterEqual(len(ids), 2)
        def row(cards):
            snap = snapshot(cards)
            for i, j in cards.items():
                model = entries[j]
                label = model['name'] + ' · ' + model['skin']
                snap.hits[i] = replace(snap.hits[i], label=label)
            return snap
        for main, other in ((ids[0], ids[-1]), (ids[-1], ids[0])):
            with self.subTest(model=main):
                before = row({3:main, 4:main, 7:other})
                after = row({3:main, 7:other})
                self.assertIsNone(flow.promoted(before, after))
                self.assertEqual(flow.promoted(row({3:main, 4:main}), row({3:main})),
                                 (3, frozenset({3, 4})))

    def test_explicit_initial_permission_cannot_bypass_pair_checks(self):
        for slots in ({0: 1, 1: 1, 4: 1}, {0: 1, 1: 1}):
            with self.subTest(slots=slots):
                t = Table(initial=True, old=slots)
                t.step(50)
                if len(slots) == 2:
                    row = snapshot(t.b.held)
                    row.hits[1] = replace(row.hits[1], id=32, label='1 · 另一外观')
                    t.s = t.e.session = run_session.Session(
                        t.e, t.cfg, range(3), range(3), ['0','1','2'], {})
                    t.s.record_initial(row)
                    self.assertEqual(t.s.ordinary, {0, 1})
                with self.assertRaisesRegex(RuntimeError, '同名'):
                    t.prepare(1)
                self.assertFalse(t.b.keys or t.b.clicks)

    def test_zoomed_global_match_never_drags_unlocked_duplicate_or_unknown(self):
        for other in ('1', '未知'):
            with self.subTest(other=other):
                case = trades.Sales()
                case.prepare(8, [], other=9)
                # Initial cards may be protected by provenance alone.
                case.s.ordinary.discard(9)
                case.s.slots[9] = other
                case.cfg.sell_key = 'Z'
                self.assertTrue(case.sell(coins=True, drag=True))
                self.assertFalse(case.b.drags)
                self.assertEqual(case.b.keys, [ord('Z')])
                self.assertEqual(case.b.clicks, [8])
                self.assertIn(9, case.b.held)
                self.assertNotIn(8, case.b.held)
