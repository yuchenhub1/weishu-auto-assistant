"""Local shop evidence only. No window, mouse, or keyboard is needed."""
import base64
from datetime import datetime
from pathlib import Path
import re
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import miss_tracker as mt
import shop_names


def shop(cards, *, price=3, changed=False):
    rgb = np.zeros((279, 1313, 3), np.uint8)
    with np.load(Path(__file__).parent / 'assets' / 'shop_prices.npz') as prices:
        badge = prices['rgb'][price]
    for j in range(6):
        x = 219 * j
        rgb[50:140, x+8:x+192] = (215 if changed else 36) + j
        rgb[7:47, x+81:x+131] = badge
    for j, key in cards.items():
        strip = shop_names.load()['录像_' + key]
        h, w = strip.shape[:2]
        x = j*219 + 6
        rgb[252-h:252, x:x+w] = strip
    return rgb


class MissTracker(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.templates = [SimpleNamespace(shop_text='叠层_忍冬'),
                          SimpleNamespace(shop_text='叠层_摆渡人')]
        self.before = shop({1: '忍冬', 3: '摆渡人'})
        self.after = shop({1: '雪猎', 3: '诗怀雅'}, changed=True)
        self.logs = []
        self.tracker = mt.Tracker(self.root, self.templates, log=self.logs.append)
        self.addCleanup(self.tracker.close, 3)

    def refresh(self, **overrides):
        options = dict(shot=self.before, eligible=[0, 1], bought_slots=set(),
                       funds=15, reserve=10, counts={}, full=False,
                       previous=self.before.copy(), number=41)
        options.update(overrides)
        self.tracker.refreshed(**options)

    def reports(self):
        self.tracker.close(5)
        self.assertEqual(self.tracker.errors, 0, self.logs)
        return list(self.root.rglob('*.html'))

    def test_evidence_survives_frame_reuse_without_live_search(self):
        originals = (self.before.copy(), self.after.copy())
        with patch.object(shop_names, 'search', side_effect=AssertionError('live search')):
            self.refresh()
            self.before.fill(0)
            self.tracker.observe(self.after)
            self.after.fill(0)
            path, = self.reports()
        self.assertEqual(path.parent, self.root/'困难样本'/'漏买复查')
        page = path.read_text('utf-8')
        for value in ['疑似漏买', '刷新序号 41', '第 2 格　忍冬', '第 4 格　摆渡人',
                      '置信度 高', '价格 3', '姓名', '盟约', '刷新前', '刷新后']:
            self.assertIn(value, page)
        self.assertNotIn(str(self.root), page)
        images = re.findall('base64,([^"]+)', page)
        self.assertEqual(len(images), 2)
        for raw, expected in zip(images, originals):
            img = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), 1)
            np.testing.assert_array_equal(img[:, :, ::-1], expected)

    def test_exclude_bought_inactive_and_unaffordable(self):
        for options in [dict(bought_slots={1, 3}), dict(eligible=[]), dict(full=True),
                        dict(funds=12), dict(funds=None), dict(shot=np.zeros((2, 2))),
                        dict(shot=shop({1: '摆渡人'}), eligible=[0])]:
            self.refresh(**options)
            self.tracker.observe(self.after)
        self.assertEqual(self.reports(), [])

    def test_full_pair_duplicates_and_reserve_boundary(self):
        twin = shop({1: '忍冬', 3: '忍冬', 4: '摆渡人'})
        self.refresh(shot=twin, previous=twin.copy(), bought_slots={1}, full=True,
                     counts={0: 2, 1: 1}, funds=13)
        self.tracker.observe(self.after)
        path, = self.reports()
        page = path.read_text('utf-8')
        self.assertIn('第 4 格　忍冬', page)
        self.assertNotIn('第 2 格　忍冬', page)
        self.assertNotIn('摆渡人', page)

    def test_unknown_amount_is_never_marked_affordable(self):
        self.refresh(funds=None, reserve=0)
        self.tracker.observe(self.after)
        path, = self.reports()
        page = path.read_text('utf-8')
        self.assertIn('资金 未知', page)
        self.assertIn('预算未知', page)
        self.assertNotIn('置信度 高', page)
        self.assertTrue(any('刷新 #41' in line and '预算未知' in line for line in self.logs))

    def test_cursor_obscures_same_card_while_neighbour_changes(self):
        # Another cell changed enough to invalidate the whole-row signature.
        # The purchase evidence must still be local to the candidate cell.
        covered = self.after.copy()
        covered[:, 219:438] = self.before[:, 219:438]
        covered[210:253, 260:298] = 255
        self.assertIsNone(mt._match(mt._plane(covered), '叠层_忍冬', 1))
        self.refresh()
        self.tracker.observe(covered)
        self.tracker.observe(covered)
        path, = self.reports()
        page = path.read_text('utf-8')
        self.assertIn('第 4 格　摆渡人', page)
        self.assertNotIn('第 2 格　忍冬', page)

    def test_rising_row_never_becomes_after_evidence(self):
        from test_rising_cards import incoming
        moving = incoming()[800:1079, 361:1674].copy()
        self.assertTrue(mt.game_ui.cards_rising(moving, 90))
        self.refresh()
        self.tracker.observe(moving)
        self.tracker.observe(moving.copy())
        self.assertIsNone(self.tracker._thread)
        self.tracker.observe(self.after)
        path, = self.reports()
        encoded = re.findall('base64,([^"]+)', path.read_text('utf-8'))[-1]
        actual = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), 1)
        np.testing.assert_array_equal(actual[:, :, ::-1], self.after)

    def test_engine_purchase_after_failed_refresh_is_not_a_miss(self):
        import core
        import stack_cards
        from test_refresh217 import Replay

        api = Replay()
        api.limit = 4
        cfg = api.cfg
        cfg.templates = [str(stack_cards.ROOT/'忍冬.png')]
        cfg.template_kind = ['operator']
        cfg.template_names = ['忍冬']
        cfg.template_roles = ['stack']
        cfg.strategy = {'samples': True, 'miss_tracking': True}
        cfg.game_ui_mode = 'off'
        api.engine.diagnostic_root = self.root
        original = shop({1: '忍冬'})
        sold = original.copy()
        sold[:, 219:438] = 0
        grab = api.grab
        real_match = core.best_match

        def capture(rect):
            image = grab(rect)
            row = sold if len(api.clicks) >= 3 else original
            x, y, w, h = rect
            if x <= 361 and y <= 800 and x+w >= 1674 and y+h >= 1079:
                image[800-y:1079-y, 361-x:1674-x] = row
            return image

        def discover(*args, **kw):
            return real_match(*args, **kw) if api.refresh else core.MatchResult()

        api.grab = capture
        with (patch('time.perf_counter', api.clock),
              patch('shop_recovery.monotonic', api.clock),
              patch('core.front_library.load', return_value=None),
              patch('core.find_reward_option_centers', return_value=[]),
              patch('shop_recovery.state', return_value='normal'),
              patch('core.best_match', side_effect=discover),
              patch('run_session.Session.reconcile'),
              patch('run_session.Session.buy') as buy,
              patch.object(api.engine, '_remember_purchase')):
            api.engine.run()
        self.assertFalse(api.engine.state.last_error, api.engine.state.last_error)
        buy.assert_called_once()
        self.assertEqual(api.clicks, [(1797, 725), (682, 998), (682, 998), (1797, 725)])
        self.assertEqual(self.reports(), [])

    def test_unknown_price_with_reserve_and_unreadable_chips(self):
        self.before[:55] = 0
        self.refresh()
        self.tracker.observe(self.after)
        self.assertEqual(self.reports(), [])

    def test_no_report_if_card_is_still_visible_or_capture_is_blank(self):
        self.refresh()
        for same in (self.before, self.before.copy(), np.zeros_like(self.after),
                     shop({1: '忍冬', 3: '摆渡人'}, changed=True)):
            self.tracker.observe(same)
        self.assertEqual(self.reports(), [])

    def test_pause_retry_and_expiration(self):
        self.refresh()
        self.tracker.observe(self.before.copy())
        self.tracker.reset()
        self.tracker.observe(self.after)
        with patch.object(mt, 'monotonic', side_effect=(1., 8.)):
            self.refresh()
            self.tracker.observe(self.after)
        self.assertEqual(self.reports(), [])

    def test_retry_pairs_once_with_real_change(self):
        self.refresh()
        self.tracker.observe(self.before)
        self.tracker.observe(self.after)
        self.tracker.observe(self.after)
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(self.tracker.checked, 1)

    def test_unknown_literals_and_disabled_tracking_do_not_capture(self):
        for tracker in [mt.Tracker(None, self.templates), mt.Tracker(self.root, [object()]),
                        mt.Tracker(self.root, self.templates, enabled=False)]:
            tracker.refreshed(self.before, [0], set(), 30, 0, {}, False)
            tracker.observe(self.after)
            tracker.close()
            self.assertIsNone(tracker._thread)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_wrong_pact_and_partial_names_fail_independent_check(self):
        others = shop({1: '摆渡人'})
        for first, end in [(144, 209), (217, 252)]:
            mixed = self.before.copy()
            mixed[first:end, 219:438] = others[first:end, 219:438]
            self.assertIsNone(mt._match(mt._plane(mixed), '叠层_忍冬', 1))

    def test_stroke_recheck_and_scaled_input(self):
        for image in [cv2.GaussianBlur(self.before, (9, 9), 2.1),
                      cv2.resize(self.before, None, fx=1.2, fy=1.2)]:
            hit = mt._match(mt._plane(image), '叠层_忍冬', 1)
            self.assertIsNotNone(hit)
            self.assertGreater(hit.pact, .85)

    def test_backlog_is_bounded_and_not_synchronous(self):
        started, resume = Event(), Event()
        seen = []

        def slow_review(item, after):
            started.set()
            resume.wait(5)
            seen.append((item.number, int(item.before[0, 0, 0]), int(after[0, 0, 0])))
            return []

        with patch.object(mt, '_review', side_effect=slow_review):
            try:
                self.refresh(number=0)
                self.tracker.observe(self.after)
                self.assertTrue(started.wait(2))
                for index in range(1, mt._MAX_QUEUE + 3):
                    self.before[0, 0, 0] = index
                    self.after[0, 0, 0] = 10 * index
                    self.refresh(number=index)
                    self.tracker.observe(self.after)
                self.assertEqual(self.tracker.dropped, 2)
            finally:
                resume.set()
                self.tracker.close(5)
        self.assertEqual(self.tracker.checked, 1 + mt._MAX_QUEUE)
        self.assertEqual(seen, [(i, i, 10*i) for i in range(mt._MAX_QUEUE + 1)])

    def test_limits_leave_unrelated_files_alone(self):
        cap = 2 * len(mt._MARKER) + 10
        with patch.object(mt, '_MAX_REPORTS', 2), patch.object(mt, '_MAX_BYTES', cap):
            first = mt._save(self.root, datetime(2020, 3, 1), b'a')
            unrelated = first.with_name('miss-user.html')
            unrelated.write_bytes(b'user')
            second = mt._save(self.root, datetime(2020, 3, 2), b'b')
            third = mt._save(self.root, datetime(2020, 3, 3), b'c')
            self.assertFalse(first.exists())
            self.assertTrue(second.exists() and third.exists())
            last = mt._save(self.root, datetime(2020, 3, 4), b'a' * (cap-len(mt._MARKER)))
            self.assertFalse(second.exists() or third.exists())
            self.assertTrue(last.exists())
            self.assertEqual(unrelated.read_bytes(), b'user')

    def test_write_failure_keeps_previous_reports_and_removes_half_file(self):
        original = mt._save(self.root, datetime.now(), b'first')
        with (patch.object(mt, '_MAX_REPORTS', 1),
              patch.object(mt.os, 'fsync', side_effect=OSError('disk full'))):
            with self.assertRaises(OSError):
                mt._save(self.root, datetime.now(), b'second')
        self.assertEqual(list(original.parent.iterdir()), [original])
        self.assertEqual(original.read_bytes(), mt._MARKER + b'first')

    def test_exclusive_open_collision_preserves_existing_report(self):
        stamp = datetime.now()
        with patch.object(mt, 'uuid4', return_value=SimpleNamespace(hex='123456abcdef')):
            original = mt._save(self.root, stamp, b'first')
            with self.assertRaises(FileExistsError):
                mt._save(self.root, stamp, b'second')
        self.assertEqual(original.read_bytes(), mt._MARKER + b'first')

    def test_report_name_without_ownership_marker_is_not_pruned(self):
        first = mt._save(self.root, datetime.now(), b'first')
        stray = first.with_name('miss-20010101000000000000-123456abcdef.html')
        stray.write_bytes(b'private content')
        with patch.object(mt, '_MAX_REPORTS', 1):
            second = mt._save(self.root, datetime.now(), b'second')
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(stray.read_bytes(), b'private content')

    def test_refuse_linked_parent_before_writing(self):
        for part in [self.root, self.root/'困难样本', self.root/'困难样本'/'漏买复查']:
            for method in ['is_junction', 'is_symlink']:
                with patch.object(Path, method, lambda path: path == part):
                    with self.assertRaises(OSError):
                        mt._save(self.root, datetime.now(), b'unused')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_storage_failure_isolated_from_engine(self):
        with patch.object(mt, '_save', side_effect=OSError('full')):
            self.refresh()
            self.tracker.observe(self.after)
            self.tracker.close(5)
        self.assertEqual(self.tracker.errors, 1)
        self.assertTrue(self.logs)

    def test_engine_pairs_real_refreshes_and_both_switches(self):
        # Drive Engine.run with the same two immutable strips in every run.
        # Force a primary miss, but leave the independent audit fully real.
        import core
        import stack_cards
        from test_refresh217 import Replay

        schedules = []
        for samples, tracking in ((True, True), (False, True), (True, False)):
            with self.subTest(samples=samples, tracking=tracking):
                api = Replay()
                api.limit = 2
                cfg = api.cfg
                cfg.templates = [str(stack_cards.ROOT/'忍冬.png')]
                cfg.template_kind = ['operator']
                cfg.template_names = ['忍冬']
                cfg.template_roles = ['stack']
                cfg.strategy = {'samples': samples, 'miss_tracking': tracking}
                cfg.game_ui_mode = 'off'
                root = self.root / f'{samples}-{tracking}'
                api.engine.diagnostic_root = root
                grab = api.grab

                def capture(rect):
                    image = grab(rect)
                    switched = api.refresh and api.now - api.refresh[-1] >= api.lag
                    row = self.after if switched else self.before
                    if rect[2] == 1920:
                        image[800:1079, 361:1674] = row
                    elif rect[2] == 1313:
                        image[:] = row
                    return image

                api.grab = capture
                with (patch('time.perf_counter', api.clock),
                      patch('shop_recovery.monotonic', api.clock),
                      patch('core.front_library.load', return_value=None),
                      patch('core.find_reward_option_centers', return_value=[]),
                      patch('shop_recovery.state', return_value='normal'),
                      patch('core.best_match', return_value=core.MatchResult()),
                      patch('run_session.Session.reconcile')):
                    api.engine.run()
                self.assertFalse(api.engine.state.last_error, api.engine.state.last_error)
                self.assertEqual(api.clicks, [(1797, 725)] * 2)
                self.assertFalse(api.keys)
                schedules.append(api.captures)
                files = list(root.rglob('miss-*.html'))
                self.assertEqual(len(files), int(samples and tracking))
                if files:
                    page = files[0].read_text('utf-8')
                    self.assertIn('第 2 格　忍冬', page)
                    self.assertNotIn('摆渡人', page)
                    self.assertIn('刷新序号 1', page)
        self.assertEqual(schedules[0], schedules[1])
        self.assertEqual(schedules[0], schedules[2])
