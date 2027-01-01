"""备战区增量识别与独立复核。所有画面来自本地图库或生成的测试格位。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import front_library as lib
import prts_catalog
import reward_bench as bench
import reward_flow as flow
from test_reward import scene


class IncrementalBench(unittest.TestCase):
    def setUp(self):
        self.library = Mock()
        self.hit = lib.Match('测试', 3, 16, .3)
        self.library.match.return_value = self.hit

    def scan(self, slots, prior=None):
        return bench.inspect(scene(slots)).recognize(self.library, prior)

    def test_track_only_old_slots_and_force_complete_recheck(self):
        before = self.scan([2, 5])
        self.library.match.reset_mock()
        delta = self.scan([2, 5, 8], before)
        self.assertEqual(self.library.match.call_count, 1)
        self.assertEqual(delta.reused, {2, 5})
        self.assertEqual(flow.candidate(before, delta), (8, False))
        stale = self.scan([2, 5, 8], before)
        self.assertEqual(flow.recheck(before, delta, stale, (8, False), require_name=True),
                         'conflict')
        self.library.match.reset_mock()
        fresh = self.scan([2, 5, 8])
        self.assertEqual(self.library.match.call_count, 3)
        self.assertFalse(fresh.reused)
        self.assertEqual(flow.recheck(before, delta, fresh, (8, False), require_name=True),
                         'ok')

    def test_collapsed_pair_needs_current_identity_even_at_same_position(self):
        before = self.scan([1, 4])
        self.library.match.reset_mock()
        self.library.match.return_value = lib.Match('换人', 7, 20, .1)
        changed = self.scan([4], before)
        self.library.match.assert_called_once()
        self.assertFalse(changed.reused)
        self.assertIsNone(flow.candidate(before, changed))
        self.library.match.return_value = self.hit
        promoted = self.scan([4], before)
        self.assertEqual(flow.candidate(before, promoted), (4, True))
        promoted.reused = frozenset({4})
        self.assertIsNone(flow.candidate(before, promoted))

    def test_interrupted_scan_and_rerun_drop_old_evidence(self):
        before = self.scan([1])
        current = self.scan([1, 3], before)
        partial = bench.inspect(scene([1, 3]))
        partial.recognize(self.library, stopped=Mock(side_effect=[False, True]))
        self.assertTrue(partial.incomplete)
        self.assertEqual(flow.recheck(before, current, partial, (3, False), require_name=True),
                         'conflict')
        missing_badge = scene([1, 3])
        missing_badge[:50] = scene([1])[:50]
        snap = bench.inspect(missing_badge).recognize(self.library)
        self.assertIn(3, snap.occupied)
        self.library.match.return_value = None
        snap.recognize(self.library)
        self.assertFalse(snap.hits)
        self.assertNotIn(3, snap.occupied)


class FeatureReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = lib.load()

    def test_cached_distances_never_skip_new_coordinates(self):
        game = self.bank.gameplay
        group = np.flatnonzero(game.ids == game.ids[0])[:100]
        xy, desc = game.xy[group], game.des[group]
        game._nearest.cache_clear()
        with patch.object(lib, '_distances', wraps=lib._distances) as distance:
            self.assertIsNotNone(game.identify(xy, desc))
            self.assertIsNone(game.identify(xy + 80, desc.copy()))
            self.assertEqual(distance.call_count, 1)
            different = desc.copy()
            different[0, 0] += 1
            game.identify(xy, different)
            self.assertEqual(distance.call_count, 2)

    def sprite(self, name, dy=0):
        index = self.bank.labels.index(name + ' · 默认')
        rgba = np.asarray(prts_catalog.preview(index))
        alpha = rgba[:, :, 3:] / 255
        image = (rgba[:, :, :3] * alpha + 185 * (1 - alpha)).astype(np.uint8)
        tile = np.full((180, 121, 3), 185, np.uint8)
        tile[dy:dy+175] = cv2.resize(image, (194, 175), interpolation=cv2.INTER_AREA)[:, 37:158]
        tile[14:44, 8:36] = 30
        tile[18:40, 17:22] = 225
        return tile

    def row(self, items, prior=None):
        row = np.full((bench.HEIGHT, bench.WIDTH, 3), 185, np.uint8)
        for i, tile in items.items():
            x = bench.DEFAULT_BOXES[i][0] - bench.LEFT
            part = row[:, x:x+121]
            part[:] = tile[:, :part.shape[1]]
        return bench.inspect(row).recognize(self.bank, prior)

    def test_ten_positions_with_same_and_different_merge_locations(self):
        # 不预填姓名。用打包的本体图模拟同名双格、上下位移、晋升和奖励新增。
        original = self.sprite('雪猎')
        moved = self.sprite('雪猎', 4)
        reward = self.sprite('史尔特尔')
        for target in range(10):
            for start in (target, (target + 1) % 10):
                with self.subTest(target=target, start=start):
                    other, gift = (target + 2) % 10, (target + 3) % 10
                    before = self.row({start: original, other: moved})
                    merged = self.row({target: moved}, before)
                    self.assertEqual(flow.candidate(before, merged), (target, True))
                    items = {target: moved, gift: reward}
                    after = self.row(items, merged)
                    change = flow.candidate(merged, after)
                    self.assertEqual(change, (gift, False))
                    self.assertEqual(after.hits[gift].label, '史尔特尔 · 默认')
                    self.assertEqual(flow.recheck(merged, after, self.row(items), change,
                                                  require_name=True), 'ok')


if __name__ == '__main__':
    unittest.main()
