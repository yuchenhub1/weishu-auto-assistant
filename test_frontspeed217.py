"""V2.17 备战区提速的离线等价性检查，不使用截屏或输入后端。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import front_library as lib
import reward_bench as bench


class FrontSpeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = lib.load()

    def test_all_poses_against_opencv(self):
        # 每个外观的三个姿态分别查找，核对通过和未通过比值检验的行与索引。
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        sample = self.bank.des[::20000]
        for desc, _, offsets in self.bank.views:
            for start, end in zip(offsets, offsets[1:]):
                ref = desc[start:end].astype(np.float32, copy=False)
                query = np.vstack((sample, ref[[0, -1]]))
                pairs = matcher.knnMatch(query, ref, k=2)
                expected = [(m.queryIdx, m.trainIdx) for m, n in pairs
                            if m.distance < .81 * n.distance and m.distance < 330]
                rows, cols = lib._pairs(query, lib._norm2(query), ref)
                self.assertEqual(list(zip(rows, cols)), expected)

    def test_ties_and_strict_thresholds(self):
        query = np.zeros((1, 128), np.float32)
        for first, second, accepted in ((0, 0, False), (81, 100, False), (80, 100, True),
                                        (330, 450, False), (329, 450, True)):
            # 用整数分量构造恰好在边界的距离。
            ref = np.zeros((2, 128), np.float32)
            if second == 450:
                ref[1, :4] = 225
                ref[0, :4] = 165 if first == 330 else (188, 188, 188, 47)
            else:
                ref[:, 0] = first, second
            rows, _ = lib._pairs(query, lib._norm2(query), ref)
            self.assertEqual(bool(len(rows)), accepted)

    def test_gameplay_nearest(self):
        ref = self.bank.gameplay.des
        query = np.vstack((self.bank.des[::1100], ref[::50]))
        pairs = cv2.BFMatcher(cv2.NORM_L2).match(query, ref)
        d = lib._distances(query, lib._norm2(query), ref, lib._norm2(ref))
        np.testing.assert_array_equal(d.argmin(axis=1), [p.trainIdx for p in pairs])
        np.testing.assert_array_equal(np.sqrt(d.min(axis=1)), [p.distance for p in pairs])

    def test_identical_pixels_never_reuse_a_match(self):
        rng = np.random.default_rng(181)
        tile = rng.integers(0, 256, (180, 121), np.uint8)
        a, b = lib.Match('甲', 1, 18, 0.), lib.Match('乙', 2, 19, 0.)
        lib._tile_features.cache_clear()
        with patch.object(lib, 'features', wraps=lib.features) as sift, \
                patch.object(self.bank.gameplay, 'identify', side_effect=[a, b, b]) as check:
            self.assertEqual(self.bank.match(tile), a)
            self.assertEqual(self.bank.match(tile.copy()), b)
            self.assertEqual(sift.call_count, 1)
            tile[0, 0] ^= 1
            self.assertEqual(self.bank.match(tile), b)
            self.assertEqual(sift.call_count, 2)
            self.assertEqual(check.call_count, 3)
            self.bank.match(tile, debug=True)
            self.assertEqual(sift.call_count, 3)
            self.assertEqual(check.call_count, 3)

    def test_cached_recall_still_verifies_every_pose(self):
        tile = np.random.default_rng(613).integers(0, 256, (180, 121), np.uint8)
        self.bank._neighbors.cache_clear()
        with patch.object(lib, '_pairs', wraps=lib._pairs) as check:
            result = self.bank.match(tile)
            count = check.call_count
            self.assertGreater(count, 0)
            self.assertEqual(self.bank.match(tile.copy()), result)
            self.assertEqual(check.call_count, count * 2)
            self.assertEqual(self.bank._neighbors.cache_info().hits, 1)

    def test_bench_occupancy_uses_original_cutoffs(self):
        rng = np.random.default_rng(57)
        row = rng.integers(0, 256, (bench.HEIGHT, bench.WIDTH, 3), np.uint8)
        row[:, :430] = 94
        row[:, 430:670] = 93
        snap = bench.inspect(row)
        for i, x in enumerate(bench.BADGES):
            x -= bench.LEFT
            badge = snap.gray[14:44, x-14:x+14]
            body = snap.gray[58:159, x+11:x+66]
            dark = np.mean(badge < 94)
            low, high = np.percentile(badge, (10, 93))
            texture = np.mean(cv2.absdiff(body[:, 1:], body[:, :-1]) > 18)
            self.assertEqual(i in snap.textured, texture > .046)
            self.assertEqual(i in snap.empty, dark < .28 and texture < .046)
            self.assertEqual(i in snap.occupied, dark > .49 and high-low > 48 and texture > .055)
            self.assertEqual(i in snap.weak_badges, dark > .34 and high-low > 36)


if __name__ == '__main__':
    unittest.main()
