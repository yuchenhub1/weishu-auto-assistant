"""覆盖默认姿态、额外姿态的独立投票，以及旧索引回退。"""
import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from front_library import Library, load, features


class PoseIndex(unittest.TestCase):
    def test_distributed_poses(self):
        lib = load()
        self.assertEqual(len(lib.views), 3)
        for i in range(len(lib)):
            signatures = set()
            for data, xy, offset in lib.views:
                lo, hi = offset[i:i+2]
                self.assertGreaterEqual(hi-lo, 6)
                self.assertTrue(np.isfinite(xy[lo:hi]).all())
                signatures.add(data[lo:hi].astype(np.uint8).tobytes())
            self.assertEqual(len(signatures), 3, lib.labels[i])

    def test_independent_phase_votes(self):
        # 同一截图重复进入多个相位时不得叠加票数，姓名和模型 ID 也不能变化。
        rng = np.random.default_rng(491)
        image = rng.integers(20, 225, (180,121), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (3,3), .6)
        xy, desc = features(image)
        xy += np.float32([48,0])
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"front_index.npz"
            def save(path, n, label):
                np.savez(path, xy=np.tile(xy,(n,1)), desc=np.tile(desc.astype(np.uint8),(n,1)),
                         offset=np.arange(n+1,dtype=np.int32)*len(desc), names=["id"], labels=[label])
            save(p,1,"样例")
            one = Library(p)
            result = one.match(image)
            self.assertIsNotNone(result)
            extra = p.with_name("front_poses.npz")
            save(extra,2,"样例")
            bank = Library(p)
            self.assertEqual(result, bank.match(image))
            self.assertEqual([result],bank.match(image,debug=True))
            save(extra,2,"顺序错误")
            with self.assertRaises(ValueError):
                Library(p)


if __name__ == "__main__":
    unittest.main()
