"""python -m unittest test_coin_vision 或 python test_coin_vision.py --video "原始录像.mp4" """
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

import coin_vision
import core


def builtins():
    return core.load_templates(sorted((Path(__file__).parent / "assets/coin_templates").glob("*.png")))


class CoinVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = builtins()

    def setUp(self):
        self.strip = np.full((127, 586, 3), (181, 143, 97), np.uint8)
        for x in (56, 173, 290, 408, 525):
            self.strip[38:94, x-28:x+28] = self.templates[-1].rgb
            self.strip[38:94, x-28:x-10] = 0  # 徽章
            self.strip[74:94, x-28:x+28] = 0  # 头发

    def test_occluded_all_five_scales(self):
        for scale in (.5, 2/3, 1, 4/3, 2):
            frame = cv2.resize(self.strip, None, fx=scale, fy=scale)
            hits = coin_vision.locate(frame, self.templates, .7)
            self.assertEqual(len(hits), 5)
            self.assertEqual(hits, sorted(hits, key=lambda p: -p[2]))
            for (x, y, score), cx in zip(sorted(hits), (56, 173, 290, 408, 525)):
                self.assertAlmostEqual(x / scale, cx+4, delta=2)
                self.assertAlmostEqual(y / scale, 60, delta=2)
                self.assertGreaterEqual(score, .7)

    def test_no_blind_drag(self):
        self.strip[:, :465] = (250, 200, 100)
        self.strip[54:67, 520:537] = (12, 28, 35)
        self.assertEqual(coin_vision.locate(self.strip, self.templates), [])
        self.assertEqual(coin_vision.locate(self.strip, []), [])
        self.assertEqual(coin_vision.locate(None, self.templates), [])

    def test_color_and_threshold(self):
        self.assertEqual(coin_vision.locate(self.strip, self.templates, .99), [])
        neutral = cv2.cvtColor(cv2.cvtColor(self.strip, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        self.assertEqual(coin_vision.locate(neutral, self.templates), [])

    def test_only_rim_visible(self):
        # 模拟等级牌占左侧、升阶条和干员遮到顶部以下仅剩 18 像素。
        self.strip[:] = (220, 200, 147)
        self.strip[38:56, 28:84] = self.templates[-1].rgb[:18]
        self.strip[56:94, 28:84] = (14, 11, 20)
        self.strip[50:94, 28:41] = (30, 43, 44)
        hits = coin_vision.locate(self.strip, self.templates)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0][0], 55, delta=1)
        self.assertAlmostEqual(hits[0][1], 52, delta=1)
        # 只有上方闪光，没有币沿时应拒绝。
        self.strip[46:56, 28:84] = (220, 200, 147)
        self.assertEqual(coin_vision.locate(self.strip, self.templates), [])

    def test_custom_duplicate(self):
        t = core.TemplateImage(path="custom.png", rgb=self.templates[-1].rgb.copy())
        self.strip[:] = 0
        self.strip[38:94, 28:84] = t.rgb
        self.assertEqual(len(coin_vision.locate(self.strip, [t, t])), 1)


# 用户 2026-12-29 22-11-14.mp4，人眼按从左到右 1–5 标注。
# 每 150 帧取一次，每行约 30 秒。斜线后为受徽章或干员遮挡的子集。
LABELS = """
45 45 45 45 45 45 45 45 45 45 45 45
45 2345/5 - - - - - - - - - -
45/45 45/45 45/45 45/45 45/45 12345/5 12345/5 12345/45 12345/5 123 - -
- - - - - - - - - 45/5 345/45 345/45
345/45 345/45 345/45 12345/5 - 12345/5 12345/5 - 1 - - -
- - - - - - - - 45/5 45/5 45/5 45/5
45/5 45/5 45/5 45/5 45/5 45/5 45/5 45/5 45/5 345/45 345/45 345/45
345/45 12345/45 - 1245/5 12 - - - - - - -
- 45/5 45/5 45/5 345/45 345/45 345/45 - 12345/5 1234 1 -
""".split()


def compare(video):
    templates = builtins()
    cap = cv2.VideoCapture(str(video))
    totals = np.zeros((2, 5), dtype=int)
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 16195:
            raise ValueError("请指定匹配原标注的 16195 帧录像")
        for i, annotation in enumerate(LABELS):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * 150)
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise ValueError(f"读取第 {i*150} 帧失败或分辨率不符")
            roi = cv2.cvtColor(frame[542:669, 786:1372], cv2.COLOR_BGR2RGB)
            slots, _, blocked = annotation.partition("/")
            target = set(slots) - {"-"}
            old = core.find_template_matches(roi, templates, .70)
            new = coin_vision.locate(roi, templates, .70)
            for k, xs in enumerate(([m.center[0] for m in old], [p[0] for p in new])):
                found = {str(x * 5 // 586 + 1) for x in xs}
                tp = len(found & target)
                totals[k] += (tp, len(xs)-tp, len(target)-tp, len(found & set(blocked)), len(blocked))
    finally:
        cap.release()
    print("命中、误报(含重复)、漏检、遮挡命中、遮挡总数")
    print("旧版", *totals[0])
    print("新版", *totals[1])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--video":
        compare(sys.argv[2])
    else:
        unittest.main()
