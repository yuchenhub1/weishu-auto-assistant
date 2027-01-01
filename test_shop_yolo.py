"""python -m unittest test_shop_yolo
python test_shop_yolo.py shops.npy   # evaluate the isolated last 125 seconds
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import shop_yolo


def holdout_labels_by_state():
    # Manual annotations at t = 145,147,...,269 s on the original 60 fps recording.
    # A partially visible, moving shop row is not a valid purchase opportunity.
    moving = {310, 382, 410, 438, 450, 486}
    hidden = {430, 434, 518, 526}
    visible = {k: "011111" for k in range(290, 540, 4) if k not in moving | hidden}
    visible.update({
        402: "010111",
        422: "000111", 426: "011101", 442: "011101",
        514: "000111", 522: "011011", 530: "011011",
        534: "011011", 538: "011011",
    })
    return {"visible": visible, "hidden": dict.fromkeys(hidden, "000000"),
            "moving": dict.fromkeys(moving, "000000")}


def evaluate(path):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    for state, labels in holdout_labels_by_state().items():
        truths, predictions = [], []
        for i in sorted(labels):
            scores = np.array(shop_yolo.detect(frames[i]))
            truth = np.array(list(labels[i])) == "1"
            pred = scores >= shop_yolo.THRESHOLD
            if np.any(pred != truth):
                print("mismatch", i, labels[i], scores.round(3))
            truths.append(truth)
            predictions.append(pred)
        y, p = np.asarray(truths), np.asarray(predictions)
        tp = (y & p).sum()
        fp = (~y & p).sum()
        fn = (y & ~p).sum()
        tn = (~y & ~p).sum()
        print(state, "tp/fp/fn/tn", tp, fp, fn, tn,
              "rows", (y == p).all(axis=1).sum(), "/", len(y),
              "precision", round(tp / (tp + fp), 4) if tp + fp else "-",
              "recall", round(tp / (tp + fn), 4) if tp + fn else "-")


class ShopYoloTests(unittest.TestCase):
    def test_no_input(self):
        for bad in (None, [], np.zeros((120, 600)), np.zeros((0, 0, 3), np.uint8)):
            self.assertEqual(shop_yolo.detect(bad), [0.] * 6)

    def test_model_blank(self):
        for level in (0, 128, 255):
            img = np.full((279, 1313, 3), level, np.uint8)
            self.assertLess(max(shop_yolo.detect(img)), shop_yolo.THRESHOLD)

    def test_slot_and_geometry(self):
        grid = np.zeros((5, 5, 24), np.float32)
        grid[0] = -20
        grid[0, 1, 2] = 10
        grid[0, 1, 22] = 8
        grid[0, 4, 14] = 12  # below portrait area
        boxes = shop_yolo._decode(grid, 384, 80)
        self.assertEqual([b[0] >= .5 for b in boxes], [True] + [False] * 4 + [True])
        self.assertEqual(boxes[0][1:], (23, 6, 57, 42))

    def test_independent_test_seconds(self):
        groups = holdout_labels_by_state()
        ids = [i for g in groups.values() for i in g]
        self.assertEqual(sorted(ids), list(range(290, 540, 4)))


if __name__ == "__main__":
    if len(sys.argv) == 2 and Path(sys.argv[1]).suffix == ".npy":
        evaluate(sys.argv[1])
    else:
        unittest.main()
