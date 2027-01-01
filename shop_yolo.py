"""Single-class YOLO inference for the six-slot RGB shop (not operator identity)."""
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "assets" / "shop_yolo.onnx"
THRESHOLD = .50
_LOCK = Lock()


@lru_cache(maxsize=1)
def _model():
    # np.fromfile handles non-ASCII installation paths on Windows.
    return cv2.dnn.readNetFromONNX(np.fromfile(str(MODEL), dtype=np.uint8))


def _decode(grid, width, height):
    """Keep one portrait per slot. Boxes are (score, left, top, right, bottom)."""
    output = [(0., 0, 0, 0, 0)] * 6
    if grid.shape != (5, 5, 24) or not np.isfinite(grid).all():
        return output
    score, dx, dy = 1 / (1 + np.exp(-grid[:3].clip(-30, 30)))
    for i, j in zip(*np.where(score > .001)):
        slot = int(j // 4)
        conf = float(score[i, j])
        if conf <= output[slot][0]:
            continue
        x, y = 16 * (j + float(dx[i, j])), 16 * (i + float(dy[i, j]))
        if abs(x - (64 * slot + 43)) > 17 or abs(y - 26) > 14:
            continue
        w, h = np.exp(grid[3:, i, j].clip(-.3, .3)) * [34, 36]
        output[slot] = (conf,
                        max(0, round((x - w / 2) * width / 384)),
                        max(0, round((y - h / 2) * height / 80)),
                        min(width, round((x + w / 2) * width / 384)),
                        min(height, round((y + h / 2) * height / 80)))
    return output


def boxes(shop_rgb):
    """Return six (confidence, x1, y1, x2, y2) tuples in shop-crop pixels."""
    rgb = np.asarray(shop_rgb)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or rgb.shape[0] < 24 or rgb.shape[1] < 96):
        return [(0., 0, 0, 0, 0)] * 6
    row = cv2.resize(rgb, (384, 80), interpolation=cv2.INTER_AREA)
    with _LOCK:
        net = _model()
        net.setInput(cv2.dnn.blobFromImage(row, 1 / 255., swapRB=False))
        grid = net.forward()[0].copy()
    return _decode(grid, rgb.shape[1], rgb.shape[0])


def detect(shop_rgb):
    """Six confidence scores from left to right, one per slot. Input RGB uint8."""
    return [box[0] for box in boxes(shop_rgb)]
