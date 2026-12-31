"""Verify an equipment interaction on a full 16:9 RGB game capture.

A red discard target confirms drag UI, not the item type. The left-hand
item name is independent and can appear before the red target animates in.
Templates were sampled from video frame 2040 at 1920 x 1080.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_ASSETS = Path(__file__).resolve().parent / "assets" / "coin_feedback"


@lru_cache(maxsize=2)
def _template(kind):
    buf = np.fromfile(str(_ASSETS / (kind + ".png")), dtype=np.uint8)
    tpl = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        raise ValueError("Invalid coin feedback template: " + kind)
    return cv2.GaussianBlur(tpl, (5, 5), 1.1)


def _score(rgb, kind, x, y):
    tpl = _template(kind)
    h, w = tpl.shape
    ih, iw = rgb.shape[:2]
    pad = 12
    # Map only the two small search windows, including room for UI rounding.
    crop = rgb[round((y-pad)*ih/1080):round((y+h+pad)*ih/1080),
               round((x-pad)*iw/1920):round((x+w+pad)*iw/1920)]
    crop = cv2.resize(crop, (w+2*pad, h+2*pad),
                      interpolation=cv2.INTER_AREA if iw > 1920 else cv2.INTER_LINEAR)
    if kind == "trash":
        r, g, b = cv2.split(crop)
        plane = cv2.subtract(r, cv2.max(g, b))
    else:
        plane = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    plane = cv2.GaussianBlur(plane, (5, 5), 1.1)
    if int(plane.max()) < (60 if kind == "trash" else 135):
        return 0.
    return float(cv2.minMaxLoc(cv2.matchTemplate(plane, tpl, cv2.TM_CCOEFF_NORMED))[1])


def check(rgb) -> tuple[bool, bool]:
    """Return (red drag-to-discard icon visible, left name reads 盟约之币).

    Input is the entire client area in RGB uint8, without borders or title.
    Missing templates and unusable frames never confirm a drag or coin.
    """
    rgb = np.asarray(rgb)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or rgb.shape[0] < 270 or abs(rgb.shape[1]/rgb.shape[0] - 16/9) > .025):
        return False, False
    try:
        return (_score(rgb, "trash", 1746, 852) >= .80,
                _score(rgb, "name", 18, 302) >= .76)
    except (OSError, ValueError, cv2.error):
        return False, False


@lru_cache(maxsize=1)
def _destroy_template():
    buf = np.fromfile(str(_ASSETS / "destroy.png"), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid coin feedback template: destroy")
    b, g, r = cv2.split(cv2.resize(bgr, (56, 37), interpolation=cv2.INTER_AREA))
    return cv2.GaussianBlur(cv2.subtract(r, cv2.max(g, b)), (3, 3), 0)


def _destroy_button(rgb):
    # The X and two black glyphs travel with the item. Search the central
    # playfield at half reference scale, excluding the bottom-right trash UI.
    h, w = rgb.shape[:2]
    crop = rgb[round(h*.2):round(h*.8), round(w*.1):round(w*.9)]
    patch = cv2.resize(crop, (768, 324), interpolation=cv2.INTER_LINEAR)
    r, g, b = cv2.split(patch)
    red = cv2.GaussianBlur(cv2.subtract(r, cv2.max(g, b)), (3, 3), 0)
    tpl = _destroy_template()
    scores = cv2.matchTemplate(red, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < .80:
        return False
    match = red[y:y+tpl.shape[0], x:x+tpl.shape[1]]
    return float(match[tpl > 100].mean()) >= 80.


def clicked(rgb) -> tuple[bool, bool]:
    """Return (center destroy button visible, name reads coin).

    The same left name is also visible while dragging. Require both flags
    when confirming a single click. A trash target vetoes the button flag.
    """
    rgb = np.asarray(rgb)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or rgb.shape[0] < 270 or abs(rgb.shape[1]/rgb.shape[0] - 16/9) > .025):
        return False, False
    try:
        coin = _score(rgb, "name", 18, 302) >= .76
        trash = _score(rgb, "trash", 1746, 852) >= .80
        return not trash and _destroy_button(rgb), coin
    except (OSError, ValueError, cv2.error):
        return False, False
