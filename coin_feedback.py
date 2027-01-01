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


def _valid(rgb):
    return (rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
            and rgb.shape[0] >= 270 and abs(rgb.shape[1]/rgb.shape[0] - 16/9) <= .025)


def _drag_indicators(rgb):
    return (_score(rgb, "trash", 1746, 852) >= .80,
            _score(rgb, "name", 18, 302) >= .76)


def check(rgb) -> tuple[bool, bool]:
    """Return (red drag-to-discard icon visible, left name reads 盟约之币).

    Input is the entire client area in RGB uint8, without borders or title.
    Missing templates and unusable frames never confirm a drag or coin.
    """
    rgb = np.asarray(rgb)
    if not _valid(rgb):
        return False, False
    try:
        return _drag_indicators(rgb)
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
    # The mask mean below cannot reach 80 if every pixel is darker.
    if red.max() < 80:
        return False
    # A valid mask has mean red >= 80. Subtracting 45 with saturation
    # leaves at least 35 per masked pixel on average. A surrounding
    # rectangle can only increase that sum, including at the edges.
    th, tw = tpl.shape
    minimum = 35 * cv2.countNonZero(cv2.compare(tpl, 100, cv2.CMP_GT))
    signal = cv2.subtract(red, 45)
    # A top-left location (x, y) fits inside the expanded rectangle
    # beginning at (floor(x / 8) * 8, floor(y / 8) * 8). Include the
    # final partial groups against the right and bottom with zero padding.
    integral = cv2.integral(cv2.copyMakeBorder(signal, 0, 7, 0, 7, cv2.BORDER_CONSTANT),
                            sdepth=cv2.CV_32S)
    a, b = th + 7, tw + 7
    total = (integral[a::8, b::8] - integral[:-a:8, b::8]
             - integral[a::8, :-b:8] + integral[:-a:8, :-b:8])
    if int(total.max()) < minimum:
        return False
    scores = cv2.matchTemplate(red, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < .80:
        return False
    match = red[y:y+tpl.shape[0], x:x+tpl.shape[1]]
    return float(match[tpl > 100].mean()) >= 80.


def interaction(rgb) -> tuple[bool, bool, bool]:
    """Read drag target, single-click destroy button and coin name once.

    Input guards must distinguish an unreadable frame from a clear shop.
    A drag target always vetoes the single-click button.
    """
    rgb = np.asarray(rgb)
    if not _valid(rgb):
        raise RuntimeError("装备反馈画面无效，已取消操作。")
    try:
        trash, coin = _drag_indicators(rgb)
        return trash, not trash and _destroy_button(rgb), coin
    except (OSError, ValueError, cv2.error) as exc:
        raise RuntimeError("无法识别装备反馈，已取消操作。") from exc


def clicked(rgb) -> tuple[bool, bool]:
    """Return (center destroy button visible, name reads coin).

    The same left name is also visible while dragging. Require both flags
    when confirming a single click. A trash target vetoes the button flag.
    """
    try:
        _, destroy, coin = interaction(rgb)
        return destroy, coin
    except RuntimeError:
        return False, False
