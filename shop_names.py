"""Name and alliance strips for shop purchases. No face or price matching."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def load():
    with np.load(Path(__file__).parent / 'assets' / 'shop_names.npz', allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def key_for(name, original, economy):
    refs = load()
    if not name:
        # Only upgrade the original distributed crop. Custom captures remain literal.
        if not np.array_equal(original, refs['原版_诗怀雅']):
            return ''
        name = '诗怀雅'
    for prefix in (('经济', '叠层', '录像') if economy else ('叠层', '经济', '录像')):
        key = prefix + '_' + name
        if key in refs:
            return key
    raise ValueError('缺少商店文字模板 ' + name)


def plane(rgb):
    # White glyphs remain bright on each channel, unlike the coloured card.
    r, g, b = cv2.split(rgb)
    return cv2.min(cv2.min(r, g), b)


def small(image):
    return cv2.resize(image, None, fx=1/3, fy=1/3, interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=48)
def variants(key):
    name = key.split('_', 1)[1]
    keys = dict.fromkeys((key, '录像_' + name))
    result = []
    for k in keys:
        rgb = load()[k]
        text = plane(rgb[:, :111])
        result.append((text, small(text), rgb.shape[1]))
    return result


def prepare(shot):
    if shot is None or min(shot.shape[:2]) < 4:
        return None
    top = max(0, shot.shape[0] - 171)
    area = plane(shot[top:])
    return area, small(area), top


def search(prepared, key, slot=None):
    best = (0., 0, 0, 0, 0)
    if prepared is None:
        return best
    area, reduced, top = prepared
    width = area.shape[1]
    for text, tiny, card_width in variants(key):
        h, w = text.shape
        if area.shape[0] < h or width < card_width:
            continue
        scores = cv2.matchTemplate(reduced, tiny, cv2.TM_CCOEFF_NORMED)
        for j in range(6) if slot is None else (slot,):
            # Text starts near the left edge. Exclude prices and adjacent cards.
            left = max(0, round(j * width / 6) - 24)
            right = min(width - w + 1, round(j * width / 6) + 36)
            band = scores[:, left//3:(right+2)//3]
            if not band.size:
                continue
            _, approx, _, (u, v) = cv2.minMaxLoc(band)
            if approx < .73:
                continue
            x, y = (left//3 + u)*3, v*3
            x0, y0 = max(0, x-4), max(0, y-4)
            roi = area[y0:y+h+4, x0:x+w+4]
            if roi.shape[0] < h or roi.shape[1] < w:
                continue
            _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(roi, text, cv2.TM_CCOEFF_NORMED))
            if score <= best[0]:
                continue
            # Require the name row too. Different operators can share both alliances.
            crop = roi[dy:dy+h, dx:dx+w]
            name_score = cv2.matchTemplate(crop[-35:, 28:], text[-35:, 28:], cv2.TM_CCOEFF_NORMED)[0, 0]
            score = min(score, float(name_score))
            if score > best[0]:
                best = (score, x0 + dx, top + y0 + dy, card_width, h)
    return best
