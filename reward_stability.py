"""Frame-local reward geometry. All positions are in the captured shop strip."""
import math

import cv2
import numpy as np


def spacing(centers):
    return (centers[2][0] - centers[0][0]) / 2


def cards(shot, centers):
    """Split at the midpoints of the three price marks, never across a seam."""
    pitch = spacing(centers)
    h, w = shot.shape[:2]
    edges = [round(centers[0][0] - pitch / 2),
             round((centers[0][0] + centers[1][0]) / 2),
             round((centers[1][0] + centers[2][0]) / 2),
             round(centers[2][0] + pitch / 2)]
    return [(max(0, edges[i]), max(0, round(y - .10 * pitch)),
             min(w, edges[i+1]), min(h, round(y + 1.15 * pitch)))
            for i, (_, y) in enumerate(centers)]


def variants(rgb, pitch):
    """Keep native captures and map common 90% UI reference crops to this row."""
    h, w = rgb.shape[:2]
    seen = set()
    for reference in (pitch, 218.6, 218.6 * 2 / 3, 218.6 * 4 / 3):
        ratio = pitch / reference
        shape = round(w * ratio), round(h * ratio)
        if (shape in seen or shape[0] > math.ceil(pitch * 1.03)
                or shape[1] > math.ceil(pitch * 1.25)
                or (ratio != 1 and min(shape) < 8)):
            continue
        seen.add(shape)
        scaled = rgb if ratio == 1 else cv2.resize(
            rgb, shape, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        # OpenCV reports 1.0 everywhere for a constant CCOEFF template.
        if cv2.meanStdDev(scaled)[1].max() > .01:
            yield scaled


def confirm_name(shot, template, x, y, center, pitch, score):
    """Wide footer templates can share a class icon and almost all the background."""
    h, w = template.shape[:2]
    cx, cy = center
    left, right = round(cx - .28*pitch) - x, round(cx + .36*pitch) - x
    top, bottom = round(cy + .89*pitch) - y, round(cy + 1.00*pitch) - y
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        return score  # Custom portrait, alliance or partial-name crop.
    name = template[top:bottom, left:right].min(axis=2)
    if name.std() < 10:
        return score
    seen = shot[y+top:y+bottom, x+left:x+right].min(axis=2)
    glyphs = cv2.matchTemplate(seen, name, cv2.TM_CCOEFF_NORMED)
    return min(score, float(glyphs[0, 0]))


def observe(shot, centers, reference=None):
    """Measure each face and name separately so a single changed card counts."""
    if len(centers) != 3:
        return None
    # A one-pixel centroid variation at 720p must not shift the name crop.
    anchor = reference if reference and all(
        math.dist(a, b) <= 2 for a, b in zip(reference, centers)) else centers
    pitch = spacing(anchor)
    samples = []
    for i, (x, y) in enumerate(centers):
        center = shot[y-1:y+2, x-1:x+2]
        if center.shape[:2] != (3, 3):
            return None
        hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
        if cv2.countNonZero(cv2.inRange(hsv, (60, 80, 80), (82, 255, 255))) >= 5:
            return None
        x, y = anchor[i]
        half = round(.44 * pitch)
        for a, b in ((.10, .60), (.78, 1.02)):
            tile = shot[y+round(a*pitch):y+round(b*pitch), max(0,x-half):x+half]
            if not tile.size:
                return None
            samples.append(cv2.resize(tile, (48, 24), interpolation=cv2.INTER_AREA))
    return centers, np.stack(samples)


def consistent(first, second, *, readable=False):
    if first is None or second is None:
        return False
    positions, a = first
    current, b = second
    limit = max(2, spacing(positions) * .018)
    if any(math.dist(x, y) > limit for x, y in zip(positions, current)):
        return False
    if readable and (a.std(axis=(1, 2)).max(axis=1).min() < 10 or
                     b.std(axis=(1, 2)).max(axis=1).min() < 10):
        return False
    difference = np.abs(a.astype(np.int16) - b)
    return bool(difference.mean(axis=(1, 2, 3)).max() <= 5 and
                (difference.max(axis=3) > 25).mean(axis=(1, 2)).max() <= .045)
