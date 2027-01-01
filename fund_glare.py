"""A narrow fallback for two bright digits beneath a moving gold HUD highlight."""

import cv2
import numpy as np


def _components(plane, levels):
    """Locate both glyphs independently at several raw intensity levels."""
    height, width = plane.shape
    pairs = []
    for level in levels:
        stats = cv2.connectedComponentsWithStats((plane >= level).view(np.uint8), 8)[2]
        boxes = sorted((x, y, w, h) for x, y, w, h, area in stats[1:].tolist()
                       if area >= max(6, .01 * height**2))
        if len(boxes) != 2:
            continue
        (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes
        if (not all(x > 0 and y > 0 and x+w < width and y+h < height
                    and .55*height <= h <= .90*height and .27*h <= w <= .94*h
                    for x, y, w, h in boxes)
                or abs(y1-y2) > .14*h1 or abs(h1-h2) > .14*h1
                or not 0 <= x2-x1-w1 <= .40*h1
                or abs(x1+x2+w2-width) > .44*h1):
            continue
        pairs.append(boxes)
    if len(pairs) < 3:
        return None
    centers = np.rint(np.median(pairs, axis=0)).astype(int)
    # Ignore isolated flashes with unstable contours, even when their
    # component count happens to be correct at several thresholds.
    stable = np.max(np.abs(np.asarray(pairs) - centers), axis=(1, 2)) <= .10*height
    return centers if np.count_nonzero(stable) >= 3 else None


def _normalize(rows):
    rows -= rows.mean(axis=1, keepdims=True)
    rows /= np.sqrt((rows*rows).sum(axis=1, keepdims=True) + 1e-8)
    return rows


def _glyph(light, box, templates):
    """Compare native samples in a one-pixel neighbourhood of the measured box."""
    x, y, w, h = box
    field = light[y-1:y+h+1, x-1:x+w+1]
    scores = np.full(10, -1., dtype=np.float32)
    for u in (w, w-1):
        for v in (h, h-1):
            # Stack glyphs vertically so all ten are resampled together.
            bank = cv2.resize(templates, (u, 10*v), interpolation=cv2.INTER_AREA)
            windows = np.lib.stride_tricks.sliding_window_view(field, (v, u))
            pixels = _normalize(np.array(windows, order="C").reshape(-1, u*v))
            sim = _normalize(bank.reshape(10, -1)) @ pixels.T
            np.maximum(scores, sim.max(axis=1), out=scores)
    first, second = scores.argsort()[-2:][::-1]
    if not np.isfinite(scores[first]) or scores[first] - scores[second] < .10:
        return None
    return int(first), float(scores[first])


def read_pair(shot, templates, threshold, evidence):
    """Require independent, co-located green and blue readings with a clear margin."""
    height, width = shot.shape[:2]
    # Bound temporary correlation windows, including a miscalibrated
    # whole-screen region. This path is only for a compact HUD label.
    if (not 23 <= height <= 128 or not 1.2*height <= width <= 2*height
            or len({n for n, _ in evidence}) > 1
            or shot[:, :, 1].max() < 248 or shot[:, :, 2].max() < 180):
        return None
    observed = list(evidence)
    result = _fit(shot, templates, threshold, observed)
    if result is not None or height < 36 or len({n for n, _ in observed}) > 1:
        return result
    # A native high-DPI capture can have a softness spread of 2+ pixels.
    # Restore the calibrated 1080p glyph height and retain any native vote
    # as an explicit veto. Never re-match the same pixels as a fresh frame.
    normalized = cv2.resize(shot, (round(width*30/height), 30), interpolation=cv2.INTER_AREA)
    clean = cv2.addWeighted(normalized, 1.75, cv2.GaussianBlur(normalized, (3, 3), .8), -.75, 0)
    return _fit(clean, templates, threshold, observed)


def _fit(shot, templates, threshold, evidence):
    height = shot.shape[0]
    # The red plane is saturated. Use green just below clipping and
    # the broader blue stroke intensities independently to find the pair.
    green = _components(shot[:, :, 1], range(236, 251, 2))
    if green is None:
        return None
    blue = _components(shot[:, :, 2], range(132, 185, 4))
    if blue is None or np.max(np.abs(green-blue)) > .10*height:
        return None
    amount = evidence[0][0] if evidence else None
    score = min((s for _, s in evidence), default=1.)
    masks = templates.reshape(-1, templates.shape[-1])
    for channel, floor, boxes in ((1, 200, green), (2, 88, blue)):
        light = np.maximum(shot[:, :, channel].astype(np.float32)-floor, 0)
        digits = [_glyph(light, box, masks) for box in boxes]
        if any(item is None or item[1] < max(.80, threshold) for item in digits):
            return None
        value = digits[0][0]*10 + digits[1][0]
        evidence.append((value, min(digits[0][1], digits[1][1])))
        if value < 10 or (amount is not None and value != amount):
            return None
        amount = value
        score = min(score, digits[0][1], digits[1][1])
    return amount, score
