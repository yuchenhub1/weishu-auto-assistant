"""Rendered game cursor check. It may postpone a refresh, never identify a purchase."""
from functools import lru_cache

import cv2
import numpy as np

import game_ui
import shop_names


# Binary outline of the white diagonal at the tip, at 1080p / 90% UI.
# This omits both the card behind the cursor and its translucent glow.
_TIP = np.zeros((40, 38), np.uint8)
cv2.fillPoly(_TIP, [np.int32([(4, 4), (19, 16), (17, 17), (30, 30), (26, 31),
                             (35, 40), (29, 40), (22, 31), (20, 31), (13, 19), (11, 19)])], 255)


def arrows(band):
    """Yield (x, y) of pointer tips in a region normalized to 1080p game space."""
    if (band is None or band.ndim != 3 or band.shape[2] != 3
            or band.shape[0] < 40 or band.shape[1] < 38):
        return
    yield from _arrows(band)


def _arrows(band):
    """Screen for a diagonal on every third line before comparing the RGB tip."""
    green = cv2.extractChannel(band[::3], 1)
    white = cv2.threshold(green, 224, 255, cv2.THRESH_BINARY)[1]
    h, w = len(white) - 12, white.shape[1] - 35

    def offset(x, y):
        return white[y:y+h, x:x+w]

    peaks = cv2.bitwise_and(offset(12, 5), offset(28, 12))
    for x, y in ((10, 4), (18, 7), (24, 9), (25, 10)):
        cv2.bitwise_and(peaks, offset(x, y), dst=peaks)
    for x, y in ((25, 1), (5, 10), (35, 6)):
        cv2.subtract(peaks, offset(x, y), dst=peaks)
    if not cv2.countNonZero(peaks):
        return
    # Text edges sometimes leave isolated pixels. Check clusters only.
    peaks = cv2.erode(peaks, np.ones((1, 2), np.uint8))
    # Bound work even on a noisy or corrupt image.
    for _ in range(8):
        _, value, _, (x, row) = cv2.minMaxLoc(peaks)
        if not value:
            break
        y = row*3
        peaks[max(0, row-5):row+6, max(0, x-10):x+11] = 0
        left, top = max(0, x-8), max(0, y-8)
        roi = band[top:y+51, left:x+49]
        if roi.shape[0] < 40 or roi.shape[1] < 38:
            continue
        bright = cv2.inRange(roi, (225,)*3, (255,)*3)
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(bright, _TIP, cv2.TM_CCOEFF_NORMED))
        if score >= .74:
            yield left+u, top+v


# A conservative footprint of the game pointer relative to its bright tip.
# The body is wider than the pointed part. Only the intersection with the
# *aligned* text matters, not a rectangular neighbourhood of the slot.
_POINTER = np.zeros((78, 70), np.uint8)
cv2.fillPoly(_POINTER, [np.int32([(0, 0), (20, 8), (63, 44), (67, 73),
                                 (22, 77), (12, 47), (22, 42)])], 255)


@lru_cache(maxsize=64)
def _glyphs(key, variant):
    text = shop_names.variants(key)[variant][0]
    ink = cv2.subtract(text, cv2.blur(text, (7, 7))) > 22
    ink[-40:-35] = False
    ink[-35:, :28] = False
    ink[:-40, 80:] = False
    return ink


def _crosses_label(band, key, variant, left, top, x, y):
    """A shared pact and an arrow on a neighbouring card cannot veto refresh."""
    text = shop_names.variants(key)[variant][0]
    h, w = text.shape
    x, y = x-left, y-top
    l, t = max(0, x), max(0, y)
    r, b = min(w, x+_POINTER.shape[1]), min(h, y+_POINTER.shape[0])
    if l >= r or t >= b or left < 0 or top < 0:
        return False
    hidden = np.zeros_like(text, dtype=bool)
    hidden[t:b, l:r] = _POINTER[t-y:b-y, l-x:r-x]
    ink = _glyphs(key, variant)
    visible = ~hidden[-35:, 28:]
    # A pointer beside a short label can still obscure its matching window.
    # Reject small grazes in empty margins, including those on adjacent cards.
    if np.count_nonzero(ink & hidden) < 8 and visible.size-np.count_nonzero(visible) < .15*visible.size:
        return False
    # Pacts such as 炎 are shared. Where enough strokes remain, use them as
    # negative evidence only. Sparse remnants are inconclusive, so wait.
    if np.count_nonzero(visible & ink[-35:, 28:]) < 30:
        return True
    sample = band[top+h-35:top+h, left+28:left+w]
    if sample.shape[:2] != visible.shape:
        return False
    seen = shop_names.plane(sample)[visible]
    expected = text[-35:, 28:][visible]
    # OpenCV treats bare vectors as one-column images. Keep a single row
    # to avoid an expensive tall transform for this aligned comparison.
    similarity = cv2.matchTemplate(seen[None, :], expected[None, :], cv2.TM_CCOEFF_NORMED)
    return similarity[0, 0] >= .65


def _possible(band, start, keys, x, y):
    """At least one exposed row must support a preset. Never raise a match score."""
    if '' in keys:
        # User-defined crops need not have the same layout as the presets.
        return True
    base = max(0, start-24)
    tile = shop_names.plane(band[:, base:start+150])
    for key in keys:
        for variant, (text, _, _) in enumerate(shop_names.variants(key)):
            # Locate the full template from either row. Keep this crop and
            # these offsets together so both checks refer to the same slot.
            h = len(text)
            rows = ((tile[-h-51:-46], text[:-40, :80], base, len(band)-h-51),
                    (tile[-86:-6], text[-35:, 28:], base-28, len(band)-h-51))
            for area, ref, left, top in rows if y >= len(band)-85 else reversed(rows):
                match = cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(match)
                if score >= .82 and _crosses_label(band, key, variant, left+u, top+v, x, y):
                    return True
    return False


def covered_slot(shot, keys, bought=(), *, ratio=None, checked_shop=False):
    """Find an eligible card with a cursor crossing its text, or return None.

    The OS hotspot can already be outside the shop while the game still
    displays the pointer. Treat this as a reason to get a fresh frame only.
    """
    if not keys or shot is None:
        return None
    if ratio is None:
        setting = game_ui.active.get()
        ratio = 1920/setting[1]*90/setting[0] if setting else 1.
    h, w = shot.shape[:2]
    if not (1120 <= w*ratio <= 1600 and 200 <= h*ratio <= 355):
        return None
    band = shot[-round(198/ratio):]
    if abs(ratio-1.) >= .001:
        band = cv2.resize(band, (round(w*ratio), 198), interpolation=cv2.INTER_LINEAR)
    for x, y in arrows(band):
        # A card is about 219 px wide. The labels are on the left, and
        # the pointer spreads down/right. Ignore its presence on empty art.
        slot = round((x-35)*6/band.shape[1])
        if not 0 <= slot < 6 or slot in bought:
            continue
        start = round(slot*band.shape[1]/6)
        if -49 <= x-start <= 117 and _possible(band, start, keys, x, y):
            if not checked_shop:
                # The live engine has already checked this exact frame.
                # Independent strip previews may include a reward overlay.
                import core
                if core.reward_pending(shot):
                    return None
            return slot
    return None
