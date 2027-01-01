"""Name and alliance strips for shop purchases. No face or price matching."""
from functools import lru_cache
from pathlib import Path

import game_ui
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
    out = cv2.extractChannel(rgb, 0)
    tmp = cv2.extractChannel(rgb, 1)
    cv2.min(out, tmp, out)
    cv2.extractChannel(rgb, 2, tmp)
    return cv2.min(out, tmp, out)


def small(image):
    return cv2.resize(image, None, fx=1/3, fy=1/3, interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=48)
def _strip(key):
    rgb = load()[key]
    text = plane(rgb[:, :111])
    return text, small(text), rgb.shape[1]


@lru_cache(maxsize=48)
def _canonical(key):
    # A card can be enabled in both groups. Only merge pixel-identical
    # captures of the same operator, including their original click width.
    stack = '叠层_' + key.split('_', 1)[1]
    if key != stack and stack in load() and np.array_equal(load()[key], load()[stack]):
        return stack
    return key


@lru_cache(maxsize=48)
def _keys(key):
    video = '录像_' + key.split('_', 1)[1]
    return (key,) if key == video else (key, video)


@lru_cache(maxsize=48)
def variants(key):
    return [_strip(k) for k in _keys(key)]


def _spectrum(image, shape):
    h, w = image.shape
    padded = np.zeros(shape, np.float32)
    padded[:h, :w] = image
    # A full transform lets OpenCV use its optimized native FFT backend.
    return cv2.dft(padded)


@lru_cache(maxsize=72)
def _template_spectrum(key, shape):
    # Zero-mean unit template. The image norm is shared by all strips
    # with the same dimensions, including most of the video captures.
    tiny = _strip(key)[1]
    centered = tiny.astype(np.float32) - float(tiny.mean())
    return _spectrum(centered / cv2.norm(centered), shape)


def _window_sums(integral, h, w):
    return (integral[h:, w:] - integral[:-h, w:]
            - integral[h:, :-w] + integral[:-h, :-w])


class _Prepared:
    """All non-template state belongs to exactly one captured shop."""

    def __init__(self, area, top, ratio, single):
        self.area, self.top, self.ratio = area, top, ratio
        self.single = single
        self.reduced = small(area)
        self.bands = []
        width = area.shape[1]
        for j in range(6):
            # Each preset uses 111 px of text. Exclude prices and adjacent cards.
            start = round(j * width / 6)
            left = max(0, start - 24)
            right = min(width - 111 + 1, start + 36)
            self.bands.append((left//3, (right+2)//3))
        self.spectrum = None
        self.offsets = [left for left, _ in self.bands]
        self.norms = {}
        self.peaks = {}
        self.hits = {}
        self.rechecks = {}
        self.results = {}

    def coarse(self, key, tiny):
        # Compute the valid part of TM_CCOEFF_NORMED. No padding beyond
        # the next efficient DFT size is needed for valid correlations.
        if self.spectrum is None:
            image = self.reduced
            # Only the six bands are ever read. Retain the full footprint of
            # the last sliding window in each band so no patch crosses a seam.
            margin = tiny.shape[1] - 1
            if sum(right-left+margin for left, right in self.bands) < image.shape[1]:
                pieces = [image[:, left:right+margin] for left, right in self.bands]
                offset = 0
                for i, piece in enumerate(pieces):
                    self.offsets[i] = offset
                    offset += piece.shape[1]
                image = cv2.hconcat(pieces)
            shape = tuple(map(cv2.getOptimalDFTSize, image.shape))
            self.spectrum = _spectrum(image, shape)
            self.sums, self.squares = cv2.integral2(image)
        if tiny.shape not in self.norms:
            h, w = tiny.shape
            sums = _window_sums(self.sums, h, w).astype(np.float64)
            variance = _window_sums(self.squares, h, w) - sums*sums/(h*w)
            # Constant windows have zero correlation.
            norm = np.sqrt(np.maximum(variance, 0.)).astype(np.float32)
            np.reciprocal(norm, out=norm, where=norm > 0)
            self.norms[tiny.shape] = norm
        scale = self.norms[tiny.shape]
        product = cv2.mulSpectrums(self.spectrum, _template_spectrum(key, self.spectrum.shape),
                                   0, conjB=True)
        dots = cv2.idft(product, flags=cv2.DFT_SCALE)
        return cv2.multiply(dots[:scale.shape[0], :scale.shape[1]], scale)

    def locate(self, key, tiny, slot=None):
        if key in self.peaks:
            return self.peaks[key]
        # Verification has only one target and no other templates with
        # which to share the setup. Keep its short, direct OpenCV path.
        locked = self.single and slot is not None and 0 <= slot < 6
        direct = self.single and not locked
        if locked:
            # Keep context either side of the chosen cell for OpenCV's
            # correlation kernel. Only the original band may supply a peak.
            left, right = self.bands[slot]
            margin = tiny.shape[1] - 1
            span = right-left + 3*margin
            start = max(0, min(left-margin, self.reduced.shape[1]-span))
            scores = cv2.matchTemplate(self.reduced[:, start:start+span], tiny, cv2.TM_CCOEFF_NORMED)
        elif direct:
            scores = cv2.matchTemplate(self.reduced, tiny, cv2.TM_CCOEFF_NORMED)
        else:
            scores = self.coarse(key, tiny)
        points = [None]*6
        for j in (slot,) if locked else range(6):
            left, right = self.bands[j]
            offset = left if direct else (left-start if locked else self.offsets[j])
            band = scores[:, offset:offset+right-left]
            if not band.size:
                continue
            _, approx, _, (u, v) = cv2.minMaxLoc(band)
            # Numerical rounding must never decide a close threshold or tie.
            if not direct and approx >= .729:
                band[v, u] = -2
                second = cv2.minMaxLoc(band)[1]
                band[v, u] = approx
                if approx <= .731 or second >= approx - .002:
                    scores = cv2.matchTemplate(self.reduced, tiny, cv2.TM_CCOEFF_NORMED)
                    direct = True
                    _, approx, _, (u, v) = cv2.minMaxLoc(scores[:, left:right])
            if approx >= .73:
                points[j] = ((left+u)*3, v*3)
        if not locked:
            self.peaks[key] = points
        return points


def prepare(shot, *, single=False):
    if shot is None or min(shot.shape[:2]) < 4:
        return None
    shot, ratio = game_ui.align(shot,game_ui.active.get())
    top = max(0, shot.shape[0] - 171)
    area = plane(shot[top:])
    return _Prepared(area, top, ratio, single)


@lru_cache(maxsize=48)
def _appearances(key):
    # Plain changes in gain and offset already cancel in CCOEFF_NORMED.
    # Clipping at either end, antialiasing and heavier strokes do not.
    text = _strip(key)[0]
    return (np.minimum(text, 80), np.maximum(text, 112),
            cv2.GaussianBlur(text, (7, 7), 1.65),
            cv2.dilate(text, np.ones((3, 3), np.uint8)))


def _strokes(strip, clipped):
    letters = strip[-35:, 28:]
    # Clipped text retains fewer fine edges. Remove its background at a
    # slightly larger scale so ringing around the letters does not dominate.
    size, sigma = (13, 2.6) if clipped else (7, 1.6)
    return cv2.subtract(letters, cv2.GaussianBlur(letters, (size, size), sigma))


def _aligned(a, b):
    """Estimate correlation of an already aligned pair without a sliding search.

    Var(a-b) = Var(a) + Var(b) - 2 Cov(a,b). Never emit this estimate
    as a match score. Low contrast and close decisions use matchTemplate.
    """
    ma, sa = cv2.meanStdDev(a)
    mb, sb = cv2.meanStdDev(b)
    sa, sb = float(sa[0, 0]), float(sb[0, 0])
    if min(sa, sb) < 8.:
        return None
    delta = float(ma[0, 0]) - float(mb[0, 0])
    variance = cv2.norm(a, b, cv2.NORM_L2SQR) / a.size - delta*delta
    return (sa*sa + sb*sb - variance) / (2*sa*sb)


def _recheck_text(key, crop, score):
    """Check the same aligned glyphs only, never search another card."""
    bright, dark, smooth, bold = _appearances(key)
    level = cv2.mean(crop)[0]
    if level > 175:
        options = (bright,)
    elif level < 35:
        options = (dark,)
    else:
        options = (smooth, bold)
    for ref in options:
        # All three regions must pass with ONE variant. In particular a
        # shared alliance cannot make up for an unreadable name, or vice versa.
        estimate = _aligned(crop, ref)
        if estimate is not None and estimate < .895:
            continue
        value = float(cv2.matchTemplate(crop, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
        if value < .90:
            continue
        name = cv2.matchTemplate(crop[-35:, 28:], ref[-35:, 28:], cv2.TM_CCOEFF_NORMED)
        pact = cv2.matchTemplate(crop[:-40, :80], ref[:-40, :80], cv2.TM_CCOEFF_NORMED)
        value = min(value, float(name[0, 0]), float(pact[0, 0]))
        if value < .90:
            continue
        # The outline of a blurred two-character label can match an entirely
        # different name. Also require local strokes after background removal.
        clipped = level > 175 or level < 35
        detail = cv2.matchTemplate(_strokes(crop, clipped), _strokes(ref, clipped),
                                   cv2.TM_CCOEFF_NORMED)
        if detail[0, 0] >= .85:
            score = max(score, value)
    return score


def search(prepared, key, slot=None):
    if prepared is None:
        return (0., 0, 0, 0, 0)
    key = _canonical(key)
    query = (key, slot)
    if query not in prepared.results:
        prepared.results[query] = _search(prepared, key, slot)
    return prepared.results[query]


def _search(prepared, key, slot):
    best = (0., 0, 0, 0, 0)
    area, top, ratio = prepared.area, prepared.top, prepared.ratio
    width = area.shape[1]
    for k, (text, tiny, card_width) in zip(_keys(key), variants(key)):
        h, w = text.shape
        if area.shape[0] < h or width < card_width:
            continue
        points = prepared.locate(k, tiny, slot)
        for j in range(6) if slot is None else (slot,):
            if j >= len(points) or points[j] is None:
                continue
            cached = prepared.hits.get((k, j))
            if cached is not None:
                if cached[0] > best[0]:
                    best = cached
                continue
            x, y = points[j]
            x0, y0 = max(0, x-4), max(0, y-4)
            roi = area[y0:y+h+4, x0:x+w+4]
            if roi.shape[0] < h or roi.shape[1] < w:
                continue
            _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(roi, text, cv2.TM_CCOEFF_NORMED))
            if score <= best[0] and (score < .72 or best[0] >= .85):
                continue
            # Require the name row too. Different operators can share both alliances.
            crop = roi[dy:dy+h, dx:dx+w]
            name, ref = crop[-35:, 28:], text[-35:, 28:]
            estimate = _aligned(name, ref)
            # The original score is the smaller of the two. A clearly
            # stronger name cannot change that minimum or the tie order.
            if estimate is None or estimate <= score + .005:
                name_score = cv2.matchTemplate(name, ref, cv2.TM_CCOEFF_NORMED)[0, 0]
                score = min(score, float(name_score))
            hit = (score, x0 + dx, top + y0 + dy, card_width, h)
            prepared.hits[k, j] = hit
            if score > best[0]:
                best = hit
    # Preserve ordinary matches and the original tie-breaking. Only a close
    # miss needs additional local comparisons, never another whole-shop scan.
    if .72 <= best[0] < .85:
        for k in _keys(key):
            for j in range(6) if slot is None else (slot,):
                raw = prepared.hits.get((k, j))
                if raw is None or raw[0] < .72:
                    continue
                hit = prepared.rechecks.get((k, j))
                if hit is None:
                    score, x, y, w, h = raw
                    crop = area[y-top:y-top+h, x:x+_strip(k)[0].shape[1]]
                    hit = (_recheck_text(k, crop, score), x, y, w, h)
                    prepared.rechecks[k, j] = hit
                if hit[0] > best[0]:
                    best = hit
    if ratio != 1. and best[0]:
        return (best[0], *(round(v/ratio) for v in best[1:]))
    return best
