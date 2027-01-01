"""Offline PRTS shop portrait matching. No OCR, no video exemplars.
Scores are high-pass image correlations, not calibrated probabilities.
"""
from functools import lru_cache
import json
from pathlib import Path
import zipfile
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent

def _images(elite, skin):
    src = _ROOT / 'assets' / 'prts_images.zip'
    folders = {'avatar'}
    if elite:
        folders.add('elite')
    if skin:
        folders.add('skin')
    with zipfile.ZipFile(src) as z:
        names = {r['operator']: r['name'] for r in json.loads(z.read('catalog.json'))}
        for path in z.namelist():
            folder, _, filename = path.partition('/')
            if folder not in folders or not filename.endswith('.png'):
                continue
            operator = filename[:-4]
            if folder == 'skin':
                operator = operator.rsplit('_skin', 1)[0]
            yield names[operator], z.read(path)


def _hp(g):
    g = g.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 1.32)

@lru_cache(maxsize=3)
def _gallery(elite, skin):
    names, features, refs = [], [], []
    for name, raw in _images(elite, skin):
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3:
            continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if im.shape[-1] == 4:
            gray = (gray.astype(np.float32) - 40) * (im[:,:,3] / np.float32(255)) + 40
        ref = cv2.resize(gray, (90, 90), interpolation=cv2.INTER_AREA)
        tile = cv2.resize(ref, (30, 30), interpolation=cv2.INTER_AREA)
        small, large = _hp(tile), _hp(ref)
        # Some cards frame the lower right of the source art, for example 风丸.
        for d in (0, 5):
            features.append(small[11+d:24+d,8+d:22+d].ravel())
            k = 3*d
            refs.append(np.ascontiguousarray(large[33+k:72+k,24+k:66+k]))
            names.append(name.replace('(卫戍协议)', ''))
    vectors = np.asarray(features, dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    return names, np.ascontiguousarray(vectors.T), refs

def _predict(slot_rgb, elite, skin, wide):
    """Return (best guess, correlation, reliable) for an RGB 219 by 279 shop tile."""
    if slot_rgb is None or not slot_rgb.size:
        return '', 0., False
    if slot_rgb.shape[:2] != (279, 219):
        slot_rgb = cv2.resize(slot_rgb, (219, 279), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(slot_rgb[:166], cv2.COLOR_RGB2GRAY)
    names, vectors, refs = _gallery(elite, skin)
    # Rank 13x14 windows around the portrait centre using three scales.
    patches = []
    for scale in ((.78,.82,.86,.91,.95,1.,1.06) if wide else (.82,.91,1.)):
        f = 1 / (6 * scale)
        q = _hp(cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        x = round(f * 150) - 7
        y = round(f * 68) - 4
        windows = np.lib.stride_tricks.sliding_window_view(q,(13, 14))
        rad=6 if wide else 2
        patches.append(windows[max(y-rad,0):y+rad+1,max(x-rad,0):x+rad+1].reshape(-1, 182))
    q = np.concatenate(patches)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)
    scores = (q @ vectors).max(axis=0)
    best_ids = np.argsort(scores)[-24 if wide else -5:]
    if not wide and scores[best_ids[-1]] > .70 and scores[best_ids[-2]] < .52:
        best_ids = best_ids[-2:]
    # Verify the shortlist at triple resolution, allowing for UI scaling.
    results = []
    for scale in (.79, .82, .85, .88, .91, .925, .94, .97, 1., 1.03):
        f = .5 / scale
        q = _hp(cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        x = round(f * 150) - 21
        y = round(f * 68) - 12
        rad=18 if wide else 8
        area = q[max(0,y-rad):y+39+rad,max(0,x-rad):x+42+rad]
        for j in best_ids:
            r = cv2.matchTemplate(area, refs[j], cv2.TM_CCORR_NORMED)
            results.append((float(r.max()), names[j]))
    score, name = max(results)
    # A skin and its base operator may tie. Require a lead over other names.
    second = max((v for v, n in results if n != name), default=0.)
    return name, score, bool(score >= .48 and score - second >= .12)

def predict(slot_rgb, elite=False, skin=False, *, retry=True):
    """First try the normal placement. Expand only on rejects during shop transitions."""
    result = _predict(slot_rgb, elite, skin, False)
    if result[2] or not retry or slot_rgb is None or not slot_rgb.size:
        return result
    alt = _predict(slot_rgb, elite, skin, True)
    return alt if alt[2] or alt[1] > result[1] else result
