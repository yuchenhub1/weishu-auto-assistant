"""Offline PRTS catalogue and pose-aware matching of an explicitly selected body."""
from pathlib import Path
from functools import lru_cache
import io, json, zipfile
import cv2
import numpy as np
from PIL import Image, PngImagePlugin

ARCHIVE = Path(__file__).resolve().parent / 'assets' / 'prts_images.zip'


@lru_cache(maxsize=1)
def entries():
    with zipfile.ZipFile(ARCHIVE) as archive:
        return json.loads(archive.read('catalog.json'))


def preview(index, avatar=False):
    key = 'avatar/'+entries()[index]['operator']+'.png' if avatar else f'body/{index}.png'
    with zipfile.ZipFile(ARCHIVE) as archive:
        return Image.open(io.BytesIO(archive.read(key))).convert('RGBA')


def export_body(index, folder):
    entry = entries()[index]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('PRTS_' + entry['id'] + '.png')
    info = PngImagePlugin.PngInfo()
    info.add_text('PRTS_front', entry['id'])
    info.add_text('Source', entry['url'])
    buffer = io.BytesIO()
    preview(index).save(buffer, 'PNG', pnginfo=info)
    raw = buffer.getvalue()
    counter = 1
    while path.exists():
        if path.read_bytes() == raw:
            return path
        counter += 1
        path = folder / f"PRTS_{entry['id']}_{counter}.png"
    with path.open('xb') as f:
        f.write(raw)
    return path


def model_index(path):
    if Path(path).suffix.lower() != '.png':
        return None
    with Image.open(path) as im:
        key = im.info.get('PRTS_front')
    if key:
        return next(i for i, entry in enumerate(entries()) if entry['id'] == key)
    return None


@lru_cache(maxsize=24)
def poses(index):
    import front_library
    lib = front_library.load()
    entry = entries()[index]
    if not lib or lib.names[index] != entry['operator'] or lib.labels[index] != entry['name']+' · '+entry['skin']:
        raise ValueError('PRTS 正面模型与特征库版本不符')
    result = []
    for desc, xy, offsets in lib.views:
        start, end = offsets[index:index+2]
        result.append((xy[start:end].astype(np.float32), desc[start:end].astype(np.float32)))
    return result


def match(gray, index, minimum):
    # Screen to template direction allows multiple instances of the same operator.
    keys, desc = cv2.SIFT_create(contrastThreshold=.024).detectAndCompute(gray, None)
    if desc is None or len(desc) < minimum:
        return None
    matcher = cv2.BFMatcher()
    points = np.float32([p.pt for p in keys])
    best = None
    for xy, reference in poses(index):
        matches = matcher.knnMatch(desc, reference, k=2)
        good = [m for m, n in matches if m.distance < .81*n.distance and m.distance < 330]
        if len(good) < minimum:
            continue
        src = xy[[p.trainIdx for p in good]]
        dst = points[[p.queryIdx for p in good]]
        mat, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                               ransacReprojThreshold=4.2, maxIters=500)
        if mat is None or not (.45 < mat[0,0] < 2.15 and abs(mat[1,0]) < .22*mat[0,0]):
            continue
        inside = mask.ravel().astype(bool)
        votes = min(len(np.unique(np.round(p[inside]/3), axis=0)) for p in (src,dst))
        if votes < max(6, minimum) or np.linalg.norm(np.ptp(src[inside],axis=0)) < 22:
            continue
        x,y = np.rint(mat @ [108,101,1.]).astype(int)
        if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0] and (not best or votes > best[0]):
            best = (votes, len(good), int(x), int(y))
    return best
