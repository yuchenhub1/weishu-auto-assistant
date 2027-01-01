"""Confirm the operator in the left-hand detail panel before a sale.

Only a complete title matched against the local PRTS catalogue is accepted.
The level and equipment bars are not consulted.  The static attribute labels
used to locate the panel are from the supplied recording, frame 8470.
"""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import prts_catalog


_ROOT = Path(__file__).resolve().parent / 'assets' / 'sale_identity'


@dataclass(frozen=True)
class Result:
    name: str = ''
    score: float = 0.
    reason: str = ''


def canonical(name):
    # The collection names distinguish skins and scenario-specific duplicates.
    if not isinstance(name, str):
        return ''
    base = name.split(' · ', 1)[0].strip()
    return re.sub(r'\((卫戍协议|集成战略|医疗|近卫)\)$', '', base)


def _profile(gray):
    small = cv2.resize(gray.astype(np.float32), (96, 24), interpolation=cv2.INTER_AREA)
    vec = cv2.GaussianBlur(small, (5, 5), .85).reshape(-1)
    vec -= vec.mean()
    return vec / (np.linalg.norm(vec) + 1e-6)


def _render(name, font):
    left, top, right, bottom = font.getbbox(name)
    img = Image.new('L', (right-left, bottom-top))
    ImageDraw.Draw(img).text((-left, -top), name, font=font, fill=255)
    gray = np.asarray(img)
    x, y, width, height = cv2.boundingRect((gray > 128).astype(np.uint8))
    if not width or not height:
        return None
    return width, _profile(gray[y:y+height, x:x+width])


@lru_cache(maxsize=1)
def _bank():
    names = sorted({canonical(e['name']) for e in prts_catalog.entries()} - {''})
    entries = []
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for face in ('simhei.ttf', 'Deng.ttf', 'msyhbd.ttc'):
        try:
            font = ImageFont.truetype(str(fonts/face), 29)
        except OSError:
            continue
        for name in names:
            value = _render(name, font)
            if value is not None:
                entries.append((name, *value))
    if not entries:
        raise ValueError('没有可用的中文字体')
    labels, widths, profiles = zip(*entries)
    return np.asarray(labels), np.asarray(widths), np.stack(profiles)


@lru_cache(maxsize=1)
def _anchor():
    raw = np.fromfile(_ROOT/'stats.png', np.uint8)
    anchor = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if anchor is None:
        raise ValueError('缺少详情属性模板')
    return anchor


def preload():
    """Optional warm-up to avoid rendering the name dictionary at first sale."""
    _anchor()
    return len(set(_bank()[0]))


def _extract(rgb):
    # Restore the 1080p reference layout without resizing the full screen.
    h, w = rgb.shape[:2]
    panel = rgb[round(280*h/1080):round(520*h/1080), :round(320*w/1920)]
    panel = cv2.resize(panel, (320, 240), interpolation=cv2.INTER_LINEAR)
    block = cv2.cvtColor(panel[96:224, 12:74], cv2.COLOR_RGB2GRAY)
    corr = cv2.matchTemplate(block, _anchor(), cv2.TM_CCOEFF_NORMED)
    _, strength, _, (x, y) = cv2.minMaxLoc(corr)
    if strength < .78:
        return None
    # Align the name with the confirmed attack/defence label column.
    dx, dy = x-10, y-11
    band = panel[20+dy:65+dy, 15+dx:290+dx]
    white = band.min(axis=2)
    level = float(np.percentile(white[:, :41], 95))
    if level < 153:
        return None
    mask = white > np.clip(.68*level, 125, 174)
    cols = np.flatnonzero(mask.sum(axis=0) >= 2)
    if not len(cols) or not 2 <= cols[0] <= 23:
        return None
    group = np.split(cols, np.flatnonzero(np.diff(cols) > 14)+1)[0]
    x1, x2 = group[0], group[-1]+1
    if x2-x1 < 12 or x2 >= white.shape[1]-2:
        return None
    ys = np.flatnonzero(mask[:, x1:x2].sum(axis=1) >= 2)
    if not len(ys) or not 14 <= ys[-1]-ys[0]+1 <= 34:
        return None
    light = np.clip((white.astype(np.float32)-95)/140, 0, 1)
    return x2-x1, _profile(light[ys[0]:ys[-1]+1, x1:x2])


def inspect(rgb):
    """Read a 16:9 RGB client capture. An empty name never authorizes an action."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or rgb.shape[0] < 540
            or abs(rgb.shape[1]/rgb.shape[0]-16/9) > .025):
        return Result(reason='详情截图无效')
    try:
        observed = _extract(rgb)
        if observed is None:
            return Result(reason='未看到完整的左侧属性和姓名')
        width, vec = observed
        labels, widths, profiles = _bank()
        # OpenCV 4.x accepted a 1-D right operand here; OpenCV 5.x requires a
        # matrix.  A column vector works with both and is the shape we mean.
        scores = cv2.gemm(profiles, vec.reshape(-1, 1), 1, None, 0).ravel()
        # Full width prevents a shared prefix or suffix from authorizing a sale.
        scores[np.abs(widths-width) > np.maximum(6, widths*.16)] = -1.
        key = int(scores.argmax())
        name = str(labels[key])
        best = float(scores[key])
        other = float(scores[labels != name].max())
        if best < (.74 if len(name)==1 else .68) or best-other < .10:
            return Result(score=max(0., best), reason='姓名不清晰或与其他干员过于相近')
        return Result(name=name, score=best)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        return Result(reason='姓名核验失败，'+str(exc))


def verify(rgb, expected_name):
    expected = canonical(expected_name)
    return bool(expected and inspect(rgb).name == expected)
