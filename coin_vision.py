"""在五格装备栏识别盟约之币。输入、输出坐标都相对于同一张 RGB 截图。"""
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np


def _detail(gray):
    # 先去压缩噪点，再抑制慢变化的光效。限幅可避免徽章的强边缘主导相关性。
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), .78)
    return np.clip(smooth - cv2.GaussianBlur(smooth, (11, 11), 2.5), -26, 26)


def _gold_centres(rgb):
    # 下按点本身必须为金色，且 9x9 邻域至少有 61 个金色像素。
    # 一次算出所有合法起点，只用于排除无效搜索区，不能据此认定有币或空格。
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (10,45,115), (34,255,255))
    count = cv2.boxFilter(mask, cv2.CV_16U, (9,9), normalize=False)
    mask[count < 61 * 255] = 0
    mask[:4] = mask[-4:] = 0
    mask[:, :4] = mask[:, -4:] = 0
    return mask


def _windows(gold, skip, rim=False):
    # 原有格心约束与金色下按点相交。每格只搜交集的包围盒。
    rx, ry = (23, 25) if rim else (33, 33)
    cy = gold.shape[0] / 2 - (8 if rim else 0)
    top, bottom = max(0, ceil(cy - ry)), floor(cy + ry) + 1
    for i in range(5):
        if i in skip:
            continue
        cx = (i + .5) * 586/5
        left, right = ceil(cx - rx), floor(cx + rx) + 1
        x, y, w, h = cv2.boundingRect(gold[top:bottom, left:right])
        if w:
            yield left+x, top+y, left+x+w, top+y+h


def _pieces(ref, rim=False):
    # 1080p 的 56px 模板。左侧常被等级牌挡住，下半部常被干员头部挡住。
    # 同时保留上缘弧线、叶片接缝和右上叶片，避免仅按颜色判断。
    # 升阶条和帽子盖住中央时，只看仍露出的币沿弧线和压印。该小窗口
    # 仅允许约 4% 的标定误差，并要求两项相关系数各自过线。
    rect = (16, 0, 39, 14) if rim else (20, 9, 44, 29)
    dx, dy = (27, 14) if rim else (32, 22)
    for size in ((56, 54, 58) if rim else (56, 52, 60)):
        t = cv2.resize(ref, (size, size), interpolation=cv2.INTER_LINEAR)
        k = size / 56
        l, u, r, b = (round(v * k) for v in rect)
        piece = _detail(t)[u:b, l:r]
        if np.std(piece) < 2:
            continue
        yield piece.copy(), t[u:b,l:r].copy(), round(dx*k)-l, round(dy*k)-u


@lru_cache(maxsize=8)
def _prepared(refs, small):
    # 按模板实际内容缓存，替换同名文件或原地修改模板后均会重新计算。
    ref = np.median(np.frombuffer(b''.join(refs), np.uint8).reshape(-1,56,56),
                    axis=0).astype(np.uint8)
    rim = cv2.GaussianBlur(ref, (5, 5), .7) if small else ref
    return tuple(_pieces(ref)), tuple(_pieces(rim, True))


_PEAK_KERNEL = np.ones((5,5), np.uint8)


def _local_matches(gray, detail, gold, pieces, windows, *, rim=False):
    min_edge, min_tone = (.76, .82) if rim else (.65, .55)
    for piece, tone_ref, dx, dy in pieces:
        h, w = piece.shape
        for left, top, right, bottom in windows:
            # 额外保留 2 像素邻域，避免裁剪边界产生新的 5x5 局部峰值。
            l, u = max(0,left-dx-2), max(0,top-dy-2)
            area = detail[u:bottom-dy+h+1, l:right-dx+w+1]
            if area.shape[0] < h or area.shape[1] < w:
                continue
            heat = cv2.matchTemplate(area, piece, cv2.TM_CCOEFF_NORMED)
            if heat.max() < min_edge:
                continue
            peaks = (heat >= min_edge) & (heat == cv2.dilate(heat, _PEAK_KERNEL))
            for j, i in zip(*np.nonzero(peaks)):
                x, y = int(i)+l, int(j)+u
                if not (left <= x+dx < right and top <= y+dy < bottom and gold[y+dy,x+dx]):
                    continue
                crop = gray[y:y+h, x:x+w]
                tone = float(cv2.matchTemplate(crop, tone_ref, cv2.TM_CCOEFF_NORMED)[0, 0])
                if tone >= min_tone:
                    yield x+dx, y+dy, .75 * float(heat[j, i]) + .25 * tone


def _custom_matches(gray, rgb, scale):
    # 用户自截模板的构图不固定，保留整图匹配，不套用内置图的局部裁剪。
    h, w = rgb.shape[:2]
    tw, th = round(w * scale), round(h * scale)
    if not (12 <= tw <= min(gray.shape[1], 112) and 12 <= th <= gray.shape[0]):
        return
    t = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (tw, th))
    if np.std(t) < 3:
        return
    heat = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
    for _ in range(5):
        _, score, _, (x, y) = cv2.minMaxLoc(heat)
        if score < .70:
            break
        yield x + tw // 2, y + th // 2, score
        heat[max(0, y-24):y+25, max(0, x-24):x+25] = -1


def locate(rgb, templates, threshold=.70):
    """返回按置信度降序的 (拖动起点 x, y, 分数)，每格至多一枚。"""
    if rgb is None or not templates or rgb.ndim != 3 or rgb.shape[2] != 3:
        return []
    h, w = rgb.shape[:2]
    if w < 146 or not 2.5 <= w / max(1, h) <= 9:
        return []
    scale = 586 / w
    strip = cv2.resize(rgb, (586, round(h * scale))) if w != 586 else rgb
    gold = _gold_centres(strip)
    windows = tuple(_windows(gold, ()))
    if not windows:
        return []
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    refs, custom = [], []
    for item in templates:
        arr = getattr(item, 'rgb', item)
        name = Path(getattr(item, 'path', '')).stem
        if arr.shape == (56, 56, 3) and name in ('coin_6', 'coin_7', 'coin_8'):
            refs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).tobytes())
        elif arr.shape == (52, 52, 3) and name in ('coin_1', 'coin_2', 'coin_3', 'coin_4', 'coin_5'):
            # 旧模板有的几乎全是干员头部。仅在没有干净模板时使用前三张。
            if name in ('coin_1', 'coin_2', 'coin_3'):
                custom.append((arr, True))
        else:
            custom.append((arr, False))

    if refs:
        main, rim = _prepared(tuple(refs), w < 500)
        detail = _detail(gray)

    def candidates():
        if refs:
            yield from _local_matches(gray, detail, gold, main, windows)
        for arr, legacy in custom:
            if not (legacy and refs):
                yield from _custom_matches(gray, arr, scale)

    best = {}
    for x, y, score in candidates():
        slot = x * 5 // 586
        if score < threshold or slot not in range(5):
            continue
        if abs(x - (slot+.5) * 586/5) > 33 or abs(y - gray.shape[0]/2) > 33:
            continue
        if not gold[y, x]:
            continue
        if slot not in best or score > best[slot][2]:
            best[slot] = (round(x / scale), round(y / scale), score)
    # 只有主检测没有得到可靠下按点的槽位才用币沿补充，不能覆盖已确认的起点。
    if refs and len(best) < 5:
        rims = _local_matches(gray, detail, gold, rim, tuple(_windows(gold, best, True)), rim=True)
        for x, y, score in sorted(rims, key=lambda p: -p[2]):
            slot = x * 5 // 586
            if score < threshold or slot not in range(5) or slot in best:
                continue
            if abs(x - (slot+.5) * 586/5) > 23 or abs(y + 8 - gray.shape[0]/2) > 25:
                continue
            best[slot] = (round(x / scale), round(y / scale), score)
    return sorted(best.values(), key=lambda p: p[2], reverse=True)
