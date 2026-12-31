"""在五格装备栏识别盟约之币。输入、输出坐标都相对于同一张 RGB 截图。"""
from pathlib import Path

import cv2
import numpy as np


def _detail(gray):
    # 先去压缩噪点，再抑制慢变化的光效。限幅可避免徽章的强边缘主导相关性。
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), .78)
    return np.clip(smooth - cv2.GaussianBlur(smooth, (11, 11), 2.5), -26, 26)


def _gold_at(rgb, x, y):
    # 验证真实下按点周围一小块，防止落到深色头发、徽章、鼠标或白色闪光上。
    patch = rgb[y-4:y+5, x-4:x+5]
    if patch.shape[:2] != (9, 9):
        return False
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    mask = (hue >= 10) & (hue <= 34) & (sat >= 45) & (val >= 115)
    return bool(mask[4, 4] and mask.mean() >= .75)


def _local_matches(gray, ref, detail, *, rim=False):
    # 1080p 的 56px 模板。左侧常被等级牌挡住，下半部常被干员头部挡住。
    # 同时保留上缘弧线、叶片接缝和右上叶片，避免仅按颜色判断。
    # 升阶条和帽子盖住中央时，只看仍露出的币沿弧线和压印。该小窗口
    # 仅允许约 4% 的标定误差，并要求两项相关系数各自过线。
    rect = (16, 0, 39, 14) if rim else (20, 9, 44, 29)
    min_edge, min_tone = (.76, .82) if rim else (.65, .55)
    for size in ((56, 54, 58) if rim else (56, 52, 60)):
        t = cv2.resize(ref, (size, size), interpolation=cv2.INTER_LINEAR)
        k = size / 56
        l, u, r, b = (round(v * k) for v in rect)
        piece = _detail(t)[u:b, l:r]
        if np.std(piece) < 2:
            continue
        heat = cv2.matchTemplate(detail, piece, cv2.TM_CCOEFF_NORMED)
        # 仅在有明显纹理匹配时复核灰度，不因遮挡降低全图匹配阈值。
        peaks = (heat >= min_edge) & (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8)))
        for y, x in zip(*np.nonzero(peaks)):
            crop = gray[y:y+b-u, x:x+r-l]
            tone = float(cv2.matchTemplate(crop, t[u:b, l:r], cv2.TM_CCOEFF_NORMED)[0, 0])
            if tone >= min_tone:
                score = .75 * float(heat[y, x]) + .25 * tone
                # 贴近上沿但不碰到头顶闪光或下方的升阶条。
                dx, dy = (27, 14) if rim else (32, 22)
                yield int(x) - l + round(dx*k), int(y) - u + round(dy*k), score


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
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    refs, custom = [], []
    for item in templates:
        arr = getattr(item, 'rgb', item)
        name = Path(getattr(item, 'path', '')).stem
        if arr.shape == (56, 56, 3) and name in ('coin_6', 'coin_7', 'coin_8'):
            refs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
        elif arr.shape == (52, 52, 3) and name in ('coin_1', 'coin_2', 'coin_3', 'coin_4', 'coin_5'):
            # 旧模板有的几乎全是干员头部。仅在没有干净模板时使用前三张。
            if name in ('coin_1', 'coin_2', 'coin_3'):
                custom.append((arr, True))
        else:
            custom.append((arr, False))

    if refs:
        ref = np.median(np.stack(refs), axis=0).astype(np.uint8)
        detail = _detail(gray)

    def candidates():
        if refs:
            yield from _local_matches(gray, ref, detail)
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
        if not _gold_at(strip, x, y):
            continue
        if slot not in best or score > best[slot][2]:
            best[slot] = (round(x / scale), round(y / scale), score)
    # 只有主检测没有得到可靠下按点的槽位才用币沿补充，不能覆盖已确认的起点。
    if refs and len(best) < 5:
        rim_ref = cv2.GaussianBlur(ref, (5, 5), .7) if w < 500 else ref
        rims = _local_matches(gray, rim_ref, detail, rim=True)
        for x, y, score in sorted(rims, key=lambda p: -p[2]):
            slot = x * 5 // 586
            if score < threshold or slot not in range(5) or slot in best:
                continue
            if abs(x - (slot+.5) * 586/5) > 23 or abs(y + 8 - gray.shape[0]/2) > 25:
                continue
            if _gold_at(strip, x, y):
                best[slot] = (round(x / scale), round(y / scale), score)
    return sorted(best.values(), key=lambda p: p[2], reverse=True)
