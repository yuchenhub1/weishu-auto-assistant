"""晋升奖励的备战区识别。坐标以 1920×1080 客户区为参考，独立于桌面位置。"""
from __future__ import annotations

from dataclasses import dataclass, field
from front_library import Match
import cv2
import numpy as np


# 只读取备战区横条。等阶标可能略超出用户框选的干员本体区域。
LEFT, TOP, WIDTH, HEIGHT = 280, 579, 1218, 180
BADGES = tuple(round(313 + i * 121.25) for i in range(10))
DEFAULT_BOXES = tuple((x-22, TOP, 121, HEIGHT) for x in BADGES)


def validate_boxes(boxes):
    if len(boxes) != 10:
        raise ValueError("请保留从左到右 10 个格位，空位也要框选。")
    prev = None
    for x, y, w, h in boxes:
        if not (60 <= w <= 185 and 95 <= h <= 240 and x >= 0 and x+w <= 1920
                and y >= 440 and y+h <= 834):
            raise ValueError("框选范围应含左上角等阶标到干员脚底，每框只放一格。")
        if prev:
            px, py, pw, ph = prev
            if not (70 <= x+w/2-px-pw/2 <= 180 and abs(y+h/2-py-ph/2) <= 45
                    and x >= px+pw*.65):
                raise ValueError("请将 10 个格位从左到右排成一行，避免重叠或间距过大。")
        prev = (x,y,w,h)


@dataclass(frozen=True)
class Layout:
    origin: tuple[int, int]
    size: tuple[int, int]
    boxes: tuple = ()

    def point(self, x, y):
        return (self.origin[0] + round(x * self.size[0] / 1920),
                self.origin[1] + round(y * self.size[1] / 1080))

    def bounds(self):
        if self.boxes:
            x, y = self.point(min(b[0] for b in self.boxes), min(b[1] for b in self.boxes))
            r, b = self.point(max(b[0]+b[2] for b in self.boxes), max(b[1]+b[3] for b in self.boxes))
            return x, y, r-x, b-y
        x, y = self.point(LEFT, TOP)
        right, bottom = self.point(LEFT + WIDTH, TOP + HEIGHT)
        return x, y, right - x, bottom - y

    def target(self, index):
        # 以胸腹交界处为中心，避开上沿装备栏及脚底。
        if self.boxes:
            x,y,w,h = self.boxes[index]
            return self.point(x+w/2, y+.56*h)
        return self.point(BADGES[index] + 39, 680)

    def sale_center(self, sx, sy):
        # A template may only cover the face. Require a unique slot before snapping.
        slots = []
        for i, (x,y,w,h) in enumerate(self.boxes or DEFAULT_BOXES):
            left, top = self.point(x,y)
            right, bottom = self.point(x+w,y+h)
            if left <= sx < right and top <= sy < bottom:
                slots.append(i)
        if len(slots) != 1:
            raise RuntimeError("出售目标未落在唯一的备战格内，已停止。请检查格位和本体模板。")
        return self.target(slots[0])

    def capture(self, backend):
        bounds = self.bounds()
        rgb = backend.grab(bounds)
        if not self.boxes:
            return inspect(rgb)
        # 把每个修正框单独映射回识别坐标。截图和点击使用同一套变换。
        row = np.zeros((HEIGHT, WIDTH+8, 3), np.uint8)
        ox, oy = bounds[:2]
        for i, (x,y,w,h) in enumerate(self.boxes):
            l,t = self.point(x,y)
            r,b = self.point(x+w,y+h)
            tile = rgb[t-oy:b-oy,l-ox:r-ox]
            dst = DEFAULT_BOXES[i][0] - LEFT
            row[:, dst:dst+121] = cv2.resize(tile, (121,HEIGHT), interpolation=cv2.INTER_AREA)
        return inspect(row[:, :WIDTH])

    def fits(self, bench):
        if not bench or abs(self.size[0] / max(1, self.size[1]) - 16 / 9) > .025:
            return False
        x, y, w, h = bench
        return all(x <= sx < x+w and y <= sy < y+h
                   for sx, sy in map(self.target, range(10)))


@dataclass
class Snapshot:
    occupied: frozenset[int]
    empty: frozenset[int]
    bodies: list[np.ndarray]
    badges: list[np.ndarray]
    gray: np.ndarray
    hits: dict[int, Match] = field(default_factory=dict)
    weak_badges: set[int] = field(default_factory=set)
    textured: set[int] = field(default_factory=set)

    rgb: np.ndarray | None = None

    def recognize(self, library, previous=None, stopped=None):
        """补认等阶标被挡或较暗的本体。稳定的旧格可沿用身份，新增格始终独立匹配。"""
        if library is None:
            return self
        for i in sorted(self.textured):
            if stopped and stopped():
                return self
            if (previous and i in previous.hits and i in self.occupied
                    and appearance(previous, self, i, .84, .73)):
                self.hits[i] = previous.hits[i]
                continue
            x = DEFAULT_BOXES[i][0]-LEFT
            hit = library.match(self.gray[:, x:x+121])
            if hit and (i in self.occupied or hit.votes >= 9):
                self.hits[i] = hit
                self.occupied = self.occupied | {i}
                self.empty = self.empty - {i}
        return self

    def identities(self):
        return '、'.join(f'{i+1}格 {m.label}' for i,m in sorted(self.hits.items()))

    def describe(self):
        return ''.join('●' if i in self.occupied else '○' if i in self.empty
                       else '?' for i in range(10))


def inspect(rgb: np.ndarray) -> Snapshot:
    """等阶标与干员躯干必须同时存在，模糊/遮挡的格子不作为候选空位。"""
    rgb = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 三选一有时会压暗备战区，恢复亮度后再使用相同的判定阈值。
    light = float(np.percentile(gray[::4, ::4], 95))
    if 85 <= light <= 180:
        gray = cv2.convertScaleAbs(gray, alpha=210 / light)
    occupied, empty, bodies, badges = set(), set(), [], []
    textured, weak_badges = set(), set()
    # One vectorized call preserves the same per-slot percentile interpolation.
    tiles = np.stack([gray[14:44,x-LEFT-14:x-LEFT+14] for x in BADGES])
    low,high = np.percentile(tiles, (10,93), axis=(1,2))
    for i, x in enumerate(BADGES):
        x -= LEFT
        badge = gray[14:44, x-14:x+14]
        body = gray[58:159, x+11:x+66]
        # 暗底、亮色罗马数字，以及本体的轮廓细节。沿横向求差以过滤木板横纹。
        dark = np.mean(badge < 94)
        contrast = high[i] - low[i]
        texture = np.mean(cv2.absdiff(body[:, 1:], body[:, :-1]) > 18)
        if texture > .046:
            textured.add(i)
        if dark > .34 and contrast > 36:
            weak_badges.add(i)
        if dark > .49 and contrast > 48 and texture > .055:
            occupied.add(i)
        elif dark < .28 and texture < .046:
            empty.add(i)
        bodies.append(cv2.GaussianBlur(body, (7, 7), 1.8))
        badges.append(cv2.GaussianBlur(badge, (3, 3), .8))
    return Snapshot(frozenset(occupied), frozenset(empty), bodies, badges, gray,
                    weak_badges=weak_badges, textured=textured, rgb=rgb)


def appearance(a,b,i,badge_limit=.75,body_limit=.55):
    badge = cv2.matchTemplate(b.badges[i], a.badges[i][3:-3, 3:-3],
                              cv2.TM_CCOEFF_NORMED)
    body = cv2.matchTemplate(b.bodies[i], a.bodies[i][12:-12, 8:-8],
                             cv2.TM_CCOEFF_NORMED)
    return badge.max() >= badge_limit and body.max() >= body_limit


def same_units(a: Snapshot, b: Snapshot) -> bool:
    """检查原有等阶标和本体。允许待机时小幅上下左右移动。"""
    for i in a.occupied:
        if i in a.hits and i in b.hits:
            if a.hits[i].id != b.hits[i].id:
                return False
            continue
        if not appearance(a,b,i) and not partial_match(a,b,i):
            return False
    return True


def added(before: Snapshot, after: Snapshot) -> int | None:
    """只接受唯一新增、无消失、原有干员未换位的情况。"""
    new = after.occupied - before.occupied
    if len(new) != 1 or not before.occupied <= after.occupied:
        return None
    i = next(iter(new))
    if (i not in before.empty or not same_units(before, after)
            or not unresolved_static(before,after)):
        return None
    # 新干员已匹配到正面模型时，其他空位仅有光效变化不会否决。
    # 第二格也出现本体纹理或疑似等阶标时仍拒绝出售。
    uncertain = before.empty - {i} - after.empty
    if uncertain and (i not in after.hits or uncertain & (after.weak_badges | after.textured)):
        return None
    if np.mean(cv2.absdiff(before.bodies[i], after.bodies[i]) > 28) < .23:
        return None
    return i


def restored(before: Snapshot, current: Snapshot, index: int) -> bool:
    return (index in current.empty and before.occupied == current.occupied
            and same_units(before, current))


def recognisable_baseline(first: Snapshot, before: Snapshot) -> bool:
    if first.occupied != before.occupied or not same_units(first,before):
        return False
    if not (first.empty & before.empty):
        return False
    # 精锐可能已在场上。整排空位时仍能领奖，但拒绝黑屏及无纹理的遮罩。
    return bool(before.occupied) or (len(first.empty & before.empty)==10
            and np.std(first.gray)>12 and np.std(before.gray)>12)


def selection_changed(check: Snapshot, selected: Snapshot) -> bool:
    """详情页会平移/放大取景。拒绝黑屏、静止画面及仍保持原布局的待机动画。"""
    if np.std(selected.gray) < 15 or np.mean(cv2.absdiff(check.gray, selected.gray) > 32) < .12:
        return False
    return not (check.occupied <= selected.occupied and same_units(check, selected))


def partial_match(a,b,i):
    """Only for a previously occupied slot. Require two distinct body patches at
    the same offset. A stationary badge or the floor alone cannot anchor a unit.
    """
    if i not in b.occupied or i not in a.occupied:
        return False
    source=a.bodies[i]
    target=b.bodies[i]
    votes=np.zeros((17,13),np.uint8)
    for y in (8,35,62):
        patch=source[y:y+26,6:49]
        if np.std(patch)<17:
            continue
        sim=cv2.matchTemplate(target[y-8:y+34],patch,cv2.TM_CCOEFF_NORMED)
        votes+=np.uint8(sim>.82)
    return bool(votes.max()>=2)

def unresolved_static(a,b):
    """Allow one persistently ambiguous background slot only if its whole
    image stays stationary. It is never itself eligible for a sale."""
    unknown=set(range(10))-a.occupied-a.empty
    if len(unknown)>1:
        return False
    for i in unknown:
        if i in b.occupied or i in a.weak_badges or i in b.weak_badges:
            return False
        x=DEFAULT_BOXES[i][0]-LEFT
        delta=cv2.absdiff(a.gray[:,x:x+121],b.gray[:,x:x+121])
        if np.mean(delta>23)>.04 or np.mean(delta)>10:
            return False
    return True
