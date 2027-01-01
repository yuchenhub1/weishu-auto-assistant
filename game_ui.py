"""Game UI scale from the spacing of the five gaps between six shop cards.

The game board keeps its own coordinates. Only preset text searches use the
scale, and their results are mapped back to the original screenshot.
"""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic

import cv2
import numpy as np

MODES = {'auto':'自动检测', '90':'固定 90%', '100':'固定 100%', 'off':'关闭适配'}
# Context is scoped to one engine run or one read-only preview worker.
active = ContextVar('game_ui', default=None)


@dataclass(frozen=True)
class Evidence:
    percent: int | None
    scores: dict
    left: int
    pitch: float
    width: int

    def matches(self, box):
        if self.percent is None or not box:
            return False
        x, y, w, h = box
        return abs(x-self.left) < self.pitch*.17 and abs(w-6*self.pitch) < self.pitch*.20


def detect(rgb, *, strip=False, resampled=False):
    h, w = rgb.shape[:2]
    empty = Evidence(None, {90:0.,100:0.}, 0, 0., w)
    if strip:
        # A strip alone has no resolution metadata. Assume the 1080p reference.
        if not (1120 <= w <= 1600 and 200 <= h <= 355):
            return empty
        factor = 1.
        starts = np.arange(-25, 27)
    else:
        if h < 360 or abs(w/h-16/9) > .025:
            return empty
        factor = w/1920
        starts = np.arange(145, 449)
    top = max(0,h-round(220*factor))
    native = band = rgb[top:h-round(48*factor)]
    if not strip and w != 1920:
        band = cv2.resize(band,(1920,172),interpolation=cv2.INTER_LINEAR)
    fit = _fit_gaps(band,starts)
    if not fit:
        return empty
    scores, origins, _, curves = fit
    pct = max(scores,key=scores.get)
    margin = abs(scores[90]-scores[100])
    if scores[pct] >= .64 and margin >= .17:
        return Evidence(pct,scores,round(origins[pct]*factor),218.6*pct/90*factor,w)

    # A client rescaled to its calibration can spread an edge over two pixels.
    # Only retry on an otherwise ordinary shop at its resting position. Require
    # all ten edges in both phases and agreement with the original weak fit.
    if (resampled and not strip and .38 <= scores[pct] < .64 and margin >= .17
            and abs(origins[pct] - (363 if pct == 90 else 203)) <= 4):
        rival = 190 - pct
        votes = []
        for phase in (0,1):
            dual,left,weakest,_ = _fit_gaps(band[:,phase::2],np.arange(72,225),.5,1)
            if (dual[pct] < .85 or dual[rival] > .45 or weakest[pct] < .60
                    or abs(2*left[pct]+phase-origins[pct]) > 5):
                break
            votes.append(dual)
        else:
            confirmed = {pct:min(v[pct] for v in votes), rival:max(v[rival] for v in votes)}
            return Evidence(pct,confirmed,round(origins[pct]*factor),218.6*pct/90*factor,w)

    # 放大 720p 会摊薄窄边的对比度。仅在弱信号时回到原像素，保留原有
    # 检出结果和强信号冲突的拒绝结果。新判断须五道卡缝两侧都清晰。
    if not strip and (w,h)==(1280,720) and .25<=scores[pct]<.64 and margin>=.08:
        positions = np.arange(round(145*factor),round(449*factor))
        raw, left, weakest, _ = _fit_gaps(native,positions,factor,1)
        other = 100 if pct==90 else 90
        # 四道明显卡缝可能让起点并列。检查同一位置在放大图也接近最佳值。
        near = np.abs(starts*factor-left[pct]) <= 3
        if (raw[pct]>=.68 and raw[other]<.55 and raw[pct]-raw[other]>=.25
                and weakest[pct]>=.50 and np.max(curves[pct][near])>=scores[pct]-.02):
            return Evidence(pct,raw,int(left[pct]),218.6*pct/90*factor,w)
    return Evidence(None,scores,0,0.,w)


def _fit_gaps(band, starts, scale=1., radius=3):
    # Both edges of a gap must extend vertically through most of the image.
    # Equivalent to max(abs(channel delta)) > 18, without a per-pixel RGB reduction.
    diff = cv2.absdiff(band[:,1:],band[:,:-1])
    flat = cv2.inRange(diff,(0,0,0),(18,18,18))
    edges = np.r_[0.,np.mean(flat == 0,axis=0)]
    edges = cv2.dilate(edges.reshape(1,-1),np.ones((1,2*radius+1),np.uint8))[0]
    scores, origins, weakest, curves = {}, {}, {}, {}
    for pct in (90,100):
        pitch = 218.6*pct/90*scale
        right = starts[:,None] + np.rint(pitch*np.arange(1,6)).astype(int)
        left = right - round(11*pct/90*scale)
        valid = (left[:,0] > 1) & (right[:,-1] < len(edges)-1)
        pairs = np.minimum(edges[left[valid]],edges[right[valid]])
        if not len(pairs):
            return None
        values = np.mean(pairs,axis=1)
        best = int(np.argmax(values))
        scores[pct] = float(values[best])
        origins[pct] = starts[valid][best]
        weakest[pct] = float(pairs[best].min())
        curves[pct] = values
    return scores,origins,weakest,curves


def profile(mode, evidence):
    if mode == 'off':
        return None
    pct = evidence.percent if mode == 'auto' else int(mode)
    return (pct,evidence.width) if pct else None


def align(shot, setting):
    if not setting:
        return shot, 1.
    pct, width = setting
    ratio = 1920/width * 90/pct
    if abs(ratio-1.) < .001:
        return shot, 1.
    return cv2.resize(shot,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_LINEAR),ratio


def cards_sliding(rgb, evidence, anchor=None, *, alias_only=False):
    """Veto a moving shop. Never use its inferred origin for input."""
    if evidence.percent != 90:
        return False
    h,w = rgb.shape[:2]
    if w != evidence.width or h < 360 or abs(w/h-16/9) > .025:
        return False
    # A clipped last card lets the gap after the LEVEL panel win the fit.
    # The preview already handles unambiguous motion while retaining its labels.
    scale = w/1920
    alias = evidence.left < 363*scale - .17*evidence.pitch
    if alias_only and not alias:
        return False
    x = round((evidence.left + (evidence.pitch if alias else 0)) / scale)
    dx = x - 363
    if not (5 <= dx <= 34 or .5*218.6 <= dx <= .83*218.6):
        return False
    if anchor is None:
        # At startup the active profile may still be unset. Allow the existing
        # expanded freeze search for this measurement only.
        import coin_probe
        token = active.set((90,w))
        try:
            anchor = coin_probe.freeze_match(rgb)
        finally:
            active.reset(token)
    score,freeze = anchor
    if score < .78 or not freeze:
        return False
    left,top,right,_ = freeze
    if abs(left/scale-1508)>2 or abs((right-left)/scale-187)>3:
        return False
    dy = round(top*1080/h)-704
    # Opening: the freeze control rises as cards travel left. Closing: the
    # last card is already half hidden while the control stays at rest.
    if not (3<=dy<=20 and abs(dx-1.5*dy)<=4 or dx>=.5*218.6 and abs(dy)<=2):
        return False

    def patch(l,t,r,b):
        crop=rgb[round(t*h/1080):round(b*h/1080),round(l*scale):round(r*scale)]
        return cv2.resize(crop,(r-l,b-t))

    # Require independent evidence of the stationary cyan side panel and
    # the four bright borders around the dark level badge moving with the row.
    r,g,b=cv2.split(patch(1667,870,1684,1010))
    cyan=cv2.subtract(cv2.min(g,b),r).mean(axis=0)
    if cyan.max()-cyan[:4].mean() < 20:
        return False
    badge=cv2.cvtColor(patch(x-150,864,x-22,973),cv2.COLOR_RGB2GRAY)
    vertical=badge[13:-14].mean(axis=0)
    horizontal=badge[:,14:-14].mean(axis=1)
    return all(edge[:12].max()-edge[13:17].mean() >= 18
               for edge in (vertical,vertical[::-1],horizontal,horizontal[::-1]))


def resolve(rgb, mode, box, *, resampled=False):
    # Fixed UI scale does not turn a strip or a partial client into a full frame.
    h,w = rgb.shape[:2]
    if h < 360 or abs(w/h-16/9) > .025:
        return None
    evidence = detect(rgb,resampled=resampled)
    setting = profile(mode,evidence)
    if setting is None:
        return None
    if cards_rising(rgb,setting[0]):
        return None  # The startup loop already bounds retries for an unclear row.
    if evidence.percent and evidence.percent != setting[0]:
        raise RuntimeError(f'卡间距符合 {evidence.percent}% UI，与固定值不同。请先截图测试。')
    if cards_sliding(rgb,evidence):
        return None
    if evidence.percent and not evidence.matches(box):
        raise RuntimeError(f'检测到 {evidence.percent}% UI，六卡边界与商店框不符，请重新标定商店六格。')
    return setting


def _gap_columns(ev):
    """Small windows around the ten previously confirmed vertical edges."""
    right = ev.left + ev.pitch*np.arange(1,6)
    left = right - 11*ev.pitch/218.6
    radius = max(2,round(4*ev.width/1920))
    centers = np.rint(np.r_[left,right]).astype(int)
    columns = centers[:,None] + np.arange(-radius-1,radius+1)
    return columns.clip(0,ev.width-1).ravel()


def _gap_count(band):
    diff = cv2.absdiff(band[:,1:],band[:,:-1])
    edges = np.r_[0.,np.mean(cv2.inRange(diff,(0,0,0),(18,18,18)) == 0,axis=0)]
    # Drop the difference across the boundary between two sample windows.
    peaks = edges.reshape(10,-1)[:,1:].max(axis=1)
    return np.count_nonzero(np.minimum(peaks[:5],peaks[5:]) >= .5)


def _gaps_present(rgb, columns):
    # Around 1700 pixels at 1080p. This can only request early revalidation,
    # never confirm another scale or override a full-frame detection.
    h,w = rgb.shape[:2]
    scale = w/1920
    band = rgb[h-round(215*scale):h-round(52*scale):max(1,round(10*scale)),columns]
    return _gap_count(band) >= 3


@lru_cache(maxsize=16)
def _row_columns(width):
    return _gap_columns(Evidence(90, {}, 0, width/6, round(width*1920/1312)))


def cards_rising(rgb, percent):
    """Veto only. Never use a partial row or the level panel to infer a new origin."""
    if percent!=90:
        return False
    h,w = rgb.shape[:2]
    if h>=360 and abs(w/h-16/9)<=.025:
        # Inspect the normal 90% board independently of the disputed fit.
        rgb = rgb[round(800*h/1080):round(1079*h/1080),round(362*w/1920):round(1674*w/1920)]
        h,w = rgb.shape[:2]
    if h<60 or not 3.9<=w/h<=6.4:
        return False
    cols = _row_columns(w)
    # Vertical gaps below the moving header, none near the stationary top.
    if _gap_count(rgb[round(.08*h):round(.16*h):max(1,round(h/140)),cols]):
        return False
    if _gap_count(rgb[round(.42*h):round(.82*h):max(1,round(h/60)),cols])<3:
        return False
    # A shared horizontal edge must also be visible well below its normal height.
    band = rgb[round(.12*h):round(.60*h),::max(1,round(w/150))]
    diff = cv2.absdiff(band[1:],band[:-1])
    return bool(np.any(np.mean(cv2.inRange(diff,(0,0,0),(10,10,10))==0,axis=1)>=.65))


def purchase_rising(shot):
    setting = active.get()
    return bool(setting and cards_rising(shot,setting[0]))


def _raised_refresh_key(rgb, freeze):
    """The 100% freeze anchor and the exposed keycap below Refresh must agree."""
    h,w = rgb.shape[:2]
    l,t,r,_ = freeze
    if (abs(l*1920/w-1462) > 3 or abs(t*1080/h-662) > 3
            or abs((r-l)*1920/w-208) > 3):
        return False
    # The game shows a white shortcut on a dark keycap. Its left and bottom
    # rims stay visible even if the yellow button above it is hidden. Inspect
    # only the left part of the lower rim to tolerate a cursor on the right.
    patch = rgb[round(725*h/1080):round(762*h/1080),round(1756*w/1920):round(1803*w/1920)]
    key = cv2.resize(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),(47,37))
    inside = key[5:26,12:21].mean()
    return bool(inside < 100 and key[5:26,:10].mean(axis=0).max() > inside+50
                and key[28:35,12:21].mean(axis=1).max() > inside+45
                and 60 <= np.count_nonzero(key[4:24,24:40] > 145) <= 240)


def refresh_outside_search(rgb, point):
    """Veto only. A hidden refresh button cannot validate the adjacent freeze key."""
    import regions
    h,w = rgb.shape[:2]
    x,y = point
    l,t,r,b = regions.scale_rect(regions.REFERENCE[3],w,h)
    # Same generous search bounds as locate_button, including 100% HUD shifts.
    if not (l-round(.032*w) <= x < min(w,r+round(.032*w))
            and t-round(.05*h) <= y < min(h,b+round(.05*h))):
        return True
    # A visible freeze key can still rule out a point on that key or too far
    # below it. Never infer the exact refresh rectangle from the other HUD.
    if x >= round(1740*w/1920) and y < round(725*h/1080):
        return False
    import coin_probe
    score,freeze = coin_probe.freeze_match(rgb)
    if score < .78 or not freeze:
        return False
    _,top,right,bottom = freeze
    return (x < right or y > bottom + (bottom-top)/2
            or (y >= round(725*h/1080) and _raised_refresh_key(rgb,freeze)))


class ScaleGuard:
    """One per run. Inspect only stable, full client frames accepted by shop recovery."""
    def __init__(self, mode, *, refresh_point=None):
        self.mode = mode
        self._refresh_point = refresh_point
        self._bad_button = None
        self._button_holds = 0
        self._next = 0.
        self._candidate = None
        self._held = False
        self._unclear = 0
        self._columns = None

    def interrupt(self, *, force=False):
        """Do not join observations across a transition or foreground loss."""
        self._candidate = None
        self._bad_button = None
        if force or self._held:
            self._next = 0.

    def _wait_for_row(self):
        self.interrupt(force=True)
        self._held = True
        self._unclear += 1
        if self._unclear >= 12:
            raise RuntimeError('连续无法确认六卡已停稳，请检查是否有遮挡或画面卡住。')
        return False

    def ready(self, rgb, box, *, now=None):
        if self.mode == 'off':
            return True
        now = monotonic() if now is None else now
        if not self._row_ready(rgb, box, now):
            self._bad_button = None
            return False
        if self._refresh_point is None:
            return True
        # The refresh HUD can shift independently even if all card gaps still
        # match the cached profile. Never infer this button from card spacing.
        import regions
        button = regions.locate_button(rgb, regions.REFERENCE[3])
        if button:
            x,y = self._refresh_point
            l,t,r,b = button
            if l <= x < r and t <= y < b:
                self._bad_button = None
                self._button_holds = 0
                return True
            prior = self._bad_button
            if (prior and all(abs(a-c) <= .004*rgb.shape[1] for a,c in zip(prior[0],button))
                    and 0 <= now-prior[1] <= 1.):
                if now-prior[1] >= .05:
                    raise RuntimeError('连续确认刷新标定点在按钮外，请重新校正五区。')
                return False
            self._bad_button = button,now
        else:
            # Missing pixels alone do not establish a conflict. A prior
            # contradiction must be cleared by seeing a valid button again.
            self._bad_button = None
            if not self._button_holds and not refresh_outside_search(rgb,self._refresh_point):
                return True
        self._button_holds += 1
        if self._button_holds >= 12:
            raise RuntimeError('无法确认刷新标定点位于按钮内，请检查遮挡并重新校正五区。')
        return False

    def _row_ready(self, rgb, box, now):
        setting = active.get()
        if not setting or rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            self.interrupt(force=True)
            return False
        h,w = rgb.shape[:2]
        if w != setting[1] or h < 360 or abs(w/h-16/9) > .025:
            self.interrupt(force=True)
            return False
        # Three lower gaps alone can satisfy the cached fast path during a deal.
        # A partial row cannot confirm a profile or clear a previous conflict.
        if cards_rising(rgb,setting[0]):
            return self._wait_for_row()
        if now < self._next:
            if self._held:
                return False
            # Missing edges cannot authorise the next frame without a fit.
            if self._columns is not None and _gaps_present(rgb,self._columns):
                return True
        evidence = detect(rgb)
        pct = evidence.percent
        if pct is None:
            # Missing edges are not a change. A pending contradiction still blocks
            # every operation until a fresh, unambiguous frame clears it.
            self._candidate = None
            self._columns = None
            self._next = now + .05 if self._held else 0.
            if self._held:
                self._unclear += 1
                if self._unclear >= 12:
                    raise RuntimeError('游戏 UI 变化后无法确认六卡边界。请重新截图检查商店标定。')
            return not self._held
        fixed_conflict = self.mode != 'auto' and int(self.mode) != pct
        if not fixed_conflict and cards_sliding(rgb,evidence):
            return self._wait_for_row()
        self._unclear = 0
        aligned = evidence.matches(box)
        if pct == setting[0] and aligned and not fixed_conflict:
            self._columns = _gap_columns(evidence)
            self._candidate = None
            self._held = False
            self._next = now + .8
            return True

        self._held = True
        self._next = now + .05
        prior = self._candidate
        self._candidate = (pct,evidence.left,aligned,now)
        if (prior is None or prior[0] != pct or prior[2] != aligned
                or abs(prior[1]-evidence.left) > .06*evidence.pitch
                or not .05 <= now-prior[3] <= 1.):
            return False
        if fixed_conflict:
            raise RuntimeError(f'连续检测到 {pct}% UI，与固定 {self.mode}% 不同。请检查游戏设置。')
        if not aligned:
            raise RuntimeError(f'连续检测到 {pct}% UI，六卡边界与商店框不符，请重新标定商店六格。')
        # Only adapt template scale. Do not write the user's calibrated boxes.
        active.set((pct,w))
        self._columns = _gap_columns(evidence)
        self._candidate = None
        self._held = False
        self._next = now + .8
        return False  # Discard the frame prepared under the previous profile.

