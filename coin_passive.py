"""被动复核装备栏。输入仅限截图与可中断等待，不跨越任何拖动。"""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

import coin_decision
import coin_vision


@dataclass(frozen=True)
class Result:
    points: list  # 当前连续两帧均可定位，坐标相对于装备栏
    empty: frozenset  # 两次均看到清晰地面，格号从 0 开始
    uncertain: frozenset  # 未能确认，不得据此记为已消耗
    early: bool = False  # 提前得到的候选还需在拿取前整窗图上独立确认


def _static_badge(first, previous, blue):
    """Three frames with the same narrow blue marker at the left edge."""
    if first is None or previous is None:
        return False
    h,w = blue.shape
    x,y,bw,bh = cv2.boundingRect(blue)
    if x+bw > w//3 or bh < h//3:
        return False
    for other in (first,previous):
        hsv = cv2.cvtColor(other,cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv,(79,35,0),(116,255,255))
        if cv2.countNonZero(mask[:,w//3:]):
            return False
        if cv2.countNonZero(cv2.bitwise_xor(mask,blue)) > .10*cv2.countNonZero(blue):
            return False
    return True


def _interference(a, b, step, older=None):
    """Distinguish active effects over the coin from a persistent static cover."""
    if a is None or b is None:
        return False
    a, b = a[7:43,12:48], b[7:43,12:48]
    delta = cv2.absdiff(a,b)
    if np.count_nonzero(delta>32) > .075*b.size:
        return True
    # A stationary cursor or badge alone should not block every purchase.
    if step > 1 and delta.mean() < .5:
        return False
    hsv = cv2.cvtColor(b,cv2.COLOR_RGB2HSV)
    pixels = b.shape[0]*b.shape[1]
    if (cv2.countNonZero(cv2.inRange(hsv,(0,0,237),(179,94,255))) > .025*pixels
            or cv2.countNonZero(cv2.inRange(hsv,(10,86,235),(33,255,255))) > .12*pixels):
        return True
    blue = cv2.inRange(hsv,(79,35,0),(116,255,255))
    if cv2.countNonZero(blue) <= .03*pixels:
        return False
    if older is None:
        return True
    # Only a fixed side marker may shorten the observation. A moving centre
    # or a bright burst still needs time to settle. The slot stays unknown.
    first = older[7:43,12:48]
    if cv2.absdiff(first,b).mean() > 4 or delta.mean() > 4:
        return True
    return not _static_badge(first,a,blue)


def _pair(first, second, width, initial, cleared):
    """Only the latest pair can supply a point. Never reuse an older coordinate."""
    decisions = coin_decision.compare(first,second,width)
    empty = frozenset(i for i,d in enumerate(decisions) if d.status=='empty')
    # If another slot is still changing, remember this positive evidence of
    # bare floor. A later arrival here needs an independent scan.
    cleared.update(empty)
    uncertain = set()
    points = []
    for i,((_,p,_),(_,q,_)) in enumerate(zip(first,second)):
        if i in empty:
            continue
        if p is None and q is None:
            uncertain.add(i)
            continue
        if p is None or q is None or hypot(p[0]-q[0],p[1]-q[1]) > max(6,width*.024):
            return None
        # A pair first seen during an animation must include a strong reading.
        if i in cleared or (i not in initial and max(p[2],q[2]) < .81):
            uncertain.add(i)
            continue
        points.append(q)
    points.sort(key=lambda p:-p[2])
    return Result(points,empty,frozenset(uncertain))


def _valid(frame):
    return (isinstance(frame,np.ndarray) and frame.dtype==np.uint8
            and frame.ndim==3 and frame.shape[2]==3 and frame.shape[1]>=146
            and 2.5 <= frame.shape[1]/max(1,frame.shape[0]) <= 9)


def _strong_strip(readings, width, height):
    # The spend path needs actual coins. Never accelerate a negative decision,
    # a covered cell or the shifted strip seen as a previous drag zooms out.
    visible = False
    for i,(patch,hit,reason) in enumerate(readings):
        if patch is None:
            return False
        if hit is None:
            if reason:
                return False
            continue
        x,y,score = hit
        if (score < .81 or abs(x-(i+.5)*width/5) > .018*width
                or abs(y-height/2) > .022*width):
            return False
        visible = True
    return visible


def _steady_pair(first,second,width):
    for (a,p,_),(b,q,_) in zip(first,second):
        if bool(p)!=bool(q):
            return False
        if p and (hypot(p[0]-q[0],p[1]-q[1])>max(2,width*.006)
                  or np.count_nonzero(cv2.absdiff(a,b)>32)>.05*a.size):
            return False
    return True


def confirm_start(strip, points, templates, threshold):
    """Check the freshly captured normal shop, never a cached strip."""
    if not points or not _valid(strip):
        return False
    width = strip.shape[1]
    current = {x*5//width:(x,y,score)
               for x,y,score in coin_vision.locate(strip,templates,threshold)}
    if len(current)!=len(points):
        return False
    for x,y,_ in points:
        q = current.pop(x*5//width,None)
        if q is None or q[2]<.81 or hypot(q[0]-x,q[1]-y)>max(2,width*.006):
            return False
    return True


def scan(capture, templates, threshold, wait, selected=None, recover=True, *, quick=False):
    """Use two samples normally. Wait out a glint only when a slot is unclear.

    selected is the slot just released, if any. The caller must independently
    confirm credit or pause if it remains uncertain. No equipment is opened.
    With quick=True the caller must confirm early results on the normal shop
    image immediately before input. It is never used to confirm a release.
    """
    if selected is not None and selected not in range(5):
        raise ValueError('金币格位无效')
    frame = capture()
    if not _valid(frame):
        raise RuntimeError('金币复核期间装备栏截图不完整，未继续操作。')
    shape = frame.shape
    previous = coin_decision.inspect(frame, templates, threshold)
    initial = {i for i,(_,hit,_) in enumerate(previous) if hit}
    seen = bool(initial)
    older = None
    cleared = set()
    reference = cv2.resize(frame,(160,40),interpolation=cv2.INTER_AREA)
    def read_after(delay):
        if wait(delay):
            raise InterruptedError('停止金币被动复核')
        frame = capture()
        if not _valid(frame) or frame.shape != shape:
            raise RuntimeError('金币复核期间装备栏尺寸变化，未继续操作。')
        small = cv2.resize(frame,(160,40),interpolation=cv2.INTER_AREA)
        change = cv2.absdiff(reference,small).mean()
        if change > 26:
            raise RuntimeError('金币复核期间装备栏画面切换，未继续操作。')
        return coin_decision.inspect(frame,templates,threshold),change

    if (quick and recover and selected is None and initial
            and _strong_strip(previous,shape[1],shape[0])):
        current,change = read_after(.04)
        if (change<=4 and _strong_strip(current,shape[1],shape[0])
                and _steady_pair(previous,current,shape[1])):
            result = _pair(previous,current,shape[1],initial,set())
            if result and result.points and not result.uncertain:
                return Result(result.points,result.empty,result.uncertain,early=True)
        # Resume ordinary sampling from the new strip. Never form a pair across
        # the failed observation, e.g. a coin that briefly disappeared.
        previous=current
    for step in range(1,8):
        current,_ = read_after(.08)
        seen = seen or any(hit for _,hit,_ in current)
        result = _pair(previous, current, shape[1], initial, cleared)
        if result is not None:
            if not recover or not result.uncertain or step==7:
                return result
            # Only a potentially obscured cell merits a longer observation.
            # A visible remainder need not wait for unrelated static covers.
            slots = result.uncertain - cleared
            if selected is not None:
                slots = slots.intersection((selected,))
            # Never shorten post-drag verification or a scan that saw a coin.
            history = older if selected is None and not seen else None
            if not any(_interference(previous[i][0],current[i][0],step,
                                     history[i][0] if history is not None else None)
                       or (step==1 and current[i][2]=='疑似干员遮挡') for i in slots):
                return result
        older,previous = previous,current
    raise RuntimeError('装备栏多次检测不一致，已取消操作，未出售。')
