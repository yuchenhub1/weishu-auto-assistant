"""Classify each equipment slot before any input. Only uncertain slots need a click."""
from dataclasses import dataclass
import time
import cv2
import numpy as np
import coin_vision


@dataclass(frozen=True)
class Decision:
    status: str  # coin / empty / check
    point: tuple | None
    reason: str


def _patch(frame, i):
    h,w=frame.shape[:2]
    scale=w/586
    x=round((56+117.4*i)*scale)
    y=round(h/2+5*scale)
    rx,ry=round(30*scale),round(27*scale)
    if rx<5 or ry<5 or y<ry or y+ry>h:
        return None
    return cv2.resize(frame[y-ry:y+ry,x-rx:x+rx],(60,54),interpolation=cv2.INTER_AREA)


def _evidence(frame, i, hit, patch):
    if patch is None:
        return '区域不足'
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    r,g,b=cv2.split(patch)
    # The small stationary star above a normal coin is outside the main test area.
    # Require broad glare, clipped metal, or a coloured streak over the coin.
    height,width=frame.shape[:2]
    x=round((56+117.4*i)*width/586)
    rx=round(width*.065)
    # A gold band can also approach the rim from above before it covers the centre.
    top=max(0,round(height/2-64*width/586))
    halo=frame[top:round(height/2-24*width/586),x-rx:x+rx]
    if (halo.size and np.count_nonzero(halo[:,:,0]>252)>.15*halo.size/3
            and np.count_nonzero(halo[:,:,1]>230)>.14*halo.size/3):
        return '币沿金光'
    # A horizontal travelling band may just be entering the bottom edge.
    under=frame[round(height/2+30*width/586):round(height/2+45*width/586),x-rx:x+rx]
    if ((under.size and np.count_nonzero(under[:,:,1]>230)>.085*under.size/3)
            or np.count_nonzero(gray>228)>52 or np.count_nonzero(r>250)>104
            or np.count_nonzero((cv2.subtract(b,r)>15)&(b>165))>35):
        return '高光或特效'
    if np.count_nonzero(gray<63)>160 or np.count_nonzero(gray<39)>60:
        return '疑似干员遮挡'
    if hit:
        if hit[2]<.81:
            return '匹配分数偏低'
        if abs(hit[0]-frame.shape[1]*(i+.5)/5)>frame.shape[1]*.032:
            return '偏离格心'
        return ''
    # Require positive evidence of the pale, low-texture stone floor.
    mean, sigma = cv2.meanStdDev(gray)
    red, _, blue, _ = cv2.mean(patch)
    if not (156<mean.item()<219 and sigma.item()<19 and gray.min()>78 and 4<red-blue<71):
        return '未确认空格'
    # A small glint or a translucent gold veil may leave the whole patch
    # pale and smooth. Check the centre independently before clearing it.
    centre = patch[17:37,20:40]
    red, _, blue, _ = cv2.mean(centre)
    if red-blue>45 or np.count_nonzero(centre[:,:,0]>230)>24:
        return '格心金光'
    return ''


def inspect(frame,templates,threshold):
    w=frame.shape[1]
    hits={int(x*5//w):(x,y,score) for x,y,score in coin_vision.locate(frame,templates,threshold)}
    result=[]
    for i in range(5):
        patch, hit = _patch(frame,i), hits.get(i)
        result.append((patch,hit,_evidence(frame,i,hit,patch)))
    return result


def compare(first,second,width):
    result=[]
    for (a,p,reason1),(b,q,reason2) in zip(first,second):
        reason=reason2 or reason1
        if bool(p)!=bool(q):
            reason='两帧结果不一致'
        elif p and q and np.hypot(p[0]-q[0],p[1]-q[1])>width*.024:
            reason='定位不稳定'
        elif not reason and np.count_nonzero(cv2.absdiff(a,b)>32)>.095*a.size:
            reason='格内画面变化'
        result.append(Decision('check' if reason else ('coin' if q else 'empty'),q or p,reason))
    return result


def scan(capture,templates,threshold,wait):
    frame=capture()
    if (not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3
            or frame.dtype!=np.uint8 or frame.shape[1]<146
            or not 2.5<=frame.shape[1]/max(1,frame.shape[0])<=9):
        raise RuntimeError('切组装备栏截图不完整，未判定空格。')
    shape=frame.shape
    # Keep the 65 ms gap between samples without adding first-pass CPU time.
    due=time.perf_counter()+.065
    first=inspect(frame,templates,threshold)
    if wait(max(0.,due-time.perf_counter())):
        raise InterruptedError('停止金币识别')
    frame=capture()
    if not isinstance(frame,np.ndarray) or frame.shape!=shape or frame.dtype!=np.uint8:
        raise RuntimeError('切组装备栏两帧尺寸或格式不一致，未判定空格。')
    return compare(first,inspect(frame,templates,threshold),frame.shape[1])
