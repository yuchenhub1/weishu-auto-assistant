"""短时多帧候选。每次调用只处理同一次操作前的截图，不跨越点击。"""
import time
import cv2
import numpy as np
import coin_vision

TIMES = (0., 2/60, 10/60, 26/60, 34/60)


def _read(frame, templates, threshold):
    return {int(p[0]*5/frame.shape[1]):p for p in coin_vision.locate(frame,templates,threshold)}


def _interference(rgb, occupied):
    # Silver/white cursor, bright glow, blue streaks and warm coin highlights in an unconfirmed slot.
    img=cv2.resize(rgb,(500,100))
    for i in set(range(5))-set(occupied):
        area=img[32:68,100*i+30:100*i+70]
        h,s,v=cv2.split(cv2.cvtColor(area,cv2.COLOR_RGB2HSV))
        if (np.mean((v>236)&(s<95))>.025 or np.mean((h>78)&(h<117)&(s>34))>.02
                or np.mean((h>=10)&(h<34)&(s>85)&(v>115))>.12):
            return True
    return False


def stream(frames, templates, threshold=.70):
    previous=None
    reference=None
    initial=set()
    stable={}
    for j,frame in enumerate(frames):
        strip=cv2.resize(frame,(160,40),interpolation=cv2.INTER_AREA)
        if reference is None:
            reference=strip
        elif np.mean(cv2.absdiff(strip,reference))>26:
            # This is a separate equipment view, never merge it with the first.
            break
        now=_read(frame,templates,threshold)
        if previous is None:
            initial=set(now)
        else:
            radius=max(6,frame.shape[1]*.034)
            # A new item may be animating into a previously vacant cell.
            # Two weak late matches cannot establish a first-frame candidate.
            stable.update({i:p for i,p in now.items() if i in previous and
                    (i in initial or max(previous[i][2],p[2]) >= .81) and
                    np.hypot(previous[i][0]-p[0],previous[i][1]-p[1]) < radius})
            if now.keys()==previous.keys()==stable.keys() and (len(stable)==5 or not _interference(frame,now)):
                break
        previous=now
    # Output only seed points. A fresh click/identity check is required before dragging.
    return sorted(stable.values(),key=lambda p:-p[2])


def fuse(frames, templates, threshold=.70):
    return stream(iter(frames),templates,threshold)


def locate(capture,templates,threshold=.70,wait=time.sleep):
    def sequence():
        start=time.perf_counter()
        last=start-.025
        for t in TIMES:
            delay=max(start+t,last+.025)-time.perf_counter()
            if delay>0 and wait(delay):
                raise InterruptedError('停止金币识别')
            last=time.perf_counter()
            yield capture()
    return stream(sequence(),templates,threshold)
