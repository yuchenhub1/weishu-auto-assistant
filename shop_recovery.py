"""Recover only recognised, stable shop states. Never issue a sell or cancel key."""
from functools import lru_cache
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

import coin_feedback
import coin_probe


@lru_cache(maxsize=2)
def _anchor(name):
    path = Path(__file__).parent / 'assets' / 'coin_feedback' / (name+'.png')
    return cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)


def _crop(rgb,left,top,right,bottom):
    h,w=rgb.shape[:2]
    rect=rgb[round(top*h/1080):round(bottom*h/1080),round(left*w/1920):round(right*w/1920)]
    return cv2.resize(rect,(right-left,bottom-top))


def _expanded_control(rgb):
    # The turquoise double-chevron and 展开 text. Do not mistake 收起 for 展开.
    r,g,b=cv2.split(_crop(rgb,1710,972,1882,1060))
    cyan=cv2.subtract(cv2.min(g,b),r)
    score=cv2.matchTemplate(cyan,_anchor('expand'),cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(score)[1] >= .76


def _range_label(rgb):
    gray=cv2.cvtColor(_crop(rgb,145,430,280,505),cv2.COLOR_RGB2GRAY)
    score=cv2.matchTemplate(gray,_anchor('attack'),cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(score)[1] >= .76


def state(rgb):
    """RGB client frame. Unknown includes transitions and dragging."""
    h,w=rgb.shape[:2]
    if h<360 or abs(w/h-16/9)>.025:
        return 'unknown'
    drag,coin=coin_feedback.check(rgb)
    if drag:
        return 'unknown'
    opened=coin_probe.shop_visible(rgb)
    detail=coin or coin_probe.detail_visible(rgb) or _range_label(rgb)
    if opened:
        return 'unknown' if detail else 'normal'
    if not _expanded_control(rgb):
        return 'unknown'
    if detail or coin_feedback.clicked(rgb)[0]:
        return 'detail'
    return 'collapsed'


def _signature(shot):
    gray=cv2.cvtColor(shot,cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray,(120,36),interpolation=cv2.INTER_AREA)


def _changed(a,b):
    # Ignore the cursor and a small card-edge shimmer. One changed portrait counts.
    return any(np.mean(tile>27)>.17 for tile in np.hsplit(cv2.absdiff(a,b),6))


def same_deal(a,b):
    # Glints brighten one portrait but barely affect edges across the whole row.
    if not _changed(a,b):
        return True
    left=np.diff(a.astype(np.float32),axis=1)
    right=np.diff(b.astype(np.float32),axis=1)
    return cv2.matchTemplate(left,right,cv2.TM_CCORR_NORMED)[0,0]>.86


class Recovery:
    def __init__(self):
        self._row=None
        self._pending=None
        self._tries=0
        self._last=0.
        self._unknown=0
        self._corrections=0
        self._blocked_since=0.
        self._candidate=None
        self._unchanged_at=None
        self._arrival=None

    def refreshed(self):
        """Call only after a real refresh click, never on a denied action."""
        if self._row is not None:
            self._pending=self._row
            self._candidate=None
            self._tries+=1
            self._last=monotonic()
            self._unchanged_at=None

    def first_sample(self, clicked, deadline, detect, frame_time):
        """Aim the first capture near the last deal change, bounded by the user's interval."""
        delay=min(.1,detect,max(0.,deadline-clicked-.025-frame_time))
        if self._arrival is not None:
            expected=self._last+self._arrival-frame_time
            # Never postpone the first observation by more than one display frame.
            return min(deadline,clicked+delay+1/60,max(clicked+delay,expected))
        return clicked+delay

    def sample_delay(self, frame_time):
        """Schedule the next observation. _watch still checks the actual separation."""
        if self._pending is None or self._unknown:
            return .035
        if self._candidate is not None:
            remaining = .035 - (monotonic() - self._candidate[1])
            return max(.002, remaining + .001 - frame_time)
        # While showing the previous deal, poll without an extra full animation wait.
        if monotonic() - self._last > .24:
            return .035
        return max(.002, 1/60 - frame_time)

    def _watch(self,engine,sig,frame=None):
        self._row=sig
        if self._pending is None:
            return True
        if not same_deal(sig,self._pending):
            now=monotonic()
            if (self._candidate is None or now-self._candidate[1]>1.
                    or _changed(self._candidate[0],sig)):
                if now-self._last>3:
                    raise RuntimeError('刷新后卡面持续变化，无法确认新商店，已停止。')
                self._candidate=(sig,now,frame)
                return False
            if now-self._candidate[1]<.035:
                return False
            if frame is not None and now-self._candidate[1]<=.35:
                frame.prior=self._candidate[2]
            if self._unchanged_at is not None:
                gap=self._candidate[1]-self._unchanged_at
                if 0 < gap < .12:
                    self._arrival=self._unchanged_at-self._last + min(.012,gap/2)
            self._tries=0
            self._pending=self._candidate=None
            return True
        self._candidate=None
        self._unchanged_at=monotonic()
        if self._unchanged_at-self._last < 1.25:
            return False
        if self._tries>=3:
            raise RuntimeError('商店连续三次刷新后卡面未变，已停止。请检查冻结、资金和刷新坐标。')
        engine._log('刷新后商店未变化，允许再次检查并重试刷新。')
        self._pending=None
        return True

    def still_current(self,shot):
        return self._row is not None and not _changed(self._row,_signature(shot))

    def ready(self,engine,cfg,layout,shot,region,frame=None):
        """False invalidates the whole iteration, including its scheduled refresh."""
        import core
        if not engine._reward_guard(cfg,layout):
            return False
        x,y,w,h=region
        x-=layout.origin[0]
        y-=layout.origin[1]

        def inspect(observation=None):
            rgb=observation.rgb if observation is not None else engine.backend.grab((*layout.origin,*layout.size))
            row=rgb[y:y+h,x:x+w]
            if row.shape[:2]!=(h,w) or not engine._reward_guard(cfg,layout):
                return 'unknown',None
            # The engine already checked this exact frame for rewards.
            if (observation is None or not cfg.reward_enabled) and core.find_reward_option_centers(row):
                return 'reward',None
            return state(rgb),row

        kind,row=inspect(frame)
        if kind=='normal':
            if self._corrections:
                engine._log('已恢复普通商店，重新识别卡面。')
                session=getattr(engine,'session',None)
                if session is not None:
                    session.stats['恢复']+=1
            self._unknown=self._corrections=0
            sig=_signature(row)
            if frame is None and _changed(_signature(shot),sig):
                return False
            return self._watch(engine,sig,frame)
        self._candidate=None
        if kind=='reward':
            return False
        self._unknown+=1
        if self._unknown>=18:
            raise RuntimeError('持续无法确认商店，已停止。请检查拖动、弹窗或游戏状态。')
        if kind=='unknown' or monotonic() < self._blocked_since:
            return False
        if not cfg.strategy.get('recovery',True):
            raise RuntimeError('商店收起或存在详情面板，自动恢复已关闭，请手动返回商店。')
        if self._corrections>=2:
            raise RuntimeError('商店恢复两次仍未成功，已停止。')
        if engine._stop_event.wait(.14):
            return False
        if inspect()[0]!=kind or not engine._reward_guard(cfg,layout):
            return False
        if kind=='detail':
            # Same blank floor as the coin probe; never touch X or the sell button.
            rx,ry=.79,.87
            message='确认误选详情，点击空白处退出。'
        else:
            rx,ry=.938,.94
            message='确认商店收起，点击展开。'
        engine._log(message)
        if not engine._reward_guard(cfg,layout):
            return False
        engine.backend.click(layout.origin[0]+round(layout.size[0]*rx),
                             layout.origin[1]+round(layout.size[1]*ry))
        self._corrections+=1
        self._blocked_since=monotonic()+.50
        engine._stop_event.wait(.18)
        return False
