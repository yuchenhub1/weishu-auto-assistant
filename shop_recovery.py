"""Recover only recognised, stable shop states. Never issue a sell or cancel key."""
from functools import lru_cache
from pathlib import Path
import sys
from threading import Event
from time import perf_counter, sleep

# Use the same high-resolution clock as Engine.run. On Windows before
# Python 3.13, time.monotonic() can use a 15.625 ms GetTickCount64 tick
# with a different origin, so its deadlines cannot be compared to perf_counter.
monotonic = perf_counter

# A row that is still unchanged may be awaiting the first server reply.
# This only affects the no-progress path. New deals are checked immediately.
RETRY_AFTER = 4.5

import cv2
import numpy as np

import coin_feedback
import coin_probe


def wait_refresh(stop, delay):
    """Only refine refresh sampling on Windows with high-resolution sleep."""
    if (delay <= 0 or sys.platform != 'win32' or sys.version_info < (3, 11)
            or getattr(stop.wait, '__func__', None) is not Event.wait):
        # Preserve custom waiters, including virtual-clock replay.
        return stop.wait(delay)
    deadline = perf_counter() + delay
    # Windows Event.wait can overshoot by one 15.625 ms tick. The final
    # slice uses CPython's high-resolution timer without changing system
    # timer settings. Check stop at most 3 ms apart, never busy-poll.
    if delay > .018 and stop.wait(delay - .018):
        return True
    while not stop.is_set():
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return False
        sleep(min(.003, remaining))
    return True


def release_captures():
    """The native backend is optional and loaded lazily on Windows."""
    native = sys.modules.get('shop_capture')
    if native is not None:
        native.release_captures()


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
    return _panel_state(rgb,opened,detail)


def _panel_state(rgb,opened,detail):
    """Classify a valid, non-dragging frame from its own two observations."""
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
    def __init__(self, speed=None):
        self.speed=speed
        self._row=None
        self._pending=None
        self._retry_ready=False
        self._returned_at=None
        self._balance_before=None
        self._paid=False
        self._tries=0
        self._retry_conflicts=0
        self._last=0.
        self._unknown=0
        self._corrections=0
        self._blocked_since=0.
        self._after_correction=None
        self._candidate=None
        self._unchanged_at=None
        self._arrival=None
        self._poll_period=.080
        self._last_capture=0.
        self._capture_cost=0.
        self._settling=False
        self.deal=0

    def _stability_period(self):
        return self.speed.delay('settle',.035) if self.speed is not None else .035

    @property
    def capture_lead(self):
        fraction=self.speed.capture_fraction if self.speed is not None else .80
        return min(.016,fraction*self._capture_cost)

    def resumed(self):
        """Do not join observations across a pause or a change of screen."""
        self._candidate=None
        self._unchanged_at=None
        self._arrival=None
        self._last_capture=self._capture_cost=0.
        self._settling=True
        self._retry_ready=False
        self._returned_at=None
        # Time spent away from the game cannot justify a retry.
        self._last=monotonic()

    def refreshed(self, balance=None):
        """Call only after a real refresh click, never on a denied action."""
        if self._row is not None:
            self._retry_ready=False
            self._returned_at=None
            self._balance_before=balance
            self._retry_conflicts=0
            self._paid=False
            self._pending=self._row
            self._candidate=None
            self._tries+=1
            self._last=monotonic()
            self._unchanged_at=None

    @property
    def retry_needs_balance(self):
        """Do not discard an existing baseline because the new read failed."""
        return self._retry_ready and self._balance_before is not None

    def _retry_conflict(self,now):
        # A late replacement may first appear on the smaller final capture.
        # Keep the old row pending until two full observations resolve it.
        if self._retry_ready:
            self._retry_ready=False
            self._retry_conflicts+=1
            self._last=now
            self._settling=True

    def wait_for_paid_deal(self,engine,balance):
        """Use existing confirmed readings only. A debit vetoes another click."""
        if (not self._retry_ready or self._balance_before is None or balance is None
                or balance>=self._balance_before):
            return False
        self._paid=True
        self._retry_ready=False
        self._last=monotonic()
        self._settling=True
        engine._log('刷新后资金已减少，仍在等待换牌，不重复点击。')
        return True

    def purchasing(self):
        """A purchased card disappearing cannot prove that a new deal arrived."""
        if self._retry_ready:
            self._retry_ready=False
            self._pending=None

    def first_sample(self, clicked, deadline, detect, frame_time):
        """Aim the first capture near the last deal change, bounded by the user's interval."""
        self._poll_period=max(1/60,min(.080,detect))
        delay=min(.1,detect,max(0.,deadline-clicked-.025-frame_time))
        if self._arrival is not None:
            expected=self._last+self._arrival-frame_time
            # Never postpone the first observation by more than one display frame.
            return min(deadline,clicked+delay+1/60,max(clicked+delay,expected))
        return clicked+delay

    def final_capture(self, elapsed, early):
        """Overlap only the measured capture cost, never a recognition result."""
        # Two samples and a margin protect against changes in display latency.
        if early:
            self._last_capture=self._capture_cost=0.
        else:
            self._capture_cost=min(self._last_capture,elapsed)
            self._last_capture=elapsed

    def sample_delay(self, frame_time):
        """Schedule the next observation. _watch still checks the actual separation."""
        if self._after_correction is not None:
            due,self._after_correction=self._after_correction,None
            return max(0.,due-monotonic())
        if (self._pending is None and not self._settling) or self._unknown:
            return .035
        if self._candidate is not None:
            remaining = self._stability_period() - (monotonic() - self._candidate[1])
            # A few ms of capture/recorder jitter can bring the next sample
            # in too early and cost a third frame. For cheap captures just
            # wait for the real stability boundary, and overlap slower ones.
            lead=frame_time-.001 if frame_time>=.005 else 0.
            return max(.002, remaining-lead)
        # Always inspect one early frame. Only back off if the previous row
        # is still visible. Cap the gap so a sudden speedup is noticed.
        now=monotonic()
        sampled=self._unchanged_at if self._unchanged_at is not None else now
        elapsed=sampled-self._last
        # Back off only on a persistently unchanged row. The candidate path
        # above still schedules the second fresh frame at the normal cadence.
        if elapsed>1.25:
            return max(.002,.080-frame_time-(now-sampled))
        delay=1/60 if elapsed<=.24 else max(.040,frame_time+.025)
        if self._arrival is not None:
            remaining=self._arrival-elapsed
            if remaining>0:
                # Wait no longer than the detection period or 80 ms. Allow
                # part of a slow capture to overlap that gap.
                delay=min(remaining,self._poll_period+min(.030,frame_time))
            elif remaining>-.050:
                delay=1/60
        return max(.002, delay - frame_time - (now-sampled))

    def _watch(self,engine,sig,frame=None):
        self._row=sig
        if self._pending is None and not self._settling:
            return True
        # Keep the stability and arrival clocks tied to the pixels. Reward,
        # review and panel checks can otherwise age a frame by many ms.
        now=getattr(frame,'captured_at',None)
        if now is None:
            now=monotonic()
        if self._pending is None or not same_deal(sig,self._pending):
            self._retry_conflict(now)
            if (self._candidate is None or now-self._candidate[1]>1.
                    or _changed(self._candidate[0],sig)):
                if now-self._last>RETRY_AFTER+.5:
                    raise RuntimeError('刷新后卡面持续变化，无法确认新商店，已停止。')
                self._candidate=(sig,now,frame)
                return False
            if now-self._candidate[1]<self._stability_period():
                return False
            if frame is not None and now-self._candidate[1]<=.35:
                frame.prior=self._candidate[2]
            if self._pending is not None and not self._settling:
                # Only a confirmed new row teaches timing. An unchanged
                # observation and the first new one bound its arrival.
                upper=self._candidate[1]-self._last
                if self.speed is not None:
                    self.speed.observe('refresh',upper)
                lower=self._unchanged_at-self._last if self._unchanged_at is not None else 0.
                if lower and 0 < upper-lower < .12:
                    if self._arrival is None or not lower < self._arrival <= upper+.002:
                        self._arrival=lower+min(.012,(upper-lower)/2)
                elif self._arrival is not None:
                    # In auto mode a much earlier first observation is only an
                    # upper bound. Relearn rather than keeping a stale wakeup.
                    if (self.speed is not None and self.speed.mode=='auto'
                            and self._arrival>upper+.035):
                        self._arrival=None
                    else:
                        self._arrival=min(self._arrival,upper)
            if self._pending is not None:
                self.deal+=1
            self._tries=0
            self._paid=False
            self._settling=False
            self._pending=self._candidate=None
            return True
        # One old frame in the middle of a delayed transition must not
        # release a retry. Require a short quiet interval after the bounce.
        if self._candidate is not None:
            self._returned_at=now
        self._candidate=None
        self._unchanged_at=now
        if self._paid:
            if now-self._last>=2.:
                raise RuntimeError('刷新后资金已减少，卡面仍未变化，已停止以免重复消费。请检查网络与商店状态。')
            return False
        if self._retry_ready:
            return True
        if self._unchanged_at-self._last < RETRY_AFTER:
            return False
        if self._returned_at is not None and now-self._returned_at < .15:
            return False
        if self.speed is not None:
            self.speed.anomaly('刷新后卡面未变化')
        if self._retry_conflicts>=3:
            raise RuntimeError('刷新重试前卡面多次变化又返回原商店，已停止。请检查网络和商店画面。')
        if self._tries>=3:
            raise RuntimeError('商店连续三次刷新后卡面未变，已停止。请检查冻结、资金和刷新坐标。')
        engine._log('刷新后商店未变化，允许再次检查并重试刷新。')
        self._settling=False
        self._arrival=None
        self._retry_ready=True
        return True

    def still_current(self,shot):
        current=self._row is not None and not _changed(self._row,_signature(shot))
        if not current and self._retry_ready:
            self._retry_conflict(monotonic())
        return current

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
            if (observation is None or not cfg.reward_enabled) and core.reward_pending(row):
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
        if frame is not None and not self._settling:
            self.resumed()
        self._candidate=None
        if kind=='reward':
            return False
        self._unknown+=1
        if (self.speed is not None and self._unknown==3
                and not self._corrections and kind=='unknown'):
            self.speed.anomaly('连续无法确认商店')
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
        if self.speed is not None and not self._corrections and self._unknown<3:
            self.speed.anomaly('商店需要重新展开' if kind=='collapsed' else '商店出现详情')
        self._corrections+=1
        now=monotonic()
        self._blocked_since=now+.50
        # Engine.run performs the sole interruptible wait before observing again.
        self._after_correction=now+.18
        return False
