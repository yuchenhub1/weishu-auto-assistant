"""Per-run timing margins. Only confirmed outcomes influence automatic speed."""
from collections import deque
from math import isfinite


MODES = {
    'manual': '手动',
    'auto': '自适应',
    'fast': '快速',
    'standard': '标准',
    'safe': '保守',
}

# Seconds added to existing waits. No profile changes the user's lower bounds,
# number of observations, failure limits, or conditions for authorising a click.
_MARGINS = {
    'refresh':  {'standard': .015, 'safe': .070},
    'detect':   {'standard': .005, 'safe': .015},
    'purchase': {'standard': .035, 'safe': .120},
    'coin':     {'standard': .030, 'safe': .100},
    'settle':   {'standard': .010, 'safe': .025},
}

# Fast and slow thresholds in seconds. Measure a deal at the first new frame
# only after a second one confirms it. Purchases start at the last click, and
# coins at release. Neither includes time spent taking or moving an item.
_LIMITS = {'refresh': (.165, .280), 'purchase': (.530, .850), 'coin': (.540, .850)}
_NAMES = {'refresh': '换牌', 'purchase': '购入', 'coin': '投币'}


class Controller:
    def __init__(self, mode='manual', log=None):
        self.mode = mode if isinstance(mode,str) and mode in MODES else 'manual'
        self._log = log
        self.reset()

    def reset(self):
        self.level = 'standard' if self.mode == 'auto' else self.mode
        self._recent = deque(maxlen=8)

    @property
    def label(self):
        return MODES[self.level]

    @property
    def capture_fraction(self):
        """Only overlap capture work. The independent last check still applies."""
        return {'fast': .90, 'safe': 0.}.get(self.level, .80)

    def delay(self, kind, seconds):
        """Return a scheduling delay in seconds without mutating the configuration."""
        return seconds + _MARGINS[kind].get(self.level, 0.)

    def observe(self, kind, elapsed, *, waited=0.):
        """Record one completed action. Ignore invalid or interrupted timings."""
        if self.mode != 'auto' or not isfinite(elapsed) or elapsed <= 0:
            return
        fast, slow = _LIMITS[kind]
        duration = elapsed
        if kind == 'coin' and isfinite(waited) and 0 < waited <= elapsed:
            # Do not treat a deliberately long hold after release as network lag.
            elapsed -= max(0., waited - .160)
        rating = 1 if elapsed >= slow else -1 if elapsed <= fast else 0
        self._record(kind, rating, f'{_NAMES[kind]}响应 {duration*1000:.0f} 毫秒')

    def anomaly(self, reason):
        if self.mode == 'auto':
            self._record('error', 1, reason)

    def _record(self, kind, rating, reason):
        self._recent.append((kind,rating))
        events = [v for _,v in self._recent]
        # A burst of delays across actions or repeated delays on a less frequent
        # action count. A single outlier cannot change the selected speed.
        same = [v for k,v in self._recent if k == kind]
        slow = events[-4:].count(1) >= 2 or same[-3:].count(1) >= 2
        if slow and self.level != 'safe':
            self._change('standard' if self.level == 'fast' else 'safe',
                         f'近期多次延迟或异常，最近一次为{reason}')
        elif self.level == 'fast' and sum(v >= 0 for v in events[-5:]) >= 3:
            self._change('standard', '近期响应变慢')
        elif len(events) == 8 and 1 not in events:
            if self.level == 'safe':
                self._change('standard', '连续 8 次响应稳定')
            elif self.level == 'standard' and events.count(-1) >= 6:
                self._change('fast', '连续 8 次响应稳定，至少 6 次响应较快')

    def _change(self, level, reason):
        old = self.label
        self.level = level
        # Require new evidence after every transition, including recovery.
        self._recent.clear()
        if self._log:
            self._log(f'自适应速度由{old}调为{self.label}，{reason}。')
