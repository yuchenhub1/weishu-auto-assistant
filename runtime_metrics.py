"""One run's measured timings, confirmed progress and advisory health checks.

Only feed confirmed balances and pact readings. An upward step is observable
income, not a claim about its source or a guessed sale price. No game access,
polling thread, configuration writes or stop requests originate here.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import math
from numbers import Integral, Real
import sys
import threading
import time


STAGES = ('截图', '识别', '刷新', '拖币', '出售')
WINDOW = 120
_COUNTERS = ('刷新', '购买', '合成', '奖励', '出售', '金币')
_MEMORY_PERIOD = 5.0
_WARMUP = 15.0


@lru_cache(maxsize=1)
def _windows_reader():
    """Build the ctypes types once. POINTER caches each distinct structure type."""
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE

    class Counters(ct.Structure):
        _fields_ = [('cb', DWORD), ('PageFaultCount', DWORD),
                    ('PeakWorkingSetSize', ct.c_size_t), ('WorkingSetSize', ct.c_size_t),
                    ('quota_and_pagefile', ct.c_size_t * 6)]

    kernel = ct.WinDLL('kernel32', use_last_error=True)
    current = kernel.GetCurrentProcess
    current.restype = HANDLE
    info = kernel.K32GetProcessMemoryInfo
    info.argtypes = [HANDLE, ct.POINTER(Counters), DWORD]
    info.restype = ct.c_int

    def read():
        data = Counters(cb=ct.sizeof(Counters))
        if info(current(), ct.byref(data), data.cb):
            return data.WorkingSetSize / (1024 ** 2)
        return None
    return read


def _memory_mb():
    """Read this process's current working set in MiB, never its historical peak."""
    if sys.platform == 'win32':
        return _windows_reader()()
    if sys.platform.startswith('linux'):
        import os
        with open('/proc/self/statm', encoding='ascii') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / (1024 ** 2)
    return None


def _percentile(ordered, fraction):
    at = fraction * (len(ordered) - 1)
    left = int(at)
    return ordered[left] + (ordered[math.ceil(at)] - ordered[left]) * (at - left)


def _summary(count, mean, recent):
    ordered = sorted(recent)
    return {
        'count': count,
        'last_ms': recent[-1] if recent else None,
        'mean_ms': mean if count else None,
        'p50_ms': _percentile(ordered, .50) if recent else None,
        'p95_ms': _percentile(ordered, .95) if recent else None,
        'recent_ms': recent,
    }


def _valid_amount(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value <= 9999


class RuntimeMetrics:
    """Thread-safe accumulator. Timing inputs are seconds, displayed samples are ms.

    update() accepts partial updates; stats is a cumulative session counter.
    active=True starts the foreground clock. Transactions count towards rates
    but are excluded from the inactivity clocks. finish() freezes the results.
    """
    def __init__(self, *, clock=time.monotonic, memory_reader=_memory_mb,
                 stall_s=30., idle_s=180., error_limit=5, growth_mb=256.):
        self._lock = threading.Lock()
        self._clock = clock
        self._last = clock()
        self._finished = self._active = self._busy = False
        self._elapsed = self._checked = self._economy_time = 0.
        self._last_action = self._last_gain = 0.
        self._stall_s, self._idle_s = stall_s, idle_s
        self._error_limit, self._growth_mb = error_limit, growth_mb
        self._errors = 0
        self._reason = ''
        self._reported = set()
        self._memory_reader = memory_reader
        self._next_memory = self._last
        self._memory = self._baseline = None
        self._high_samples = 0
        self._counts = dict.fromkeys(_COUNTERS, 0)
        self._pacts = {}
        self._mode = '常规'
        self._initial = self._balance = self._economy_last = None
        self._funds_count = self._economy_funds_count = 0
        self._income = self._economy_income = 0
        self._economy_net = None
        self._timings = {stage: [0, 0., deque(maxlen=WINDOW)] for stage in STAGES}

    def timing(self, stage, seconds):
        if (stage not in self._timings or isinstance(seconds, bool)
                or not isinstance(seconds, Real) or seconds < 0):
            return
        ms = float(seconds) * 1000
        if not math.isfinite(ms):
            return
        with self._lock:
            if self._finished:
                return
            bucket = self._timings[stage]
            bucket[0] += 1
            bucket[1] += (ms - bucket[1]) / bucket[0]
            bucket[2].append(ms)

    def _advance(self):
        if self._finished:
            return
        now = self._clock()
        delta = max(0., now - self._last)
        self._last = max(now, self._last)
        if self._active:
            self._elapsed += delta
            if self._mode == '经济':
                self._economy_time += delta
            if not self._busy:
                self._checked += delta

    def update(self, stats=None, funds=None, pacts=None, mode=None, active=None, busy=None):
        with self._lock:
            if self._finished:
                return
            self._advance()
            if active is not None:
                self._active = bool(active)
            if busy is not None:
                self._busy = bool(busy)
            if mode is not None:
                mode = {'economy': '经济', 'stack': '叠层', '经济组': '经济', '叠层组': '叠层'}.get(mode, mode)
                if mode != self._mode:
                    # Never credit the change between two separate economic phases.
                    self._economy_last = None
                    self._mode = mode
            if stats:
                for name, previous in self._counts.items():
                    value = stats.get(name)
                    if isinstance(value, Integral) and not isinstance(value, bool) and value > previous:
                        self._counts[name] = int(value)
                        self._last_action = self._checked
                        self._reported.discard('stall')
                        if name == '合成' or (name in ('购买', '奖励', '出售', '金币')
                                             and self._mode != '经济' and not self._pacts):
                            self._gain()
            if _valid_amount(funds):
                self._read_balance(int(funds))
            if pacts:
                for name, value in pacts.items():
                    if not isinstance(name, str) or not name or not _valid_amount(value):
                        continue
                    value = int(value)
                    start, previous = self._pacts.get(name, (value, value))
                    if value > previous:
                        self._gain()
                    self._pacts[name] = (start, max(previous, value))

    def _gain(self):
        self._last_gain = self._checked
        self._reported.discard('idle')

    def _read_balance(self, value):
        self._funds_count += 1
        if self._initial is None:
            self._initial = value
        elif value > self._balance:
            self._income += value - self._balance
            self._gain()
        self._balance = value
        if self._mode == '经济':
            self._economy_funds_count += 1
            if self._economy_last is not None:
                delta = value - self._economy_last
                self._economy_net = (self._economy_net or 0) + delta
                self._economy_income += max(0, delta)
            self._economy_last = value

    def result(self, ok, reason=''):
        """Report the outcome of a completed check, not a missing animation frame."""
        with self._lock:
            if self._finished or not self._active:
                return
            if ok:
                self._errors = 0
                self._reason = ''
                self._reported.discard('errors')
            else:
                self._errors += 1
                self._reason = str(reason).strip()[:160]

    def _poll_memory(self):
        if self._finished or self._last < self._next_memory:
            return
        self._next_memory = self._last + _MEMORY_PERIOD
        try:
            memory = self._memory_reader()
            if not isinstance(memory, Real) or not math.isfinite(memory) or memory <= 0:
                memory = None
        except (OSError, AttributeError, ValueError, TypeError, IndexError, ImportError):
            memory = None
        self._memory = memory
        if memory is None:
            self._high_samples = 0
            return
        if self._baseline is None and self._elapsed >= _WARMUP:
            self._baseline = memory
        if self._baseline is not None and memory - self._baseline >= self._growth_mb:
            self._high_samples += 1
        else:
            self._high_samples = 0
            self._reported.discard('memory')

    def _conditions(self):
        stalled = self._checked - self._last_action
        idle = self._checked - self._last_gain
        growth = None if self._baseline is None or self._memory is None else self._memory - self._baseline
        alerts = {}
        if self._high_samples >= 3:
            alerts['memory'] = f'进程内存比预热后增加 {growth:.0f} MiB，已连续三次超出阈值。'
        if self._active and not self._busy:
            if self._errors >= self._error_limit:
                alerts['errors'] = f'连续 {self._errors} 次异常。' + self._reason
            if stalled >= self._stall_s:
                alerts['stall'] = f'已 {stalled:.0f} 秒没有刷新或成交，请核对商店画面。'
            elif idle >= self._idle_s and self._counts['刷新']:
                alerts['idle'] = f'已 {idle:.0f} 秒未确认收益或目标进展，请检查分组和资金读数。'
        return alerts, stalled, idle, growth

    def health(self):
        """Return only newly raised warnings. Taking a UI snapshot never consumes them."""
        with self._lock:
            if self._finished:
                return []
            self._advance()
            self._poll_memory()
            alerts = self._conditions()[0]
            messages = [text for key, text in alerts.items() if key not in self._reported]
            # Loss of focus and transactions hide timers without rearming them.
            self._reported.update(alerts)
            return messages

    def finish(self):
        with self._lock:
            if not self._finished:
                self._advance()
                self._poll_memory()
                self._finished = True

    def snapshot(self):
        with self._lock:
            self._advance()
            self._poll_memory()
            alerts, stalled, idle, growth = self._conditions()
            state = ('已停止' if self._finished else '等待前台' if not self._active
                     else '交易中' if self._busy else '监测中')
            per_minute = 60. / self._elapsed if self._elapsed > 0 else 0.
            data = {
                'elapsed': self._elapsed,
                'economy_elapsed': self._economy_time,
                'stats': self._counts.copy(),
                'refresh_per_min': self._counts['刷新'] * per_minute,
                'merge_per_min': self._counts['合成'] * per_minute,
                'funds_count': self._funds_count,
                'economy_funds_count': self._economy_funds_count,
                'funds_start': self._initial,
                'funds_current': self._balance,
                'net': None if self._funds_count < 2 else self._balance - self._initial,
                'income': None if self._funds_count < 2 else self._income,
                'economy_net': self._economy_net,
                'economy_income': None if self._economy_net is None else self._economy_income,
                'pacts': {name: {'start': start, 'current': current, 'gain': current - start,
                                 'per_min': (current - start) * per_minute}
                          for name, (start, current) in self._pacts.items()},
                'health': {'state': state, 'alerts': list(alerts.values()), 'errors': self._errors,
                           'stalled_s': stalled, 'idle_s': idle,
                           'memory_mb': self._memory, 'growth_mb': growth},
            }
            samples = {k: (count, mean, list(recent))
                       for k, (count, mean, recent) in self._timings.items()}
        # Sorting never holds the producer lock.
        data['timings'] = {k: _summary(*values) for k, values in samples.items()}
        return data
