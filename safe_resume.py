"""Read-only checks for transient failures at idle shop-loop checkpoints."""
from math import isfinite
from numbers import Integral, Real
import sys
from time import monotonic

import numpy as np

import coin_feedback
import coin_probe
import game_ui
import reward_flow
import run_session
import shop_recovery
import viewport


# These exact diagnostics are emitted by the idle observers. In particular
# neither a changed inventory nor an implausible balance is a missing reading.
_TRANSIENT = {
    '持续无法确认商店，已停止。请检查拖动、弹窗或游戏状态。': '商店画面',
    '游戏 UI 变化后无法确认六卡边界。请重新截图检查商店标定。': '商店六格',
    '备战区格位不稳定，已停止。': '备战区',
    '连续无法读取资金，已停止。请检查资金数字区域。': '资金数字',
    '无法确认资金，已停止购买和刷新。': '资金数字',
}


def _ledger(session):
    return (session.new_slot, dict(session.slots), dict(session._models),
            frozenset(session.ordinary), frozenset(session.elites),
            frozenset(session.protected), frozenset(session.purchased_slots))


class Checkpoint:
    """A successful check only permits another clean observation in Engine.run."""
    def __init__(self, engine, cfg, digits, ui_guard):
        self.engine, self.cfg = engine, cfg
        self.session, self.backend = engine.session, engine.backend
        self.funds = engine._fund_guard
        self.digits, self.ui_guard = digits, ui_guard
        self.layout = self.owner = None
        self.title = cfg.target_window
        self.attempts = 0
        self.armed = False
        # A title alone cannot distinguish two windows with the same name.
        raw = self.backend.raw if isinstance(self.backend, viewport.Scaled) else self.backend
        native = sys.modules.get('winapi')
        self.native = native if isinstance(raw, getattr(native, 'WindowsBackend', ())) else None

    def invalidate(self):
        self.armed = False

    def _owner(self):
        if self.native is None:
            return id(self.backend)
        hwnd = self.native.find_window(self.title)
        if not hwnd or hwnd != self.native.user32.GetForegroundWindow():
            return None
        pid = self.native.foreground_pid()
        return (hwnd, pid) if pid else None

    def _idle(self, layout):
        s, e = self.session, self.engine
        if (not self.cfg.strategy.get('recovery', True) or not s.bound or layout is None
                or self.digits is None or not self.cfg.money_region_tuple()
                or not s.recovery or s.row is None or e.session is not s
                or e.backend is not self.backend or self.cfg.target_window != self.title
                or e._stop_event.is_set() or e._episode is not None or s.last_attempt
                or any(x is not None for x in (s.pending, s.merge_candidate, s._prepared_purchase,
                                               s.selling, s.promotion, s.planner.pending))):
            return False
        history = e._purchase
        if history is not None and (not isinstance(history,reward_flow.Purchase)
                                    or history.layout != layout or history.valid(layout)):
            return False
        cycle = getattr(e, '_cycle', None)
        if cycle is not None and cycle.coins_settled:
            return False
        # new_slot survives a completed purchase. It must refer to an actual
        # purchased ordinary unit, never an untracked or protected old card.
        if s.new_slot is not None and (s.new_slot not in s.purchased_slots or s.new_slot not in s.ordinary):
            return False
        rec = s.recovery
        return (rec._row is not None and rec._pending is None and rec._candidate is None and not rec._tries
                and not rec._corrections and rec._after_correction is None)

    def mark(self, layout):
        """Called after ordinary inventory reconciliation, never during a transaction."""
        self.invalidate()
        if self.attempts >= 3 or not self._idle(layout):
            return
        if self.layout is None:
            self.owner = self._owner()
            if self.owner is None:
                return
            self.layout = layout
        if self.layout != layout:
            return
        s = self.session
        self.row = s.row
        self.ledger = _ledger(s)
        self.deal = s.recovery.deal
        self.refresh_cost = self.deal > 0 and self.funds._low == -1
        self.shop = s.recovery._row.copy()
        self.profile = game_ui.active.get()
        self.armed = True

    def _balance_ok(self):
        f = self.funds
        # Only a completed refresh may still be awaiting a new amount.
        return (self.engine._fund_guard is f and f.balance is not None
                and not f._failures and f._candidate is None
                and f._high == 0 and (f._low == 0 or (self.refresh_cost and f._low == -1)))

    def _guard(self):
        e, b, layout = self.engine, self.backend, self.layout
        if (not self._idle(layout) or self.session.row is not self.row
                or self.session.recovery.deal != self.deal or _ledger(self.session) != self.ledger
                or not self._balance_ok() or (self.funds.balance,self.funds._low) != self.balance
                or game_ui.active.get() != self.profile or not b.is_foreground(self.title)
                or b.client_origin(self.title) != layout.origin or b.client_size(self.title) != layout.size
                or self._owner() != self.owner):
            return False
        if self.cfg.corner_stop:
            x, y = b.cursor_pos()
            if x <= 2 and y <= 2:
                e.request_stop('鼠标移到屏幕左上角，紧急停止')
                return False
        return True

    def _shop(self, frame):
        """A hidden shop may be transient. A visible transaction panel is a veto."""
        import core
        cfg = self.cfg
        rgb = frame.rgb
        ox, oy = self.layout.origin
        if frame.origin != self.layout.origin or rgb.shape != (*self.layout.size[::-1],3) or rgb.dtype != np.uint8:
            return False
        x, y, w, h = cfg.region_tuple()
        shop = frame.grab((ox+x, oy+y, w, h))
        if (core.reward_pending(shop) or any(coin_feedback.interaction(rgb))
                or coin_probe.detail_visible(rgb) or shop_recovery._range_label(rgb)):
            return False
        kind = shop_recovery.state(rgb)
        if kind != 'normal':
            return None if kind == 'unknown' else False
        ui = game_ui.detect(rgb)
        if ui.percent is None:
            return None
        if (not ui.matches(cfg.region_tuple())
                or (self.profile is not None and self.profile != (ui.percent, ui.width))
                or (cfg.game_ui_mode in ('90','100') and int(cfg.game_ui_mode) != ui.percent)):
            return False
        sig = shop_recovery._signature(shop)
        if shop_recovery._changed(self.shop, sig):
            return False
        # A moving header can leave all five gaps and the coarse signature intact.
        # Break the streak only after ruling out every hard veto above.
        if game_ui.cards_rising(rgb, ui.percent):
            return None
        return ui.percent, sig

    def _observe(self, frame):
        """Return None for a missing observation, False for contrary evidence."""
        import core
        view = self._shop(frame)
        if view is None or view is False:
            return view
        cfg, s = self.cfg, self.session
        ox, oy = self.layout.origin
        x, y, w, h = cfg.money_region_tuple()
        reading = core.read_funds(frame, (ox+x, oy+y, w, h), cfg.follow_money_digits,
                                  self.digits, cfg.money_digit_threshold)
        if reading is None:
            return None
        amount, score = reading
        if (not isinstance(amount, Integral) or isinstance(amount, bool)
                or not isinstance(score, Real) or isinstance(score, bool) or not isfinite(score)
                or score < cfg.money_digit_threshold or not 0 <= amount <= 9999
                or not self.balance[0] + self.balance[1] <= amount <= self.balance[0]):
            return False
        # No previous snapshot is supplied. A tracked identity is not a new vote.
        row = self.layout.capture(frame).recognize(self.engine.front_library,
                                                   stopped=self.engine._stop_event.is_set)
        if (row.incomplete or row.reused or row.occupied | row.empty != set(range(10))
                or np.std(row.gray) < 12):
            return None
        if row.occupied != self.row.occupied or row.empty != self.row.empty:
            return False
        for i in row.occupied:
            name = run_session.label(row, i)
            if not name or name == '未知':
                return None
            if name != s.slots.get(i) or row.hits[i].id != s._models.get(i):
                return False
        s.check_inventory(row)
        return amount, *view

    def recover(self, layout, exc, frame=None):
        if type(exc) is not RuntimeError or str(exc) not in _TRANSIENT:
            return False
        if not self.armed or layout != self.layout or not self._balance_ok():
            return False
        deadline = monotonic() + 3.
        self.invalidate()
        self.balance = self.funds.balance,self.funds._low
        if not self._guard():
            return False
        # Neither the failed observation nor its attached earlier capture can
        # authorize recovery. They may still reveal a reward or a selected unit.
        rejected = []
        if frame is not None:
            for old in (frame, frame.prior):
                if old is not None:
                    if self._shop(old) is False or monotonic() >= deadline:
                        return False
                    rejected.append(old.rgb)
        self.attempts += 1
        e = self.engine
        e._log(f'{_TRANSIENT[str(exc)]}暂时看不清，暂停操作并复核原窗口（{self.attempts}/3）。')
        previous = None
        for _ in range(6):
            if e._stop_event.wait(.12) or not self._guard() or monotonic() >= deadline:
                return False
            frame = viewport.Frame(self.backend, layout)
            if (not self._guard() or monotonic() >= deadline
                    or any(np.shares_memory(frame.rgb, prior) for prior in rejected)):
                return False
            result = self._observe(frame)
            if result is False or not self._guard() or monotonic() >= deadline:
                return False
            if result is None:
                previous = None
                continue
            if previous is not None:
                prior, pixels = previous
                if np.shares_memory(pixels, frame.rgb):
                    return False
                if prior[:2] == result[:2] and not shop_recovery._changed(prior[2], result[2]):
                    # Window checks themselves may race a stop or a focus change.
                    if (not self.backend.is_foreground(self.title) or not self._idle(layout)
                            or monotonic() >= deadline):
                        return False
                    self.ui_guard.interrupt(force=True)
                    self.session.recovery.resumed()
                    self.session.stats['恢复'] += 1
                    e._log('已连续复核原商店、界面比例、资金和备战区，重新截图后继续。')
                    return True
            previous = result, frame.rgb
        return False
