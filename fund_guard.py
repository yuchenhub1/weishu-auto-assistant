"""Per-run balance checks. Never relearn an implausible value by repetition."""
from collections import deque
from math import isfinite
from numbers import Integral, Real
import time


# Match the shop retry observation window. Expiry also requires a newer transaction.
RESERVE_SETTLE_SECONDS = 4.5


class FundGuard:
    """Accumulate a conservative interval only for actual game actions.

    An interval allows free rerolls, discounts and sale bonuses. It does not
    treat an unexpected windfall as permission to buy or clear the bench.
    Only physical OCR observations are returned, never predicted balances.
    """
    def __init__(self):
        self.balance = None
        self._low = self._high = 0
        self._candidate = None
        self._failures = 0
        self._reserve_clicks = 0
        self._unsettled = deque()

    def _record(self, low, high):
        self._candidate = None
        if self.balance is not None:
            self._low += low
            self._high += high

    def refresh(self, *, reserve=0):
        self._record(-1, 0)
        if reserve and self.balance is not None:
            self._reserve_clicks += 1
            self._unsettled.append(time.perf_counter())

    def risks_reserve(self, amount, reserve, cost):
        """Veto spending only. A pending charge is never an observed balance."""
        return bool(reserve and self._unsettled and amount is not None and cost is not None
                    and amount - cost - len(self._unsettled) < reserve)

    def purchase(self, price=None):
        # Allow discounts and a small immediate pact income. Never infer
        # purchase price from operator tier (they are not interchangeable).
        maximum = int(price) if isinstance(price, Integral) and 0 <= price <= 9 else 6
        self._record(-maximum, 2)

    def sale(self):
        self._record(0, 6)

    def coin(self):
        # Call after confirming a coin was consumed, not on each drag attempt.
        self._record(0, 2)

    def check(self, reading):
        """Return an accepted (amount, score), None to wait, or stop on persistent conflict."""
        if not isinstance(reading, (tuple, list)) or len(reading) != 2:
            self._candidate = None
            return None
        amount, score = reading
        if (isinstance(amount, bool) or not isinstance(amount, Integral) or not 0 <= amount <= 9999
                or isinstance(score, bool) or not isinstance(score, Real)
                or not isfinite(score) or score <= 0):
            self._candidate = None
            return None
        amount = int(amount)
        batch = False
        if self.balance is not None:
            # Current refreshes already contribute to _low. Only earlier,
            # unconfirmed clicks can justify further delayed deductions.
            old = len(self._unsettled) - self._reserve_clicks
            low = max(0, self.balance + self._low - old)
            batch = self.balance + self._low + self._reserve_clicks - amount > 1
            high = min(9999, self.balance + self._high)
            if not low <= amount <= high:
                self._candidate = None
                self._failures += 1
                if self._failures >= 9:
                    raise RuntimeError(
                        f"资金异常跳变，已停止。上次确认 {self.balance}，"
                        f"按已记录操作预计 {low} 至 {high}，本次读到 {amount}。"
                        "请检查资金框或额外收支。")
                return None
        # Establish an initial balance, or a changed amount, with two
        # consecutive captures. A prior anomaly also forces fresh confirmation.
        if self.balance != amount or self._failures or self._low or self._high:
            if self._candidate is None or self._candidate[0] != amount:
                self._candidate = (amount, score, 1)
                return None
            score = min(score, self._candidate[1])
            if batch and self._candidate[2] < 2:
                # Require a third matching capture to settle a backlog.
                self._candidate = (amount, score, 2)
                return None
        if self._unsettled:
            # An ordinary purchase may account for part of a decrease.
            # Only the rest can retire unresolved refresh charges. Repeated
            # old pixels cannot convert them to confirmed free rerolls.
            other_cost = -self._low - self._reserve_clicks
            received = max(0, self.balance - amount - other_cost)
            for _ in range(min(received, len(self._unsettled))):
                self._unsettled.popleft()
            self._reserve_clicks = 0
            if self._unsettled and amount != self.balance and (other_cost or self._high):
                # A confirmed later transaction updates the balance display.
                # Retire old free rolls only after a full refresh response
                # window. A timeout or repeated unchanged frames alone cannot.
                cutoff = time.perf_counter() - RESERVE_SETTLE_SECONDS
                while self._unsettled and self._unsettled[0] <= cutoff:
                    self._unsettled.popleft()
        self.balance = amount
        self._candidate = None
        self._low = self._high = self._failures = 0
        return amount, score
