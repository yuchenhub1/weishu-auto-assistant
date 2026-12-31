"""Per-run balance checks. Never relearn an implausible value by repetition."""
from math import isfinite
from numbers import Integral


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

    def _record(self, low, high):
        self._candidate = None
        if self.balance is not None:
            self._low += low
            self._high += high

    def refresh(self):
        self._record(-1, 0)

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
        if reading is None:
            self._candidate = None
            return None
        amount, score = reading
        if (not isinstance(amount, Integral) or not 0 <= amount <= 9999
                or not isfinite(score) or score <= 0):
            self._candidate = None
            return None
        amount = int(amount)
        if self.balance is not None:
            low = max(0, self.balance + self._low)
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
                self._candidate = (amount, score)
                return None
            score = min(score, self._candidate[1])
        self.balance = amount
        self._candidate = None
        self._low = self._high = self._failures = 0
        return amount, score
