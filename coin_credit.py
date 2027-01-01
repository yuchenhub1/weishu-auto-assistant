"""Balance evidence for one identified coin after its slot has disappeared."""
from numbers import Integral


def _amount(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value <= 9999


class Credit:
    """The caller must independently check drag identity, slot and shop state."""
    def __init__(self, base, *, after_unit=False):
        self.base = int(base) if _amount(base) else None
        self.after_unit = after_unit
        self.extended = False
        self.reset()

    def reset(self):
        self.previous = None
        self.stale = 0
        self.saw_base = False

    def waits(self):
        """Keep the normal two-frame path. Extend only for a stable old balance."""
        yield 0.
        for _ in range(9):
            yield .08
        # A lagging balance can stay unchanged past 720 ms. Never extend
        # endlessly for an invalid or alternating reading. The last candidate
        # still needs its own independent confirmation.
        if self.saw_base:
            self.extended = True
            for _ in range(10):
                yield .08 if self.previous is not None else .12
            if self.previous is not None:
                yield .08

    def observe(self, value):
        # A +1 followed by +2 may be a rolling counter. Wait until the
        # *same* valid balance appears on consecutive independent captures.
        if self.base is not None and _amount(value) and int(value)==self.base:
            self.stale += 1
            if self.stale >= 2:
                self.saw_base = True
            self.previous = None
            return False
        self.stale = 0
        if self.base is None or not _amount(value) or int(value) - self.base not in (1, 2):
            self.reset()
            return False
        # If the previous coin was observed at +1 it could still be rolling
        # towards +2. An immediate +1 on the next, newly covered slot is
        # ambiguous. Require either a complete +2 step or an intervening pair
        # of unchanged balances captured after the new release.
        if self.after_unit and value==self.base+1 and not self.saw_base:
            self.previous = None
            return False
        confirmed = self.previous == value
        self.previous = int(value)
        return confirmed
