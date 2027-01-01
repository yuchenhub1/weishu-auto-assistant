"""Selection guards and bounded observation of late transaction feedback."""
import time

import cv2
import numpy as np

import coin_feedback
import reward_bench as bench
import sale_identity
import viewport


def feedback_delays(count, period=.12, *, extend=True):
    """Preserve the fast path. Only wait longer for unconfirmed transactions.

    Stop, focus, inventory and two-frame checks remain at the call site. Never
    send another input from here. Count actual recognition time against the
    extra budget, and bound the poll count even with a mocked or stalled clock.
    """
    started = time.perf_counter()
    for _ in range(count):
        yield period
    if extend:
        scheduled = count * period
        # Schedule through the three-second boundary. This provides one last
        # independent confirmation for a reply just before the boundary.
        while max(scheduled, time.perf_counter() - started) < 3. - 1e-6:
            scheduled += .15
            yield .15


def after_selection(engine,cfg,layout,baseline,expected):
    """True only means start independent verification. Never authorizes an input."""
    import core
    stop=engine._stop_event
    fallback=max(cfg.sell_after_select_ms,1000)/1000.
    if (not engine.session or layout is None or baseline is None or not expected
            or expected=='未知' or cfg.sell_after_select_ms!=1000):
        return not stop.wait(fallback)
    # Animation can reveal the name while the camera is still panning.
    # Never sample before 425 ms. A second observation at 500 ms or later
    # must show the same name and minimal motion in the actual bench.
    last=None
    elapsed=0.
    for t in (.425,.5,.62,.76):
        if stop.wait(t-elapsed) or not engine._reward_guard(cfg,layout):
            return False
        elapsed=t
        frame=viewport.Frame(engine.backend,layout)
        if not engine._reward_guard(cfg,layout):
            return False
        region=engine.screen_geometry()[0]
        if core.reward_pending(frame.grab(region)) or any(coin_feedback.interaction(frame.rgb)):
            last=None
            continue
        info=sale_identity.inspect(frame.rgb)
        if info.name and info.name!=sale_identity.canonical(expected):
            break
        if not info.name:
            last=None
            continue
        row=layout.capture(frame)
        if not bench.selection_changed(baseline,row):
            last=None
            continue
        if last is not None and np.mean(cv2.absdiff(last,row.gray)>32)<.06:
            return engine._reward_guard(cfg,layout)
        last=row.gray.copy()
    return not stop.wait(fallback-elapsed)

