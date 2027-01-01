"""Local, read-only review of completed shop refreshes.

Only shop strips already captured by the engine enter this module. The worker
has no backend, no inventory mutations and no ability to veto a refresh.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from html import escape
from numbers import Integral
import os
from pathlib import Path
from queue import Empty, Full, LifoQueue, Queue
import re
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

import game_ui
import shop_names
import shop_prices
import shop_recovery


_MAX_REPORTS = 30
_MAX_BYTES = 64 * 1024**2
_MAX_QUEUE = 3
_REPORT = re.compile(r"miss-\d{20}-[a-f0-9]{12}\.html")
_MARKER = b"<!-- shop-miss-review:v1 -->\n"
_WRITE_LOCK = Lock()


@dataclass(frozen=True)
class _Refresh:
    stamp: datetime
    started: float
    number: int
    before: np.ndarray
    previous: np.ndarray | None
    keys: tuple[str, ...]
    bought: frozenset[int]
    funds: int | None
    reserve: int
    full: bool
    percent: int = 90


@dataclass(frozen=True)
class _Evidence:
    key: str
    name: float
    pact: float
    strip: float
    strokes: float
    variant: str

    @property
    def score(self):
        return min(self.name, self.pact, self.strip)


def _valid(shot):
    return (isinstance(shot, np.ndarray) and shot.ndim == 3 and shot.shape[2] == 3
            and shot.dtype == np.uint8 and shot.nbytes <= 6 * 1024**2
            and shot.shape[1] >= 480 and 3 <= shot.shape[1] / max(shot.shape[0], 1) <= 7)


def _signature(shot):
    # Only an inexpensive retry filter on the click thread. Before reporting,
    # the worker repeats the check with the normal area-averaged signature.
    return cv2.cvtColor(cv2.resize(shot, (120, 36), interpolation=cv2.INTER_LINEAR),
                        cv2.COLOR_RGB2GRAY)


def _same_card(before, after, slot):
    # A cursor can hide the name while the price and portrait remain intact.
    # Check only this cell: adjacent purchases can change the row signature.
    h, w = before.shape[:2]
    left, right = round(slot*w/6), round((slot+1)*w/6)
    delta = cv2.absdiff(before[:, left:right], after[:, left:right])
    same = cv2.inRange(delta, (0, 0, 0), (21, 21, 21))
    header = same[:round(h*.67)]
    return (cv2.countNonZero(header) >= header.size*.92
            and cv2.countNonZero(same) >= same.size*.89)


def _plane(shot):
    # Infer the scale from the six-card strip itself, independent of the
    # engine thread's UI context. Never normalize the original stored evidence.
    h, w = shot.shape[:2]
    if w != 1313:
        shot = cv2.resize(shot, (1313, round(h * 1313 / w)))
    return shop_names.plane(shot[-180:])


def _corr(first, second):
    # The location is already known. A normalized dot product avoids an
    # entire template-search transform for a single aligned pair of patches.
    a = first.astype(np.float32).ravel()
    b = second.astype(np.float32).ravel()
    a -= cv2.mean(a)[0]
    b -= cv2.mean(b)[0]
    norm = cv2.norm(a) * cv2.norm(b)
    return min(1., float(a @ b) / norm) if norm else 0.


def _ink(image):
    return cv2.subtract(image, cv2.GaussianBlur(image, (11, 11), 2.3))


@lru_cache(maxsize=64)
def _references(key):
    # No purchase heatmaps, shortlisted peaks, or cached live scores. In the
    # audit, locate the actual name at full resolution, then read the pact
    # ABOVE that precise name. A slot cannot borrow its neighbour's pact.
    refs = shop_names.load()
    video = '录像_' + key.partition('_')[2]
    result = []
    for k in dict.fromkeys((video, key)):
        if k not in refs:
            continue
        text = shop_names.plane(refs[k][:, :111])
        result.append((text, (
            ('原字形', text), ('平滑', cv2.GaussianBlur(text, (7, 7), 1.5)),
            ('亮部截断', np.minimum(text, 80)), ('暗部截断', np.maximum(text, 115)),
            ('加粗', cv2.dilate(text, np.ones((3, 3), np.uint8))))))
    return result


def _match(area, key, slot):
    best = None
    start = round(slot * area.shape[1] / 6)
    left = max(0, start - 24)
    for text, variants in _references(key):
        h, w = text.shape
        window = area[h-35:, left+28:start+36+w]
        if window.shape[0] < 35 or window.shape[1] < w-28:
            continue
        heat = cv2.matchTemplate(window, text[-35:, 28:], cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(heat)
        if score < .66:
            continue
        crop = area[v:v+h, left+u:left+u+w]
        glyphs = crop[-35:, 28:]
        ink = _ink(glyphs)
        for kind, ref in variants:
            # Processed images need stronger evidence because smoothing may
            # make two short names look alike.
            floor = .84 if kind == '原字形' else .90
            name = _corr(glyphs, ref[-35:, 28:])
            if name < floor:
                continue
            pact = _corr(crop[:-40, :80], ref[:-40, :80])
            if pact < floor:
                continue
            strokes = _corr(ink, _ink(ref[-35:, 28:]))
            if strokes < .84:
                continue
            hit = _Evidence(key, name, pact, _corr(crop, ref), strokes, kind)
            if hit.score >= floor and (best is None or hit.score > best.score):
                best = hit
    return best


def _review(item, after):
    before = _plane(item.before)
    current = _plane(after)
    prior = _plane(item.previous) if item.previous is not None else None
    found = []
    for j in range(6):
        if j in item.bought:
            continue
        candidates = {}
        for key in item.keys:
            hit = _match(before, key, j)
            if hit is not None:
                name = key.partition('_')[2]
                if name not in candidates or candidates[name].score < hit.score:
                    candidates[name] = hit
        if not candidates:
            continue
        ranked = sorted(candidates.values(), key=lambda hit: -hit.score)
        hit = ranked[0]
        if len(ranked) > 1 and hit.score - ranked[1].score < .04:
            continue
        # Do not claim that a visible, still-available copy was lost.
        if _same_card(item.before, after, j) or _match(current, hit.key, j):
            continue
        x = (2*j+1) * item.before.shape[1] // 12
        cost = shop_prices.price(item.before, x)
        # Match the live policy. A reserve requires a verified price AND
        # balance. Without a reserve, an unreadable amount is inconclusive.
        if cost is None or item.funds is None:
            if item.reserve:
                continue
        elif item.funds - cost < item.reserve:
            continue
        if not found:
            if game_ui.cards_rising(item.before, item.percent):
                return []
            signature = shop_recovery._signature(item.before)
            if shop_recovery.same_deal(signature, shop_recovery._signature(after)):
                return []
            if prior is not None and (game_ui.cards_rising(item.previous, item.percent)
                    or not shop_recovery.same_deal(signature, shop_recovery._signature(item.previous))):
                prior = None
        earlier = _match(prior, hit.key, j) if prior is not None else None
        if earlier is None and hit.score < .91:
            continue
        found.append((j, hit, cost, earlier))
    return found


def _picture(title, rgb):
    ok, image = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError('商店局部图片编码失败')
    data = base64.b64encode(image).decode('ascii')
    return (f'<h2>{title}</h2><figure><img alt="{title}" src="data:image/png;base64,{data}">'
            '<figcaption>' + ''.join(f'<span>第 {j} 格</span>' for j in range(1, 7))
            + '</figcaption></figure>')


def _page(item, after, findings):
    page = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>疑似漏买复查</title><style>
body{background:#102131;color:#f1f7fa;font:16px/1.6 "Microsoft YaHei",sans-serif;
max-width:1450px;margin:28px auto;padding:0 4vw}h1{font-size:25px}h2{font-size:19px}
strong{color:#92e3ce}small,figcaption{color:#bbcfdf}figure{margin:0}
img{display:block;width:100%}figcaption{display:grid;grid-template-columns:repeat(6,1fr);
text-align:center}article{border-left:3px solid #f3bd62;padding-left:16px;margin:22px 0}
</style><body><h1>疑似漏买复查</h1>''',
            f'<small>{item.stamp:%Y-%m-%d %H:%M:%S}　刷新序号 {item.number}</small>',
            f'<p>刷新前资金 {item.funds if item.funds is not None else "未知"}，保留下限 {item.reserve}。'
            + ('备战区已满，仅复查可合成的第三张。' if item.full else '')
            + '只复查当时可选且未购买的格位。每张按刷新前资金单独判断。</p>']
    for j, hit, cost, earlier in findings:
        budget = item.funds is not None and cost is not None
        level = '高' if earlier and hit.score >= .90 and budget else '待核对'
        evidence = (f'较早一帧同格复核 {earlier.score:.3f}' if earlier
                    else '只有刷新前最后一帧提供了充分证据')
        if not budget:
            evidence += '。预算未知，无法确认当时能否买入'
        page.append(f'<article><strong>第 {j+1} 格　{escape(hit.key.partition("_")[2])}　'
                    f'价格 {cost if cost is not None else "未知"}　置信度 {level}（文字综合 {hit.score:.3f}）</strong><br>'
                    f'{hit.variant}匹配　姓名 {hit.name:.3f}　盟约 {hit.pact:.3f}　'
                    f'整条 {hit.strip:.3f}　笔画 {hit.strokes:.3f}<br>{evidence}。'
                    '刷新后的同格未再确认该卡。</article>')
    page.append('<p>相关分用于比较图像相似程度，不代表漏买概率。请对照原图核实遮挡、动画和实际购买条件。</p>')
    page.append(_picture('刷新前', item.before))
    page.append(_picture('刷新后', after))
    page.append('</body></html>')
    return ''.join(page).encode('utf-8')


def _owned(path):
    if (not _REPORT.fullmatch(path.name) or path.is_symlink()
            or path.is_junction() or not path.is_file()):
        return False
    try:
        with path.open('rb') as report:
            return report.read(len(_MARKER)) == _MARKER
    except OSError:
        return False


def _check_folders(paths):
    if any(p.is_symlink() or p.is_junction() for p in paths):
        raise OSError('复查目录不能是链接')


def _save(root, stamp, data):
    data = _MARKER + data
    if len(data) > _MAX_BYTES:
        raise OSError('复查报告过大')
    with _WRITE_LOCK:
        folder = root / '困难样本' / '漏买复查'
        directories = (root, folder.parent, folder)
        _check_folders(directories)
        folder.mkdir(exist_ok=True, parents=True)
        _check_folders(directories)
        path = folder / f'miss-{stamp:%Y%m%d%H%M%S%f}-{uuid4().hex[:12]}.html'
        # Never discard the last usable evidence to make room for a failed
        # write. A failed exclusive open must not remove an existing file.
        output = path.open('xb')
        try:
            with output:
                if output.write(data) != len(data):
                    raise OSError('复查报告写入不完整')
                output.flush()
                os.fsync(output.fileno())
        except Exception:
            _check_folders(directories)
            if not path.is_symlink() and not path.is_junction():
                path.unlink(missing_ok=True)
            raise
        _check_folders(directories)
        files = sorted(p for p in folder.glob('miss-*.html') if p != path and _owned(p))
        size = sum(p.stat().st_size for p in files) + len(data)
        while files and (len(files) >= _MAX_REPORTS or size > _MAX_BYTES):
            old = files.pop(0)
            _check_folders(directories)
            if not _owned(old):
                continue
            size -= old.stat().st_size
            old.unlink()
        return path


class Tracker:
    """One producer (engine) and one bounded worker, created only on demand."""

    def __init__(self, root, templates, *, enabled=True, log=None):
        self.root = Path(root) if enabled and root else None
        self.keys = tuple(getattr(t, 'shop_text', '') for t in templates)
        self.enabled = bool(self.root and any(self.keys))
        self.log = log
        self._pending = None
        self._jobs = Queue(_MAX_QUEUE)
        # Buffers re-enter this pool only after the worker has released the
        # complete pair. Never share a writable buffer with the capture API.
        self._free = LifoQueue(6)
        self._stop = Event()
        self._thread = None
        self.checked = self.saved = self.dropped = self.errors = 0

    def _message(self, text):
        try:
            if self.log:
                self.log(text)
        except Exception:
            pass

    def _error(self, exc):
        self.errors += 1
        if self.errors == 1:
            self._message(f'漏买复查未能完成，已跳过这次记录（{type(exc).__name__}）。')

    def _copy(self, image):
        try:
            buf = self._free.get_nowait()
            self._free.task_done()
        except Empty:
            buf = None
        if buf is None or buf.shape != image.shape:
            return image.copy()
        np.copyto(buf, image)
        return buf

    def _release(self, item, after=None):
        if item is not None and not self._stop.is_set():
            for rgb in (item.before, item.previous, after):
                if rgb is not None:
                    try:
                        self._free.put_nowait(rgb)
                    except Full:
                        break

    def reset(self):
        self._release(self._pending)
        self._pending = None

    def refreshed(self, shot, eligible, bought_slots, funds, reserve, counts, full,
                  *, previous=None, number=0):
        """Called after a real refresh click with the unmasked pre-click strip."""
        self.reset()
        if not self.enabled or self._stop.is_set():
            return
        try:
            if (not _valid(shot) or not isinstance(reserve, Integral) or reserve < 0
                    or (funds is None and reserve)
                    or (funds is not None and (not isinstance(funds, Integral) or funds < reserve))):
                return
            keys = tuple(dict.fromkeys(self.keys[i] for i in eligible
                                       if self.keys[i] and (not full or counts.get(i) == 2)))
            bought = frozenset(bought_slots)
            if not keys or len(bought) >= 6:
                return
            prior = (self._copy(previous) if _valid(previous) and previous.shape == shot.shape
                     and not np.shares_memory(previous, shot) else None)
            setting = game_ui.active.get()
            self._pending = _Refresh(datetime.now(), monotonic(), int(number), self._copy(shot),
                                     prior, keys, bought, funds, int(reserve), bool(full),
                                     setting[0] if setting else 90)
        except Exception as exc:
            self._error(exc)

    def observe(self, shot):
        """Attach the next confirmed normal shop, ignoring unchanged retries."""
        item = self._pending
        if item is None or self._stop.is_set():
            return
        try:
            if (monotonic() - item.started > 4 or not _valid(shot)
                    or item.before.shape != shot.shape):
                self.reset()
                return
            after = _signature(shot)
            if cv2.meanStdDev(after)[1][0, 0] < 5:
                return
            # A real deal change alters more than a few pixels. The worker
            # validates the detailed signature before emitting any finding.
            diff = cv2.absdiff(_signature(item.before), after)
            if cv2.countNonZero(cv2.compare(diff, 27, cv2.CMP_GT)) < 64:
                return
            # With adaptation off a partial row can still be declared stable.
            # Keep the pre-click evidence until a settled shop arrives.
            if game_ui.cards_rising(shot, item.percent):
                return
            self._pending = None
            if self._thread is None:
                thread = Thread(target=self._run, name='shop-review', daemon=True)
                thread.start()
                self._thread = thread
            if self._jobs.full():
                raise Full
            self._jobs.put_nowait((item, self._copy(shot)))
        except Full:
            self._release(item)
            self.dropped += 1
            if self.dropped == 1:
                self._message('漏买复查队列已满，本次跳过。')
        except Exception as exc:
            self.reset()
            self._error(exc)

    def _run(self):
        while not self._stop.is_set() or not self._jobs.empty():
            try:
                item, after = self._jobs.get(timeout=.08)
            except Empty:
                continue
            try:
                findings = _review(item, after)
                self.checked += 1
                if findings:
                    _save(self.root, item.stamp, _page(item, after, findings))
                    self.saved += 1
                    labels = '、'.join(f'第 {j+1} 格{hit.key.partition("_")[2]}'
                                      for j, hit, _, _ in findings)
                    unknown = item.funds is None or any(cost is None for _, _, cost, _ in findings)
                    note = '（预算未知，需核对）' if unknown else ''
                    self._message(f'刷新 #{item.number} 疑似漏买 {labels}{note}，已保存到本机「困难样本/漏买复查」。')
            except Exception as exc:
                self._error(exc)
            finally:
                self._release(item, after)
                self._jobs.task_done()
                del item, after

    def close(self, timeout=.8):
        self._stop.set()
        self.reset()
        if self._thread is not None:
            self._thread.join(timeout)
        self._free = LifoQueue(6)
