"""Read-only runtime monitor embedded in Workspace's scrolling content frame."""
from __future__ import annotations

from math import ceil, isfinite, floor, log10
import tkinter as tk

import adaptive_speed
from runtime_metrics import STAGES, WINDOW
from workspace_art import soften


INK, SECOND, LINE = '#162d43', '#536980', '#dce5ed'
NAV, MINT, HINT = '#112f44', '#61ebc4', '#bed6e6'
PAPER, TEAL, SOFT = '#ffffff', '#00776f', '#e3f6f1'
AMBER, WARNING = '#844609', '#fff1d8'
DASH = '—'


def number(value, digits=1, signed=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
        return DASH
    if not value:
        value = 0
    prefix = '+' if signed and value > 0 else ''
    return prefix + f'{value:,.{digits}f}'


def clock(seconds):
    if not isinstance(seconds, (float, int)) or not isfinite(seconds):
        return DASH
    minutes, sec = divmod(max(0, int(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    return f'{hours:02d}:{minute:02d}:{sec:02d}'


def _text(label, text):
    if label['text'] != text:
        label.configure(text=text)


def _speed(engine, strategy):
    speed = getattr(engine, 'speed', None)
    mode = getattr(speed, 'mode', None)
    if engine is None:
        mode = (strategy or {}).get('speed_mode', 'manual')
    selected = adaptive_speed.MODES.get(mode, DASH)
    actual = getattr(speed, 'label', None) or adaptive_speed.MODES.get(getattr(speed, 'level', ''), DASH)
    return selected, actual


def _ceiling(high):
    """Use a legible top tick without exaggerating a nearly flat series."""
    if high <= 1:
        return 1.
    unit = 10 ** floor(log10(high))
    return ceil(high / unit * 2) * unit / 2


class Trend:
    """Action sequence on the horizontal axis. No synthetic samples or interpolation."""
    def __init__(self, parent, app):
        self.app = app
        self.p = p = app.px
        self.data = ()
        self.count = 0
        self.stage = ''
        self.points = []
        self.hover = None
        self.canvas = c = tk.Canvas(parent, width=1, height=p(139), bd=0,
                                     highlightthickness=0, bg=PAPER)
        c.pack(fill='x', pady=(p(5), 0))
        c.bind('<Configure>', self._size)
        c.bind('<Motion>', self._point)
        c.bind('<Leave>', self._leave)

    def _size(self, event):
        if event.width > 1:
            self.draw()

    def set(self, stage, samples, count):
        series = tuple(samples or ())[-WINDOW:]
        if (stage, series, count) == (self.stage, self.data, self.count):
            return
        self.stage, self.data, self.count = stage, series, count
        self.draw()

    def draw(self):
        c, p, font = self.canvas, self.p, self.app.f_tiny
        w, h = c.winfo_width(), c.winfo_height()
        if w <= p(120) or h <= p(70):
            return
        c.delete('all')
        self.points = []
        top, bottom, right = p(14), h - p(27), w - p(9)
        if not self.data:
            c.create_rectangle(0, p(5), w, h-p(6), width=0, fill='#f4f8fb')
            c.create_text(w/2, h/2, text=f'暂无{self.stage}耗时记录', fill=SECOND,
                          font=self.app.f_body)
            return
        high = _ceiling(max(self.data))
        labels = [f'{v:g}' for v in (high, high / 2, 0)]
        left = max(font.measure(s) for s in labels) + p(16)
        for k, label in enumerate(labels):
            y = top + (bottom-top)*k/2
            c.create_line(left, y, right, y, fill=LINE, dash=(4, 4) if k < 2 else ())
            c.create_text(left-p(10), y, text=label, font=font, fill=SECOND, anchor='e')
        total = len(self.data)
        first = self.count - total + 1
        for i, ms in enumerate(self.data):
            x = left + (right-left)*i/(total-1) if total > 1 else right
            self.points.append((x, bottom-(bottom-top)*ms/high))
        if total > 1:
            c.create_polygon([(left,bottom), *self.points, (right,bottom)], fill=SOFT, outline='')
            c.create_line(self.points, fill=TEAL, width=p(2), capstyle='round', joinstyle='round')
            c.create_text(left, h-p(4), text=f'第 {first:,} 次', fill=SECOND, font=font, anchor='sw')
        x, y = self.points[-1]
        r = p(4)
        c.create_oval(x-r, y-r, x+r, y+r, fill=TEAL, outline=PAPER, width=p(1))
        c.create_text(right, h-p(4), text=f'第 {self.count:,} 次  ·  最新',
                      fill=TEAL, font=font, anchor='se')
        self._tip()

    def _point(self, event):
        self.hover = event.x
        self._tip()

    def _leave(self, _event):
        self.hover = None
        self.canvas.delete('tip')

    def _tip(self):
        c, p = self.canvas, self.p
        c.delete('tip')
        if self.hover is None or not self.points:
            return
        i = min(range(len(self.points)), key=lambda j:abs(self.points[j][0]-self.hover))
        x, y = self.points[i]
        seq = self.count - len(self.data) + i + 1
        label = f'第 {seq:,} 次    {number(self.data[i], 2)} 毫秒'
        font = self.app.f_button
        tw = font.measure(label) + p(20)
        th = font.metrics('linespace') + p(10)
        l = min(max(0, x - tw/2), c.winfo_width()-tw)
        t = y - th - p(10) if y > th+p(12) else y+p(10)
        c.create_line(x, p(8), x, c.winfo_height()-p(27), fill=TEAL, dash=(2, 3), tags='tip')
        r = p(4)
        c.create_oval(x-r, y-r, x+r, y+r, fill=NAV, outline=PAPER, tags='tip')
        c.create_rectangle(l, t, l+tw, t+th, fill=NAV, width=0, tags='tip')
        c.create_text(l+tw/2, t+th/2, text=label, font=font, fill=PAPER, tags='tip')


class Panel:
    def __init__(self, parent, app):
        self.app, self.p = app, app.px
        p = self.p
        self.frame = tk.Frame(parent, bg=parent['bg'])
        self.frame.pack(fill='x')
        self.stage = '刷新'
        self.data = {}
        self._compact = None
        self._pact_names = ()
        self.buttons, self.rows, self.pact_rows = {}, {}, {}
        self._header()
        self._performance()
        self.pair = tk.Frame(self.frame, bg=self.frame['bg'])
        self.pair.pack(fill='x')
        self.funds = self._card(PAPER, self.pair)
        self.health = self._card(PAPER, self.pair)
        self._efficiency()
        self._condition()
        self._pacts()
        self.frame.bind('<Configure>', self._resize)
        self._arrange(p(920))
        self.update()

    def _card(self, color=PAPER, container=None):
        outer = tk.Frame(container or self.frame, bg=color)
        if container is None:
            outer.pack(fill='x', pady=(0, self.p(13)))
        soften(outer, self.p(12))
        inside = tk.Frame(outer, bg=color)
        inside.pack(fill='both', expand=True, padx=self.p(19), pady=self.p(15))
        return inside

    def _label(self, parent, text='', color=INK, font=None, anchor='w', **kwargs):
        return tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor=anchor,
                        font=font or self.app.f_body, justify='left', bd=0, padx=0, pady=0,
                        **kwargs)

    def _flow(self, parent, text='', color=SECOND, font=None):
        label = self._label(parent, text, color, font or self.app.f_small,
                            width=1, wraplength=self.p(420))
        def wrap(event):
            width = max(self.p(100), event.width - self.p(4))
            if abs(width - int(label['wraplength'])) > 2:
                label.configure(wraplength=width)
        label.bind('<Configure>', wrap)
        return label

    def _header(self):
        p, app = self.p, self.app
        card = self._card(NAV)
        self.status = self._flow(card, color=MINT, font=app.f_body_bold)
        self.status.pack(fill='x')
        self.summary = tk.Frame(card, bg=NAV)
        self.summary.pack(fill='x', pady=(p(12),0))
        self.kpis = []
        for title in ('有效时长', '刷新 / 分钟', '合成 / 分钟', '资金净变化'):
            cell = tk.Frame(self.summary, bg=NAV)
            self._label(cell, title, HINT, app.f_small).pack(fill='x')
            value = self._label(cell, DASH, MINT if len(self.kpis)==3 else PAPER, app.f_title)
            value.pack(fill='x', pady=(p(3),0))
            self.kpis.append(value)
        self.alert = tk.Frame(self.frame, bg=WARNING)
        self.warning = self._flow(self.alert, color=AMBER, font=app.f_body_bold)
        self.warning.pack(fill='x', padx=p(15), pady=p(10))

    def _performance(self):
        p, app = self.p, self.app
        card = self.performance = self._card()
        line = tk.Frame(card, bg=PAPER)
        line.pack(fill='x')
        self._label(line, '耗时趋势', font=app.f_section).pack(side='left')
        self.hint = self._flow(line)
        self.hint.configure(anchor='e', justify='right')
        self.hint.pack(side='right', fill='x', expand=True, padx=(p(6),0))
        tabs = tk.Frame(card, bg=PAPER)
        tabs.pack(fill='x', pady=(p(10),0))
        for i, stage in enumerate(STAGES):
            tabs.columnconfigure(i, weight=1, uniform='button')
            button = tk.Button(tabs, text=stage, font=app.f_button, bg='#edf3f7',
                               fg=INK, relief='flat', overrelief='flat', bd=0, width=1,
                               activebackground='#dae9f1', activeforeground=TEAL, cursor='hand2',
                               takefocus=True, highlightthickness=p(1), highlightcolor=TEAL,
                               highlightbackground=PAPER, pady=p(5),
                               command=lambda s=stage:self.select(s))
            button.grid(row=0, column=i, sticky='ew', padx=(0 if not i else p(4), 0))
            self.buttons[stage] = button
        self.trend = Trend(card, app)
        block = tk.Frame(card, bg=PAPER)
        block.pack(fill='x', pady=(p(6),0))
        self.columns = self._row(block, ('环节', '最新', '全程平均', '中位数', 'P95', '累计次数'), True)
        for stage in STAGES:
            self.rows[stage] = self._row(block, (stage, DASH, DASH, DASH, DASH, DASH))
        self._flow(card, f'单位为毫秒。趋势、中位数和 P95 取最近 {WINDOW} 次。约 95% 的耗时不超过 P95。').pack(fill='x', pady=(p(7),0))

    def _row(self, parent, cells, head=False):
        p = self.p
        row = tk.Frame(parent, bg='#f0f5f8' if head else PAPER)
        row.pack(fill='x')
        labels = []
        for i, text in enumerate(cells):
            row.columnconfigure(i, weight=1, uniform='values')
            lab = self._label(row, text, SECOND if head else INK,
                              self.app.f_small if head else self.app.f_body,
                              'e' if i else 'w')
            lab.grid(row=0, column=i, sticky='ew', padx=p(5), pady=p(5))
            labels.append(lab)
        tk.Frame(parent, bg=LINE, height=1).pack(fill='x')
        return labels

    def _efficiency(self):
        p, app = self.p, self.app
        b = self.funds
        self._label(b, '资金收支', font=app.f_section).pack(fill='x')
        self.balance = self._flow(b, color=INK)
        self.balance.pack(fill='x', pady=(p(4), p(6)))
        self._row(b, ('范围', '累计增加', '净变化'), True)
        self.balance_rows = [self._row(b, (s, DASH, DASH)) for s in ('全程', '经济组')]
        self.econ_time = self._flow(b)
        self.econ_time.pack(fill='x', pady=(p(9),0))
        self.fund_note = self._flow(b)
        self.fund_note.pack(fill='x', pady=(p(4),0))

    def _condition(self):
        p, app = self.p, self.app
        b = self.health
        top = tk.Frame(b, bg=PAPER)
        top.pack(fill='x', pady=(0,p(6)))
        self._label(top, '运行健康', font=app.f_section).pack(side='left')
        self.badge = self._label(top, color=TEAL, font=app.f_button)
        self.badge.pack(side='right')
        self.condition = []
        for t in ('进程内存', '较预热后变化', '连续异常', '未刷新或成交', '未确认收益或进展'):
            row = tk.Frame(b, bg=PAPER)
            row.pack(fill='x', pady=p(2))
            self._label(row, t, SECOND, app.f_small).pack(side='left')
            v = self._label(row, DASH, font=app.f_body_bold)
            v.pack(side='right')
            self.condition.append(v)
        self._flow(b, '等待前台和交易期间暂停两项计时。').pack(fill='x', pady=(p(6),0))

    def _pacts(self):
        p, app = self.p, self.app
        b = self._card()
        self._label(b, '盟约增长', font=app.f_section).pack(fill='x')
        self.pact_box = tk.Frame(b, bg=PAPER)
        self.pact_box.pack(fill='x', pady=(p(9),0))
        self.pact_note = self._flow(b)
        self.pact_note.pack(fill='x', pady=(p(5),0))

    def _resize(self, event):
        self._arrange(event.width)

    def _arrange(self, width):
        p = self.p
        compact = width < max(p(752), self.app.f_body.measure('测')*45)
        if compact == self._compact:
            return
        self._compact = compact
        cols = 2 if compact else 4
        for i,v in enumerate(self.kpis):
            self.summary.columnconfigure(i, weight=int(i<cols), uniform='kpi' if i<cols else '')
            v.master.grid(row=i//cols, column=i%cols, sticky='ew', pady=(p(7) if i>=cols else 0,0))
        self.pair.columnconfigure(0, weight=1, uniform='panel')
        self.pair.columnconfigure(1, weight=0 if compact else 1, uniform='' if compact else 'panel')
        self.funds.master.grid(row=0, column=0, sticky='nsew', padx=(0,0 if compact else p(6)), pady=(0,p(13)))
        self.health.master.grid(row=int(compact), column=int(not compact), sticky='nsew',
                                padx=(0 if compact else p(6),0), pady=(0,p(13)))

    def select(self, stage):
        if stage not in STAGES:
            return
        self.stage = stage
        self._timings()

    def _timings(self):
        timings = self.data.get('timings', {})
        for stage in STAGES:
            picked = stage==self.stage
            button = self.buttons[stage]
            bg = TEAL if picked else '#edf3f7'
            if button['bg']!=bg:
                button.configure(bg=bg, fg=PAPER if picked else INK)
            info = timings.get(stage, {})
            cells = self.rows[stage]
            face = SOFT if picked else PAPER
            if cells[0].master['bg']!=face:
                cells[0].master.configure(bg=face)
                for label in cells:
                    label.configure(bg=face, fg=TEAL if picked else INK)
            for lab, key in zip(cells[1:], ('last_ms','mean_ms','p50_ms','p95_ms','count')):
                _text(lab, number(info.get(key), 0 if key=='count' else 1))
        active = timings.get(self.stage, {})
        samples = active.get('recent_ms') or ()
        count = active.get('count') or len(samples)
        hint = f'{self.stage}   ·   最近 {len(samples)} 次   ·   毫秒' if samples else '每次操作完成后记录耗时'
        _text(self.hint, hint)
        self.trend.set(self.stage, samples, count)

    def _growth(self):
        pacts = self.data.get('pacts', {})
        # Updating existing labels keeps the parent page's scroll position stable.
        keys = tuple(pacts)
        if keys != self._pact_names:
            for child in self.pact_box.winfo_children():
                child.destroy()
            self._pact_names = keys
            self.pact_rows = {}
            if keys:
                self._row(self.pact_box, ('盟约', '起始', '当前', '增加', '每分钟'), True)
                for name in keys:
                    self.pact_rows[name] = self._row(self.pact_box, (name,DASH,DASH,DASH,DASH))
                    self.pact_rows[name][3].configure(fg=TEAL)
        for key, row in self.pact_rows.items():
            entry = pacts[key]
            for lab, name in zip(row[1:], ('start','current','gain','per_min')):
                value = entry.get(name) if name != 'per_min' or self.data.get('elapsed') else None
                _text(lab, number(value, 2 if name=='per_min' else 0, name=='gain'))
        _text(self.pact_note, '按有效运行时间计算每分钟新增层数。' if keys else '还没有已确认的盟约读数。')

    def _render(self, mode, speed, issue=''):
        p = self.p
        d = self.data
        h = d.get('health') or {}
        if h.get('state') == '已停止':
            mode = '上次运行'
        history = mode=='上次运行'
        state = '已停止' if history else h.get('state','等待数据')
        if mode=='尚未运行':
            state = '开始后记录'
        _text(self.status, f'{mode}  ·  {state}       速度设置  {speed[0]}     当前档位  {speed[1]}' if not history
              else f'上次运行  ·  已停止       速度设置  {speed[0]}     结束档位  {speed[1]}')
        elapsed = d.get('elapsed')
        values = [clock(elapsed), number(d.get('refresh_per_min')) if elapsed else DASH,
                  number(d.get('merge_per_min'), 2) if elapsed else DASH, number(d.get('net'), 0, True)]
        for lab, value in zip(self.kpis, values):
            _text(lab, value)
        alerts = list(h.get('alerts') or ())
        if issue:
            alerts.insert(0, issue)
        if alerts:
            prefix = '上次运行提示' if history else '请留意'
            _text(self.warning, prefix + '\n' + '\n'.join(alerts))
            if not self.alert.winfo_manager():
                self.alert.pack(fill='x', before=self.performance.master, pady=(0,p(13)))
        elif self.alert.winfo_manager():
            self.alert.pack_forget()
        self._timings()
        start, end = number(d.get('funds_start'),0), number(d.get('funds_current'),0)
        caption = '结束余额' if history else '当前余额'
        _text(self.balance, f'起始余额  {start}      {caption}  {end}')
        for labels, key in zip(self.balance_rows, ('','economy_')):
            _text(labels[1], number(d.get(key+'income'), 0))
            _text(labels[2], number(d.get(key+'net'), 0, True))
        _text(self.econ_time, '经济组有效时长   ' + clock(d.get('economy_elapsed')))
        note = '累计增加只加总已确认的上涨金额。净变化包含支出。'
        if d.get('funds_count') == 1:
            note = '仅确认一笔余额，无法计算收入与净变化。'
        elif d.get('funds_count') == 0 or not d:
            note = '至少需要两笔已确认的余额才能计算变化。'
        elif d.get('economy_funds_count') and d.get('economy_net') is None:
            note = '经济组需在同一阶段内至少确认两笔余额。'
        _text(self.fund_note, note)
        badge = f'{len(alerts)} 条提示' if alerts else '暂无提示' if h else '等待数据'
        _text(self.badge, badge)
        self.badge.configure(fg=AMBER if alerts else TEAL if h else SECOND)
        measures = []
        for k in ('memory_mb','growth_mb'):
            v = number(h.get(k), 1, k=='growth_mb')
            measures.append(v+' MiB' if v!=DASH else DASH)
        measures.extend((number(h.get('errors'),0), clock(h.get('stalled_s')),clock(h.get('idle_s'))))
        for lab, value in zip(self.condition, measures):
            _text(lab, value)
        self._growth()

    def capture(self, engine):
        """Read once per tick. Do not consume warnings or call the automation backend."""
        speed = _speed(engine, getattr(self.app, 'strategy', None))
        metrics = getattr(engine, 'metrics', None)
        data = metrics.snapshot() if metrics is not None else {}
        if not isinstance(data, dict):
            data = {}
        return data, speed

    def update(self):
        app = self.app
        engine = getattr(app, 'engine', None)
        previous = getattr(app, 'last_engine215', None)
        mode = '本次运行' if engine is not None else '上次运行' if previous is not None else '尚未运行'
        try:
            # The monitor can be hidden for several runs. Object addresses can be
            # reused, so read the selected run's frozen snapshot on each update.
            self.data, speed = self.capture(engine if engine is not None else previous)
            self._render(mode, speed)
        except (AttributeError, TypeError, KeyError, ValueError, RuntimeError, OSError, OverflowError):
            # A read-only monitor must never turn a transient metrics failure into a stop request.
            self.data = {}
            self._render(mode, (DASH,DASH), '暂时无法读取监测数据，下次更新时重试。')


def build(parent, app):
    """Pack the monitor into the already scrollable Workspace page."""
    return Panel(parent, app)
