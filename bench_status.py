"""Immutable inventory observations and the ten-slot protection page."""
from dataclasses import dataclass, replace
import tkinter as tk

import slot_protection
import workspace_art


@dataclass(frozen=True, slots=True)
class Slot:
    number: int
    state: str = 'waiting'
    name: str = ''
    purchased: bool = False
    elite: bool = False
    manual: bool = False
    inherited: bool = False
    previous: bool = False
    kept_reward: bool = False

    @property
    def protected(self):
        return self.manual or self.inherited or self.previous or self.kept_reward


_WAITING = tuple(Slot(i) for i in range(1, 11))


def _numbers(strategy):
    return frozenset(slot_protection.numbers(strategy))


def snapshot(session):
    """Called on the engine thread. Never retain a live ledger or image."""
    row = getattr(session, 'row', None)
    manual = _numbers(getattr(session, 'opt', {}))
    protected = getattr(session, 'protected', ())
    rewards = getattr(session, 'kept_rewards', ())
    purchased = getattr(session, 'purchased_slots', None)
    ordinary = getattr(session, 'ordinary', ())
    elites = getattr(session, 'elites', ())
    slots = getattr(session, 'slots', {})
    result = []
    for i in range(10):
        occupied = row is not None and i in row.occupied
        state = ('waiting' if row is None else 'occupied' if occupied else
                 'empty' if i in row.empty else 'unknown')
        name = slots.get(i) if occupied else ''
        fixed = i+1 in manual
        kept = occupied and i in rewards and i not in elites
        inherited = occupied and i in elites and i in protected and not fixed
        bought = (i in purchased if purchased is not None else
                  i == getattr(session, 'new_slot', None) and i in ordinary)
        result.append(Slot(i+1, state, name if name and name != '未知' else '',
                           purchased=occupied and bought and not kept, elite=occupied and i in elites,
                           manual=fixed, inherited=inherited, kept_reward=kept,
                           previous=occupied and i not in ordinary and i not in elites
                           and not (fixed or inherited or bought or kept)))
    return tuple(result)


def set_protection(app, number, enabled):
    """Use the normal configuration transaction, including its file conflict check."""
    if app._is_busy_ui():
        raise ValueError('请先停止运行，再修改保护格位。')
    if type(number) is not int or not 1 <= number <= 10 or type(enabled) is not bool:
        raise ValueError('无效的保护格位或开关。')
    old = app.strategy
    current = _numbers(old)
    updated = current | {number} if enabled else current - {number}
    if current == updated:
        return
    app.strategy = dict(old, protected_slots=sorted(updated))
    try:
        if not app._save_config_silent():
            raise OSError('保护设置未能保存，已恢复原设置。')
    except Exception:
        app.strategy = old
        raise


_INK, _SECOND, _TEAL, _AMBER = '#162d43', '#536980', '#00776f', '#915209'
_PAPER, _NAV, _LINE = '#ffffff', '#102b40', '#dce5ed'


def _description(slot):
    """Short map label, detail, ink and background for a confirmed observation."""
    if slot.state == 'waiting':
        return '—', '等待识别', _SECOND, '#eef3f7'
    if slot.state == 'empty':
        return '空', '空位', _SECOND, '#eef3f7'
    if slot.state == 'unknown':
        return '未知', '占用未确认', _AMBER, '#fff3dc'
    tags = []
    if slot.manual:
        tags.append('格位保护')
    if slot.kept_reward:
        tags.append('保留奖励')
    if slot.purchased:
        tags.append('本次购买')
    if slot.elite:
        tags.append('已确认精锐')
    if not slot.name:
        tags.append('姓名未确认')
    if slot.inherited and not slot.manual:
        tags.append('继承保护')
    elif slot.previous and not slot.manual:
        tags.append('旧牌保护')
    detail = '\n'.join(tags) or '普通牌'
    if slot.elite:
        return '精锐', detail, '#775000', '#ffedbe'
    if slot.kept_reward:
        return '奖励', detail, '#603c93', '#eee7ff'
    if not slot.name:
        return '未知', detail, _AMBER, '#fff3dc'
    if slot.purchased:
        return '购入', detail, _TEAL, '#d9f7ee'
    if slot.protected:
        return '保护', detail, '#275a97', '#e0edff'
    return '普通', detail, _INK, '#e1eaf2'


def _wrap(label, padding):
    def fit(event):
        width = max(32, event.width - padding)
        if abs(int(label['wraplength']) - width) > 2:
            label.configure(wraplength=width)
    label.bind('<Configure>', fit)
    return label


class Panel:
    def __init__(self, parent, app):
        self.app = app
        self._last = None
        self._switches = None
        self._pointed = None
        self._focused = None
        self._error = ''
        self._saved = ''
        self.cells = []
        self.variables = []
        self.buttons = []
        p = app.px
        self.frame = tk.Frame(parent, bg='#eef3f7')
        self.frame.pack(fill='x')

        def sheet(bg):
            outer = tk.Frame(self.frame, bg=bg)
            outer.pack(fill='x', pady=(0, p(13)))
            workspace_art.soften(outer, p(12))
            inside = tk.Frame(outer, bg=bg)
            inside.pack(fill='x', padx=p(18), pady=p(16))
            return inside

        def label(box, text, font, fg=_INK, **kw):
            return tk.Label(box, text=text, bg=box['bg'], fg=fg, font=font,
                            bd=0, padx=0, pady=0, **kw)

        banner = sheet(_NAV)
        row = tk.Frame(banner, bg=_NAV)
        row.pack(fill='x')
        label(row, '备战区十格', app.f_section, _PAPER).pack(side='left')
        self.source = label(row, '', app.f_small, '#9cebdc')
        self.source.pack(side='right')
        self.summary = _wrap(label(banner, '', app.f_small, '#c5dbe8',
                                   width=1, wraplength=p(440), anchor='w'), p(4))
        self.summary.pack(fill='x', pady=(p(5), p(13)))
        strip = tk.Frame(banner, bg=_NAV)
        strip.pack(fill='x')
        self.map = []
        for i in range(10):
            strip.columnconfigure(i, weight=1, uniform='bench')
            tile = tk.Button(strip, width=1, font=app.f_small, command=lambda j=i: self._toggle(j, True),
                             bg=_NAV, relief='flat', bd=0, padx=0, pady=0, takefocus=1,
                             activebackground='#c2f9eb', activeforeground=_INK,
                             highlightbackground=_NAV, highlightthickness=p(1), highlightcolor='#61ebc4')
            tile.grid(row=0, column=i, sticky='ew', padx=p(2), ipady=p(6))
            for event, attr, value in (('<Enter>', '_pointed', i), ('<Leave>', '_pointed', None),
                                       ('<FocusIn>', '_focused', i), ('<FocusOut>', '_focused', None)):
                tile.bind(event, lambda e, a=attr, v=value: self._highlight(a, v))
            if hasattr(app, '_register_config_widget'):
                app._register_config_widget(tile)
            self.map.append(tile)
        self.hint = _wrap(label(banner, '', app.f_small, '#c5dbe8', width=1,
                                wraplength=p(440), anchor='w', justify='left'), p(4))
        self.hint.pack(fill='x', pady=(p(9), 0))

        body = sheet(_PAPER)
        row = tk.Frame(body, bg=_PAPER)
        row.pack(fill='x')
        label(row, '逐格保护', app.f_section).pack(side='left')
        self.total = label(row, '', app.f_body_bold, _TEAL)
        self.total.pack(side='right')
        hint = _wrap(label(body, '手动保护格内的干员不自动出售或投币。合成的精锐在本轮继承保护，换位后仍有效。'
                           '\n关闭奖励出售时，普通奖励在本轮切组后仍保留。合成后，只有手动保护会传给精锐。',
                           app.f_small, _SECOND,
                           width=1, wraplength=p(480), anchor='w', justify='left'), p(4))
        hint.pack(fill='x', pady=(p(6), p(9)))
        grid = tk.Frame(body, bg=_PAPER)
        grid.pack(fill='x')
        for i in range(10):
            r, c = divmod(i, 5)
            grid.columnconfigure(c, weight=1, uniform='cards')
            cell = tk.Frame(grid, bg=_PAPER, highlightbackground=_LINE, highlightthickness=1)
            cell.grid(row=r, column=c, sticky='nsew', padx=p(3), pady=p(4))
            number = label(cell, f'第 {i+1} 格', app.f_small)
            number.pack(fill='x', ipady=p(4))
            var = tk.BooleanVar(master=cell)
            button = tk.Checkbutton(cell, text='保护', variable=var, takefocus=1,
                                    font=app.f_small, fg=_INK, bg=_PAPER, activebackground=_PAPER,
                                    disabledforeground=_SECOND, selectcolor=_PAPER, cursor='hand2',
                                    bd=0, highlightthickness=1, highlightbackground=_PAPER,
                                    highlightcolor=_TEAL, command=lambda j=i: self._toggle(j))
            button.pack(side='bottom', pady=(p(3), p(7)))
            if hasattr(app, '_register_config_widget'):
                app._register_config_widget(button)
            self.variables.append(var)
            self.buttons.append(button)
            name = _wrap(label(cell, '—', app.f_body_bold, width=1, wraplength=p(94)), p(5))
            name.pack(fill='x', pady=(p(8), p(2)))
            detail = _wrap(label(cell, '', app.f_small, width=1, wraplength=p(94)), p(5))
            detail.pack(fill='x', pady=(0, p(3)))
            self.cells.append((cell, number, name, detail))
        self.notice = _wrap(label(body, '', app.f_small, _SECOND, width=1, wraplength=p(470),
                                  anchor='w', justify='left'), p(4))
        self.notice.pack(fill='x', pady=(p(8), 0))
        self.update()

    def _highlight(self, attr, value):
        setattr(self, attr, value)
        self._hint()

    def _hint(self):
        if not self._last:
            return
        slots, busy, manual, error = self._last
        i = self._pointed if self._pointed is not None else self._focused
        if error or self._error:
            text, color = error or self._error, '#ffcf9b'
        elif i is None:
            text = ('运行中仅可查看。绿色圆点表示已开启手动保护。' if busy else
                    self._saved or '点击格位切换保护，修改自动保存。绿色圆点表示已开启手动保护。')
            color = '#c5dbe8'
        else:
            s = slots[i]
            title = s.name or {'empty': '空位', 'waiting': '等待识别'}.get(s.state, '未知')
            if s.kept_reward:
                title += '（保留奖励）'
            action = ('运行中仅可查看' if busy else
                      '点击取消手动保护' if i+1 in manual else '点击开启手动保护')
            current = '已开启' if i+1 in manual else '未开启'
            text = f'第 {i+1} 格　{title}　手动保护{current}　{action}'
            color = '#91eed1'
        self.hint.configure(text=text, fg=color)

    def _toggle(self, index, from_map=False):
        self._error = self._saved = ''
        try:
            # Checkbuttons flip their variable before the callback. Map buttons do not.
            enabled = self.variables[index].get()
            if from_map:
                enabled = not enabled
            set_protection(self.app, index+1, enabled)
            action = '开启' if enabled else '取消'
            self._saved = f'第 {index+1} 格已{action}手动保护，设置已保存。'
        except (ValueError, OSError, RuntimeError) as exc:
            self._error = f'第 {index+1} 格未修改。{exc}'
        finally:
            self._last = None
            self.update()

    def update(self):
        app = self.app
        busy = app._is_busy_ui()
        engine = getattr(app, 'engine', None)
        if engine is None and not busy:
            engine = getattr(app, 'last_engine215', None)
        slots = getattr(engine, 'bench_status', None)
        if slots is None:
            slots = getattr(getattr(engine, 'session', None), 'bench_status', None)
        if not (isinstance(slots, tuple) and len(slots) == 10
                and all(isinstance(s, Slot) for s in slots)):
            slots = _WAITING
        error = ''
        try:
            manual = _numbers(app.strategy)
        except ValueError as exc:
            manual, error = frozenset(), str(exc)
        if busy and slots is not _WAITING:
            # The running session holds the effective settings for this run.
            manual = frozenset(slot.number for slot in slots if slot.manual)
        switches = getattr(getattr(app, 'ui', None), 'switches', None)
        if isinstance(switches, (tuple, list)) and len(switches) == 2 and switches is not self._switches:
            self._switches = switches
            for button in self.buttons:
                button.configure(indicatoron=False, image=switches[0], selectimage=switches[1],
                                 compound='left', relief='flat', offrelief='flat', overrelief='flat')
        key = slots, busy, manual, error
        if key == self._last:
            return
        if self._last is not None:
            self._error = self._saved = ''
        self._last = key
        observed = any(s.state != 'waiting' for s in slots)
        stage = ('本次运行' if busy else '上次运行记录') if observed else (
            '等待识别' if busy else '尚无运行记录')
        self.source.configure(text='●  ' + stage, fg='#91eed1' if busy else '#c5dbe8')
        occupied = sum(s.state == 'occupied' for s in slots)
        empty = sum(s.state == 'empty' for s in slots)
        self.summary.configure(text=(
            f'占用 {occupied} 格      空位 {empty} 格      占用待核 {10-occupied-empty} 格'
            f'      已确认精锐 {sum(s.elite for s in slots)} 名' if observed else
            '识别到备战区后，这里会显示十格的最新记录。'))
        self.total.configure(text=f'手动保护   {len(manual)} / 10')
        self.notice.configure(text=error or self._error or self._saved or
            ('运行中仅可查看。停止后可修改保护格位。' if busy else
             '开关按格位生效，切换后自动保存。上次运行记录仅供参考。'),
            fg='#b51c39' if error or self._error else _TEAL if self._saved else _SECOND)
        self._hint()
        for i, slot in enumerate(slots):
            selected = i+1 in manual
            if not busy and slot.manual != selected:
                # Keep historical identities, but show the newly saved switch state.
                slot = replace(slot, manual=selected)
            tag, detail, ink, fill = _description(slot)
            mark = '● ' if selected else ''
            state = 'disabled' if busy or error else 'normal'
            tile_ink = '#006057' if selected else ink
            self.map[i].configure(text=f'{mark}{i+1:02d}\n{tag}', fg=tile_ink,
                                  bg='#97edd4' if selected else fill, disabledforeground=tile_ink,
                                  state=state, cursor='arrow' if busy or error else 'hand2')
            cell, number, name, info = self.cells[i]
            cell.configure(highlightbackground=_TEAL if selected else _LINE)
            number.configure(bg=fill, fg=ink)
            name.configure(text=slot.name or ('未知' if slot.state in ('occupied', 'unknown') else '—'))
            info.configure(text=detail, fg=ink)
            self.variables[i].set(selected)
            self.buttons[i].configure(state=state, fg=_TEAL if selected else _INK,
                                      cursor='arrow' if busy or error else 'hand2')


def build(parent, app):
    return Panel(parent, app)
