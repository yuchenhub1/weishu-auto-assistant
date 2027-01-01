"""Optional strategy settings. No edits take effect until the dialog saves."""
from copy import deepcopy
import re
import tkinter as tk
from tkinter import ttk, messagebox

import pacts

_FLAGS = {'last_chance': False, 'initial': False, 'recovery': True, 'samples': True}


def _number(raw, label, maximum=None):
    text = str(raw).strip() or '0'
    if not text.isdecimal() or len(text) > 9 or (maximum is not None and int(text) > maximum):
        valid = f'0 至 {maximum} 的整数' if maximum is not None else '非负整数'
        raise ValueError(f'「{label}」请填写{valid}，也可以留空。')
    return int(text)


def _settings(previous, values):
    data = deepcopy(previous)
    targets = {}
    for name in pacts.NAMES:
        goal = _number(values.get('targets', {}).get(name, ''), name, 999)
        if goal:
            targets[name] = goal
    data['targets'] = targets
    data['reserve'] = _number(values.get('reserve', ''), '保留资金')
    data['limit'] = _number(values.get('limit', ''), '连续刷新上限')
    names = re.split(r'[，,、\n]', values.get('priority', ''))
    data['priority'] = ','.join(dict.fromkeys(n.strip() for n in names if n.strip()))
    for key, default in _FLAGS.items():
        data[key] = bool(values.get(key, default))
    return data


def _commit(app, values):
    if app._is_busy_ui():
        raise ValueError('请先停止运行，再保存策略。')
    old = app.strategy
    app.strategy = _settings(old, values)
    try:
        if not app._save_config_silent():
            raise OSError('策略未能保存。请检查配置和目录写入权限。')
    except Exception:
        app.strategy = old
        raise


class StrategyDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.saved = False
        self.title('盟约目标与策略')
        self.transient(app.root)
        self.bind('<Escape>', lambda _e: self.destroy())
        values = deepcopy(app.strategy)
        self.targets = {name: tk.StringVar(self, str(values.get('targets', {}).get(name) or ''))
                        for name in pacts.NAMES}
        self.fields = {key: tk.StringVar(self, str(values.get(key, default)))
                       for key,default in [('reserve', 0), ('limit', 0), ('priority', '')]}
        self.fields.update({key: tk.BooleanVar(self, values.get(key, default))
                            for key,default in _FLAGS.items()})
        box = ttk.Frame(self, padding=app.px(14))
        box.pack(fill='both', expand=True)
        self.book = book = ttk.Notebook(box)
        book.pack(fill='both', expand=True)
        goals, money, safety = [ttk.Frame(book, padding=app.px(12)) for _ in range(3)]
        for panel, tab in zip((goals, money, safety), ('盟约目标', '购买与刷新', '保护与恢复')):
            book.add(panel, text='  '+tab+'  ')

        def info(parent, text):
            ttk.Label(parent, text=text, foreground='#455e72', justify='left',
                      wraplength=app.px(540)).pack(anchor='w', fill='x', pady=(3,9))

        def check(parent, key, text):
            tk.Checkbutton(parent,text=text,variable=self.fields[key],font=app.f_body_bold,
                           bg='#f1f5f9',activebackground='#f1f5f9',indicatoron=False,
                           image=app.ui.switches[0],selectimage=app.ui.switches[1],compound='left',
                           padx=app.px(5),selectcolor='#f1f5f9',offrelief='flat',relief='flat',bd=0,cursor='hand2').pack(anchor='w',pady=(app.px(6),0))

        info(goals, '填写希望达到的总层数（1 至 999）。留空或填 0 表示不指定。全部留空时，按原有名单购买。')
        grid = ttk.Frame(goals)
        grid.pack(fill='x', pady=(0,8))
        for i, (name, var) in enumerate(self.targets.items()):
            r,c = divmod(i, 3)
            grid.columnconfigure(c*2, weight=1)
            ttk.Label(grid, text=name).grid(row=r,column=c*2,sticky='w',padx=(3,6),pady=4)
            ttk.Entry(grid, textvariable=var, width=6, justify='center').grid(
                row=r,column=c*2+1,sticky='e',padx=(0,12),pady=4)
        ttk.Button(goals,text='清空目标',command=self.clear_targets).pack(anchor='w',pady=(0,6))
        info(goals, '设置目标后，叠层组只买能增加未达标盟约的已启用干员。例如远见达标、奥术还差 10 层时，仍会购买已启用的逻各斯。')
        info(goals, '程序会读取顶部盟约，必要时左右拖动查找。全部目标确认达标后停止。找不到目标时暂停，避免继续消耗资金。')

        def entry(label,key,width):
            row = ttk.Frame(money)
            row.pack(fill='x',pady=(3,1))
            ttk.Label(row,text=label).pack(side='left',padx=(0,10))
            ttk.Entry(row,textvariable=self.fields[key],width=width).pack(side='left')
        entry('保留资金','reserve',8)
        info(money, '购买和刷新后至少保留这笔资金。填 0 表示不额外保留。')
        entry('连续刷新上限','limit',8)
        info(money, '连续刷新达到上限时停止。成功买入后重新计数。填 0 表示不限次数。')
        entry('经济干员优先顺序','priority',30)
        info(money, '填写完整干员名，多个名字用逗号隔开，排在前面的优先。留空沿用默认顺序。此处不会新增或启用干员。')
        check(money, 'last_chance', '切换前再尝试一次三合一')
        info(money, '勾选后只检查当前商店，能立即合成时才补买一次，不额外刷新。不勾选时按资金规则直接切换。')

        check(safety, 'initial', '确认启动时备战区内的目标干员都是普通牌')
        info(safety, '勾选后，已有目标计入普通牌数量，切换时可能被清仓。不勾选时不清仓旧牌。两种情况下，购买触发并核实的三合一都会继续领奖，精锐按卡片设置处理。已有精锐或不确定时请勿勾选。')
        check(safety, 'recovery', '自动返回商店，并复核可恢复的识别异常')
        info(safety, '勾选后，尝试关闭详情和展开商店。空闲时若识别异常，用两张新图复核，单次运行最多尝试三轮。交易未确认时停止。不勾选则由你手动处理。')
        check(safety, 'samples', '保存异常样本，漏买复查和交易回放在「本地工具」单独设置')
        info(safety, '截图仅用于排查识别问题，保存在本机。取消勾选后停止新增样本，已有文件保留。')

        actions = ttk.Frame(box)
        actions.pack(fill='x',pady=(12,0))
        ttk.Button(actions, text='保存', style='Primary.TButton', command=self.save).pack(side='right')
        ttk.Button(actions, text='取消', command=self.destroy).pack(side='right',padx=8)
        self.update_idletasks()
        x = max(0, (self.winfo_screenwidth()-self.winfo_reqwidth())//2)
        y = max(0, (self.winfo_screenheight()-self.winfo_reqheight())//2-25)
        self.geometry(f'+{x}+{y}')
        self.grab_set()

    def clear_targets(self):
        for var in self.targets.values():
            var.set('')

    def save(self):
        values = {key:var.get() for key,var in self.fields.items()}
        values['targets'] = {name:var.get() for name,var in self.targets.items()}
        try:
            _commit(self.app, values)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showwarning('刷牌策略', str(exc), parent=self)
            return
        self.saved = True
        self.destroy()


def show(app,protect=False):
    if app._is_busy_ui():
        return False
    dialog = StrategyDialog(app)
    if protect:dialog.book.select(2)
    app.root.wait_window(dialog)
    return dialog.saved
