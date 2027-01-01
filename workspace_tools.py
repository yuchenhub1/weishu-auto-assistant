"""v2.12.0 offline tools and timing preferences for the main Tk workspace."""
from pathlib import Path
import tkinter as tk
import time

import adaptive_speed
import workspace_art

TEAL='#00776f'
AMBER='#915209'
NAVY='#102b40'
MINT='#61ebc4'
SECOND='#536980'
PAPER='#ffffff'
INK='#162d43'
SOFT='#e3f6f1'


def launch(ui, name):
    a=ui.a
    if a._closing or a._is_busy_ui() or a._offline_dialog or a._screen_panel is not None or a._bench_editing or a._capture_overlay is not None:
        ui.notice('请先结束当前操作，再打开本地工具。',error=True)
        return
    if ui.warming:
        ui.notice('识别模块载入中，完成后即可打开本地工具。')
        return
    if a._hotkey_capture or a._countdown_job:
        ui.notice('请先结束快捷键录制或截图倒计时。',error=True)
        return
    try:
        if name=='video':
            import video_test
            return video_test.open_dialog(a)
        if name=='materials':
            import materials_ui
            return materials_ui.open_dialog(a)
        if name=='profiles':
            import profiles
            return profiles.open_dialog(a)
        raise ValueError('未找到所选的本地工具。')
    except (OSError,RuntimeError,ValueError,tk.TclError) as exc:
        ui.error('本地工具打开失败',str(exc))


def export(ui):
    if not (ui.a.engine or ui.a.last_engine215):
        ui.notice('运行一次后，即可导出性能、效率和健康记录。')
        return
    import metrics_export
    metrics_export.save_dialog(ui.a)


def _set(ui, values):
    a=ui.a
    if a._is_busy_ui() or a._closing or a._offline_dialog:
        return False
    old=a.strategy
    a.strategy={**old,**values}
    try:
        if not a._save_config_silent():
            a.strategy=old
            return False
    except Exception:
        a.strategy=old
        raise
    return True


_HINTS={
    'manual':'完全沿用你填写的间隔和拖币档位，适合复现原来的操作节奏。',
    'auto':'从标准档开始。换牌、购入或到账慢时增加等待，连续稳定后逐档提速。',
    'fast':'按设定下限安排刷新，提前安排末次截图。保留两帧换牌确认和购买前复核。',
    'standard':'每次刷新至少多等 15 毫秒，投币后多等 30 毫秒，适合响应有波动的对局。',
    'safe':'每次刷新至少多等 70 毫秒，暂停快速拖币，遇到卡顿时给操作留出更多时间。'
}


class Speed:
    def __init__(self,ui):
        self.ui=ui
        b=ui.card('速度模式','所有档位都遵守下面填写的最短刷新间隔。切换档位不会改变识别门槛。')
        row=ui.line(b)
        self.buttons={}
        for key in ('manual','auto','fast','standard','safe'):
            button=ui.btn(row,adaptive_speed.MODES[key],lambda m=key:self.change(m),lock=True)
            button.pack(side='left',padx=(0,ui.p(5)),fill='x',expand=True)
            self.buttons[key]=button
        self.hint=ui.flow(b,'',TEAL)
        self.hint.pack(fill='x',pady=ui.p(4))
        self.mode=None
        self.sync()

    def change(self,key):
        if key!=self.mode and _set(self.ui,{'speed_mode':key}):
            self.ui.notice('已保存速度模式    '+adaptive_speed.MODES[key])
        self.sync()

    def sync(self):
        mode=self.ui.a.strategy.get('speed_mode','manual')
        if mode==self.mode:return
        self.mode=mode
        for key,button in self.buttons.items():
            active=key==mode
            button.configure(bg=TEAL if active else '#eaf1f7',fg=PAPER if active else INK,
                             activebackground=TEAL if active else '#d9e6ef',
                             activeforeground=PAPER if active else INK)
            button._round()
        self.hint.configure(text=_HINTS.get(mode,'请重新选择一个速度模式。'))


class Tools:
    def __init__(self,ui):
        self.ui=ui
        a,p=ui.a,ui.p
        self.flags={}
        self.buttons={}
        panel=tk.Frame(ui.content,bg=NAVY)
        panel.pack(fill='x',pady=(0,p(14)))
        workspace_art.soften(panel,p(13))
        body=tk.Frame(panel,bg=NAVY)
        body.pack(fill='x',padx=p(22),pady=p(19))
        ui.label(body,'录 像 复 测     /     本 地',MINT,a.f_small).pack(anchor='w')
        ui.label(body,'用一段录像检查识别效果',PAPER,a.f_title).pack(anchor='w',pady=(p(5),p(6)))
        ui.flow(body,'可选取时间段、检查每帧得分并导出结果。测试时会锁定运行热键，不向游戏发送操作。','#d1e7f2',width=450).pack(fill='x')
        r=ui.line(body,0)
        r.pack_configure(pady=(p(14),0))
        b=ui.action(r,'打开录像测试   ›',lambda:launch(ui,'video'),True)
        b.configure(bg=MINT,fg=NAVY,activeforeground=NAVY,activebackground='#94f6dc')
        b._round()
        self.buttons['video']=b
        b=ui.action(r,'测试单张截图',lambda:ui.open_shot('file'))
        b.configure(bg='#25475b',fg='white',activebackground='#325b72',activeforeground='white')
        b._round()
        b=ui.sheet()
        for i,(name,title,note,button) in enumerate([
                ('profiles','配置方案','把名单、策略、模板和标定一起保存。换设备时可导入，切换后需重新核对。','管理方案'),
                ('materials','识别素材库','导入本地干员卡名和盟约截图、正面本体或新皮肤。支持批量素材包。','更新素材')]):
            if i:tk.Frame(b,bg='#dce5ed',height=1).pack(fill='x',pady=p(12))
            line=ui.line(b)
            btn=ui.btn(line,button,lambda k=name:launch(ui,k),lock=True)
            btn.pack(side='right',padx=(p(12),0))
            self.buttons[name]=btn
            words=tk.Frame(line,bg=PAPER)
            words.pack(side='left',fill='x',expand=True)
            ui.label(words,title,font=a.f_section).pack(fill='x')
            ui.flow(words,note,width=325).pack(fill='x',pady=(p(4),0))
        self.rec=ui.card('本机诊断','仅在绑定前台游戏窗口时记录。文件保存在程序目录，分享前请查看其中的画面。')
        for key,title in [('samples','保存异常样本，含局部截图'),('miss_tracking','复查疑似漏买，保留刷新前后的商店局部图'),
                          ('replay','出错时生成交易回放，含完整游戏客户区画面')]:
            var=tk.BooleanVar(a.root,False)
            ctrl=ui.toggle(self.rec,key,var,title,lambda k=key:self.toggle(k))
            self.flags[key]=(var,ctrl)
        self.note=ui.flow(self.rec,'',width=485)
        self.note.pack(fill='x',pady=p(6))
        self.folders=[]
        for directory,label,pat in [('困难样本/漏买复查','疑似漏买','*.html'),('交易回放','交易回放','replay-*.html'),('困难样本','异常样本','case-*.html')]:
            row=ui.line(self.rec,4)
            ui.label(row,label,font=a.f_body_bold,width=11).pack(side='left')
            ui.action(row,'打开文件夹',lambda d=directory:ui.open_local(d),lock=False)
            info=ui.label(row,'',SECOND,a.f_small)
            info.pack(side='left',fill='x',expand=True)
            self.folders.append((directory,pat,info))
        self.next_check=0.

    def toggle(self,key):
        if key=='samples' or self.ui.a.strategy.get('samples',True):
            _set(self.ui,{key:self.flags[key][0].get()})
        self.update(True)

    def update(self,force=False):
        a=self.ui.a
        setting=a.strategy
        samples=setting.get('samples',True)
        for key,(var,b) in self.flags.items():
            v=setting.get(key,key!='replay')
            if var.get()!=v:var.set(v)
            blocked=a._is_busy_ui() or (not samples and key!='samples')
            b.configure(state='disabled' if blocked else 'normal')
        if not samples:
            text='样本保存已关闭。漏买复查和交易回放暂停，原有文件保留。'
        else:
            text='只保存最近 50 份异常样本、30 份漏买复查和 20 份回放。回放包含异常前最多约 4 秒和异常后约 2 秒的采样画面。'
        self.note.configure(text=text,fg=SECOND if samples else AMBER)
        now=time.monotonic()
        if not force and now<self.next_check:return
        self.next_check=now+5.
        for directory,pat,label in self.folders:
            try:
                path=Path(a.base_dir)/directory
                n=sum(1 for f in path.glob(pat) if f.is_file() and not f.is_symlink())
                text=f'{n} 份' if n else '暂无记录'
            except OSError:
                text='无法读取目录'
            label.configure(text=text)

