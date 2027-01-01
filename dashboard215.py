"""Read-only run dashboard. Tk state stays in the UI thread."""
from collections import Counter
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from time import monotonic, strftime
import tkinter as tk
from tkinter import ttk

import live_preview


KEYS=('刷新','购买','合成','奖励','奖励出售','出售','金币','资金异常','恢复','切换')
PREVIEW=(('money','资金'),('shop','商店'),('bench','备战'),('coins','装备'),('next','单帧推测'))
INK='#193049'
ACCENT='#007e8a'
MUTED='#52657a'
BG='#f3f6fa'
_WORKER=Lock()


def summary(engine):
    """Copy mutable state before rendering. Do not retain references across runs."""
    snap=engine.snapshot() if engine is not None else None
    session=getattr(engine,'session',None)
    counts=Counter(session.stats.copy()) if session else Counter()
    seconds=max(0,int(snap.elapsed)) if snap else 0
    elapsed=f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}'
    progress=getattr(session,'progress',None)
    values=progress.values.copy() if progress else {}
    targets=getattr(progress,'targets',{})
    pacts='    '.join(f'{n} {values.get(n,"—")}/{v}' for n,v in targets.items())
    running=snap and snap.running
    phase='运行中' if running else ('上次运行' if snap else '尚未运行')
    funds=snap.funds if snap and snap.funds is not None else '—'
    metrics=getattr(engine,'metrics',None)
    if metrics is None:
        rate=f'{60*counts["刷新"]/snap.elapsed:.1f}' if snap and snap.elapsed>0 else '—'
    else:
        try:
            data=metrics.snapshot()
            rate=f'{data["refresh_per_min"]:.1f}' if data.get('elapsed') else '—'
        except (AttributeError,KeyError,TypeError,ValueError,RuntimeError,OSError,OverflowError):
            rate='—'
    action=getattr(session,'action','等待启动')
    if snap and not running:
        action=snap.last_error or snap.stop_reason or '已停止'
    return {**{k:str(counts[k]) for k in KEYS},
            'status':f'{phase}    {getattr(session,"mode","—")}    {elapsed}',
            'rate':f'资金  {funds}     每分钟刷新  {rate}',
            'pacts':pacts or '未设置盟约目标',
            'holding':getattr(session,'holdings','等待运行'),
            'action':action}


def capture(view,cfg,origin):
    """Reject a changed window, including a focus change during capture."""
    title=cfg.target_window
    if not title or not cfg.relative_to_window or not origin:
        raise ValueError('请先绑定游戏窗口并启用窗口相对坐标。')
    if not view.is_foreground(title):
        raise ValueError('请将游戏切到前台，预览会自动更新。')
    size=view.client_size(title)
    if not size or view.client_origin(title)!=origin:
        raise ValueError('窗口位置变化，等待重新定位。')
    rgb=view.grab((*origin,*size))
    if (not view.is_foreground(title) or view.client_origin(title)!=origin
            or view.client_size(title)!=size or rgb.shape[:2]!=size[::-1]):
        raise ValueError('截图时游戏窗口发生变化，等待下一次预览。')
    return rgb


def _work(view,cfg,origin,closed,out):
    try:
        if closed.is_set():
            return
        rgb=capture(view,cfg,origin)
        timestamp=strftime('%H:%M:%S')
        if not closed.is_set():
            result=live_preview.inspect(rgb,cfg)
            out.put((timestamp,result))
    except Exception as exc:
        out.put((str(exc),None))
    finally:
        _WORKER.release()


def open_panel(app):
    existing=getattr(app,'_dashboard215',None)
    if existing is not None and existing.winfo_exists():
        existing.deiconify()
        existing.lift()
        return existing
    app._dashboard215=Panel(app)
    return app._dashboard215


class Panel(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app.root)
        self.app=app
        self.title('运行统计与识别预览')
        self.minsize(min(app.px(720),self.winfo_screenwidth()-32),min(app.px(515),self.winfo_screenheight()-80))
        self.timestamp=''
        self.configure(bg=BG,padx=14,pady=12)
        self.closed=Event()
        self.results=SimpleQueue()
        self.busy=False
        self.next_at=0
        self.job=None
        self.labels={}
        self.fields={}
        self.bind('<Destroy>',self._destroyed,add='+')
        self.bind('<Escape>',lambda e:self.destroy())
        head=tk.Frame(self,bg=BG)
        head.pack(fill='x',pady=(0,10))
        self.labels['status']=self._label(head,'',bold=True)
        self.labels['status'].pack(side='left')
        self.labels['rate']=self._label(head,'',fg=ACCENT)
        self.labels['rate'].pack(side='right')
        self.tabs=ttk.Notebook(self)
        self.tabs.pack(fill='both',expand=True)
        stats=tk.Frame(self.tabs,bg=BG,padx=10,pady=10)
        debug=tk.Frame(self.tabs,bg=BG,padx=10,pady=10)
        self.tabs.add(stats,text='  运行统计  ')
        self.tabs.add(debug,text='  识别预览  ')
        tiles=tk.Frame(stats,bg=BG)
        tiles.pack(fill='x',pady=(0,10))
        for i,key in enumerate(KEYS):
            tiles.columnconfigure(i%5,weight=1,uniform='tiles')
            cell=tk.Frame(tiles,bg='white',padx=10,pady=7)
            cell.grid(row=i//5,column=i%5,padx=3,pady=3,sticky='ew')
            self._label(cell,key,fg=MUTED).pack()
            label=self._label(cell,'0',fg=ACCENT,size=15,bold=True)
            label.pack()
            self.labels[key]=label
        for key,title in [('action','操作状态'),('holding','备战持有'),('pacts','盟约进度')]:
            self.labels[key]=self._row(stats,title)
        self._label(stats,'统计保留到下次启动。刷新速率按有效时长计算，扣除等待前台的时间。',fg=MUTED,size=9).pack(anchor='w',pady=8)
        self.notice=self._label(debug,'切换到游戏后开始预览',fg=ACCENT,size=9)
        self.notice.pack(anchor='w',pady=(0,6))
        for key,title in PREVIEW:
            self.fields[key]=self._row(debug,title)
        self._label(debug,'预览仅分析当前画面，不点击。实际操作还会核对资金、持有记录和合成状态。',
                    fg=MUTED,size=9).pack(anchor='w',pady=6)
        self.tabs.bind('<<NotebookTabChanged>>',self._tab)
        self._tick()

    @staticmethod
    def _label(parent,text,fg=INK,size=10,bold=False):
        return tk.Label(parent,text=text,fg=fg,bg=parent.cget('bg'),anchor='w',justify='left',
                        font=('Microsoft YaHei UI',size,'bold' if bold else 'normal'))

    def _row(self,parent,title):
        line=tk.Frame(parent,bg='white',padx=10,pady=8)
        line.pack(fill='x',pady=3)
        self._label(line,title,fg=MUTED,bold=True).pack(side='left',anchor='n',padx=(0,12))
        text=self._label(line,'—')
        text.configure(wraplength=min(self.app.px(565),max(260,self.winfo_screenwidth()-self.app.px(210))))
        text.pack(side='left',fill='x',expand=True)
        return text

    def _tab(self,_event):
        self.next_at=0

    def _destroyed(self,event):
        if event.widget is self:
            self.closed.set()
            if self.job is not None:
                self.after_cancel(self.job)
            self.app._dashboard215=None

    def _preview(self):
        try:
            message,result=self.results.get_nowait()
        except Empty:
            pass
        else:
            self.busy=False
            if result is not None:
                for key,label in self.fields.items():
                    label.configure(text=result.get(key,'—'))
                self.timestamp=message
                message=f'最近截图  {message}    从左至右按格编号'
            elif self.timestamp:
                message=f'上次截图  {self.timestamp}    {message}'
            self.notice.configure(text=message)
        if self.busy or monotonic()<self.next_at or self.tabs.index('current')!=1 or not self.winfo_viewable():
            return
        if not _WORKER.acquire(False):
            return
        self.next_at=monotonic()+1.5
        try:
            cfg=self.app._read_config_from_ui()
            origin=self.app._get_origin_or_zero(warn_missing=False)
            if not origin:
                raise ValueError('找不到目标窗口，请先打开游戏。')
            view=self.app._view_backend()
            Thread(target=_work,args=(view,cfg,origin,self.closed,self.results),
                   name='shop-preview',daemon=True).start()
            self.busy=True
        except Exception as exc:
            _WORKER.release()
            self.notice.configure(text=str(exc))

    def _tick(self):
        eng=self.app.engine or getattr(self.app,'last_engine215',None)
        for key,value in summary(eng).items():
            self.labels[key].configure(text=value)
        self._preview()
        self.job=self.after(300,self._tick)
