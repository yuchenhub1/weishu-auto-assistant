"""Local video analysis. The worker sees files and a snapshot of the settings only."""
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter
import tkinter as tk
from tkinter import filedialog

import cv2
from PIL import Image, ImageTk, ImageOps

import screen_test
from tk_traces import watch_write


FORMATS = ('.mp4','.mkv','.mov','.avi','.webm','.m4v','.ts','.mts','.flv','.wmv')
NAV, PANEL, DARK = '#0e2133', '#183149', '#091927'
WHITE, HINT, MINT, AMBER = '#ecf5ff', '#afc7da', '#61ebc4', '#ffcb77'


def timestamp(seconds):
    hours, rest = divmod(round(seconds*1000),3600000)
    minutes, rest = divmod(rest,60000)
    return f'{hours:02}:{minutes:02}:{rest//1000:02}.{rest%1000:03}'


def seconds(value):
    """Accept seconds, mm:ss, or hh:mm:ss. Only seconds can be fractional."""
    parts = str(value).strip().replace('：',':').split(':')
    try:
        if not 1<=len(parts)<=3 or not all(p.isdecimal() for p in parts[:-1]):
            raise ValueError
        numbers = [float(p) for p in parts]
        if any(not math.isfinite(n) or n<0 for n in numbers) or any(n>=60 for n in numbers[1:]):
            raise ValueError
        total = sum(n*60**i for i,n in enumerate(reversed(numbers)))
        if not math.isfinite(total):
            raise ValueError
        return total
    except (ValueError,OverflowError):
        raise ValueError('时间请填非负秒数或时分秒，例如 72.5 或 00:01:12.5。') from None


@dataclass(frozen=True)
class Video:
    path: Path
    width: int
    height: int
    fps: float
    count: int
    stamp: tuple

    def check(self):
        stat = self.path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=self.stamp:
            raise ValueError('原录像已经更改，请重新打开后测试。')

    def plan(self, start, end, step):
        a = seconds(start)
        b = seconds(end) if str(end).strip() else None
        gap = seconds(step)
        duration = self.count/self.fps
        if a>=duration:
            raise ValueError('起点已超过录像时长。')
        if b is not None and b<=a:
            raise ValueError('终点须晚于起点，留空可测至片尾。')
        first = math.ceil(a*self.fps-1e-8)
        stop = self.count if b is None else min(self.count,math.ceil(min(b,duration)*self.fps-1e-8))
        if first>=stop:
            raise ValueError('这段时间没有完整帧，请扩大时间范围。')
        stride = max(1.,min(gap,duration)*self.fps)
        return Plan(first,stop,stride)


@dataclass(frozen=True)
class Plan:
    first: int
    stop: int
    stride: float

    def __len__(self):
        return math.ceil((self.stop-self.first)/self.stride)

    def __iter__(self):
        # Compute each offset from the origin so fractional FPS does not accumulate drift.
        for i in range(len(self)):
            yield min(self.stop-1,self.first+math.floor(i*self.stride))


@contextmanager
def _reader(path):
    source = Path(path)
    if (str(source).startswith(('\\\\','//')) or source.suffix.lower() not in FORMATS
            or not source.is_file()):
        raise ValueError('请选择本机上的录像文件，支持 MP4、MKV、MOV、AVI 等格式。')
    # Never hand a URL, playlist or device number to OpenCV.
    with source.open('rb') as fh:
        if fh.read(1024).lstrip().startswith((b'#EXTM3U',b'ffconcat',b'[playlist]')):
            raise ValueError('请选择实际录像文件，不能使用播放列表。')
    cap = cv2.VideoCapture(str(source.absolute()),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        if not cap.isOpened():
            raise ValueError('无法解码录像，请检查文件是否完整，或改用本地 MP4、MKV 文件。')
        yield cap
    finally:
        cap.release()


class _MissingFrame(ValueError):
    """A read failed. Only scan() may recognize a one-frame duration overestimate."""


def _rgb(cap,video,frame):
    ok,bgr = cap.read()
    if not ok or bgr is None:
        raise _MissingFrame(f'第 {frame+1} 帧解码失败，请检查录像或缩短时间范围。')
    if bgr.shape[:2]!=(video.height,video.width):
        raise ValueError('录像画面尺寸发生变化，请分段使用固定分辨率的录像。')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def _preview(rgb):
    h,w=rgb.shape[:2]
    if w>1440:
        rgb=cv2.resize(rgb,(1440,round(h*1440/w)),interpolation=cv2.INTER_AREA)
    return Image.fromarray(rgb)


def inspect_video(job,path):
    path=Path(path).absolute()
    with _reader(path) as cap:
        fps=cap.get(cv2.CAP_PROP_FPS)
        total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (0<fps<10000 and math.isfinite(total) and total>=1):
            raise ValueError('无法读取录像帧率或时长，请使用完整的本地录像。')
        w,h=(round(cap.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        if h<360 or abs(w/h-16/9)>.025 or w*h>16000000:
            raise ValueError('请使用完整 16∶9 游戏画面，至少 360p，不超过 1600 万像素。')
        stat=path.stat()
        video=Video(path,w,h,fps,round(total),(stat.st_size,stat.st_mtime_ns))
        job.preview=(_preview(_rgb(cap,video,0)),None)
        return video


def _line(mark):
    return mark.text.replace('\n','  ')+('  [待核对]' if mark.color==screen_test.AMBER else '')


CRITICAL=('资金未确认','刷新未通过','标定或比例冲突','识别错误')
SCENES=('商店未确认','晋升奖励','详情或拖动','商店收起')
NOTICES=('卡名未确认','装备待核','备战待核')
DEFAULT_FILTER='关键问题'
FILTERS={DEFAULT_FILTER:CRITICAL,'界面变化':SCENES,
         **{key:(key,) for key in (*CRITICAL,*SCENES,*NOTICES)}}


def classify(state,marks,warnings):
    """A yellow box is local uncertainty. It is not necessarily a failed check."""
    kinds=set()
    if state=='晋升奖励界面':
        kinds.add('晋升奖励')
    elif state=='详情面板' or any(w.startswith(('检测到详情','检测到拖动')) for w in warnings):
        kinds.add('详情或拖动')
    elif state=='商店收起':
        kinds.add('商店收起')
    elif state!='普通商店':
        kinds.add('商店未确认')
    ordinary=state=='普通商店' and not kinds
    for warning in warnings:
        if ('与固定值不同' in warning or '超出' in warning or '在按钮外' in warning
                or ordinary and ('标定' in warning or '范围过小' in warning)):
            kinds.add('标定或比例冲突')
        elif warning.startswith(('模板未载入','装备 ','备战 ','资金 ')):
            kinds.add('识别错误')
        elif ordinary:
            if warning.startswith('缺少资金'):
                kinds.add('资金未确认')
            elif warning.startswith('刷新'):
                kinds.add('刷新未通过')
            else:
                kinds.add('识别错误')
    # The reward overlay, collapsed store and drag panel hide controls by design.
    # Do not diagnose their missing buttons or covered digits as ordinary shop failures.
    if ordinary:
        for lane,text,_,color in marks:
            if text.startswith('资金未确认'):
                kinds.add('资金未确认')
            if color!=screen_test.AMBER:
                continue
            if lane=='above' and text.startswith('刷新'):
                kinds.add('刷新未通过')
            elif lane=='card':
                kinds.add('卡名未确认')
            elif lane=='coin':
                kinds.add('装备待核')
            elif lane=='bench':
                kinds.add('备战待核')
    return [k for k in (*CRITICAL,*SCENES,*NOTICES) if k in kinds]


def _sample(index,frame,when,elapsed,res):
    marks=[(m.lane,_line(m),tuple(map(int,m.box)),m.color) for m in res.marks]
    money=next((m.text.split()[1] for m in res.marks if m.text.startswith('资金 ') and
                len(m.text.split())>1 and m.text.split()[1].isdigit()),'')
    issues=classify(res.state,marks,res.warnings)
    level=('关键问题' if any(k in CRITICAL for k in issues) else
           '界面变化' if any(k in SCENES for k in issues) else '一般提示' if issues else '正常')
    return dict(index=index,frame=frame,seconds=round(when,6),ms=round(elapsed,2),
                state=res.state,detected=res.evidence.percent,used=res.used,
                fit90=round(res.evidence.scores[90],4),fit100=round(res.evidence.scores[100],4),
                funds=money,marks=marks,notes=res.notes,warnings=res.warnings,
                issues=issues,level=level,review=level=='关键问题')


class History:
    """Anonymous, disk-backed metadata. Only the current preview needs image memory."""
    def __init__(self,video):
        self.video=video
        # Access passes between a single worker and Tk only after the worker exits.
        self.db=sqlite3.connect('',check_same_thread=False)
        self.db.execute('PRAGMA cache_size=-1024')
        self.db.execute('CREATE TABLE samples(id INTEGER PRIMARY KEY,data TEXT)')
        self.db.execute('CREATE TABLE starts(kind TEXT, id INTEGER, PRIMARY KEY(kind,id)) WITHOUT ROWID')
        self.active={}
        self.segments=Counter()
        self.count=self.review=self.funds=0
        self.trimmed_tail=False
        self.ms=0.
        self.states=Counter()

    def append(self,row):
        # Group by cause, independently. An incidental equipment highlight must
        # not split a persistent failure to read the funds.
        self.active={k:self.active.get(k,row['index']) for k in row['issues']}
        row['starts']=self.active.copy()
        new={k for k,i in self.active.items() if i==row['index']}
        for kind in new:
            self.db.execute('INSERT INTO starts VALUES (?,?)',(kind,row['index']))
        for key,causes in FILTERS.items():
            if not new.isdisjoint(causes):
                self.segments[key]+=1
        data=json.dumps(row,ensure_ascii=False,separators=(',',':'))
        self.db.execute('INSERT INTO samples VALUES (?,?)',(row['index'],data))
        self.count+=1
        self.states[row['state']]+=1
        self.review+=row['review']
        self.funds+=bool(row['funds'])
        self.ms+=row['ms']
        if self.count%100==0:
            self.db.commit()

    def get(self,index):
        data=self.db.execute('SELECT data FROM samples WHERE id=?',(index,)).fetchone()
        if not data:
            raise IndexError('没有这条样本。')
        return json.loads(data[0])

    def next_review(self,index,kind=DEFAULT_FILTER):
        causes=FILTERS[kind]
        placeholders=','.join('?' for _ in causes)
        for after in (index,0):
            item=self.db.execute(f'SELECT id FROM starts WHERE kind IN ({placeholders}) AND id>? '
                                 'ORDER BY id LIMIT 1',(*causes,after)).fetchone()
            if item:
                return item[0]

    def summary(self):
        if not self.count:
            return '尚无分析结果'
        states='    '.join(f'{s} {n}' for s,n in self.states.most_common())
        return (f'共 {self.count} 帧    {states}    读到资金 {self.funds} 帧    '
                f'关键问题 {self.review} 帧 / {self.segments[DEFAULT_FILTER]} 段    '
                f'界面变化 {self.segments["界面变化"]} 段    平均识别 {self.ms/self.count:.0f} 毫秒'
                + ('    已按实际片尾结束，未补帧' if self.trimmed_tail else ''))

    def close(self):
        self.db.close()


def _position(cap,frame):
    if frame and not cap.set(cv2.CAP_PROP_POS_FRAMES,frame):
        raise ValueError('无法定位到指定帧，请检查录像索引。')


def _time(cap,video,frame):
    ms=cap.get(cv2.CAP_PROP_POS_MSEC)
    return ms/1000 if math.isfinite(ms) and ms>0 else frame/video.fps


def scan(job,history,plan,cfg):
    video=history.video
    video.check()
    cursor=0
    next_preview=0.
    latest=None
    with _reader(video.path) as cap, screen_test.video_scan():
        for index,frame in enumerate(plan,1):
            if job.cancel.is_set():
                break
            tail = index>1 and index == len(plan) and frame == video.count-1
            if frame-cursor>video.fps*1.5 or (cursor==0 and frame):
                # If the requested last frame follows a seek, decode its predecessor
                # first. Never trust a timestamp reported immediately after seeking.
                cursor=frame-1 if tail else frame
                _position(cap,cursor)
            for _ in range(cursor,frame):
                if job.cancel.is_set():
                    break
                if not cap.grab():
                    raise ValueError('跳帧时遇到录像结尾，请检查文件时长。')
            if job.cancel.is_set():
                break
            # MKV duration multiplied by frame rate can overstate the count by
            # one when the last two real frames span two frame intervals.
            at_end=False
            if tail:
                prior=cap.get(cv2.CAP_PROP_POS_MSEC)*video.fps/1000
                at_end=(math.isfinite(prior) and abs(prior-frame)<=.2
                        and cap.get(cv2.CAP_PROP_POS_FRAMES)==frame)
            try:
                rgb=_rgb(cap,video,frame)
            except _MissingFrame:
                if not at_end or latest is None:
                    raise
                history.trimmed_tail=True
                job.progress=(index-1,index-1,history.summary())
                break
            cursor=frame+1
            when=_time(cap,video,frame)
            start=perf_counter()
            res=screen_test.analyze(rgb,cfg)
            row=_sample(index,frame,when,(perf_counter()-start)*1000,res)
            history.append(row)
            latest=rgb,row
            job.progress=(index,len(plan),history.summary())
            if perf_counter()>=next_preview or index==len(plan):
                job.preview=(_preview(rgb),row)
                next_preview=perf_counter()+.40
    if latest and (not job.preview or job.preview[1]['index']!=latest[1]['index']):
        job.preview=(_preview(latest[0]),latest[1])


def review(job,history,index):
    video=history.video
    video.check()
    row=history.get(index)
    with _reader(video.path) as cap:
        _position(cap,row['frame'])
        rgb=_rgb(cap,video,row['frame'])
        if abs(_time(cap,video,row['frame'])-row['seconds'])>max(.04,1/video.fps):
            raise ValueError('录像定位与原采样时间不同，已跳过标注。')
        job.preview=(_preview(rgb),row)


SLOTS=(('card','商店',6),('bench','备战',10),('coin','装备',5))
HEADER=['样本序号','视频帧号（从1起）','录像时间','秒','宽','高','状态','检测UI百分比',
        '采用UI百分比','90%拟合','100%拟合','资金','待核对','识别毫秒','资金与按钮',
        *[f'{title}{i+1}' for _,title,n in SLOTS for i in range(n)],'提示','区域分数与说明','标注框（左上右下）',
        '排查级别','问题分类','各类连续段起始样本']


def _csv_row(row,video):
    out=[row['index'],row['frame']+1,timestamp(row['seconds']),row['seconds'],video.width,video.height,
         row['state'],row['detected'],row['used'],row['fit90'],row['fit100'],row['funds'],
         '是' if row['review'] else '否',row['ms']]
    marks=row['marks']
    out.append(' | '.join(m[1] for m in marks if m[0] in ('above','below','top')))
    for lane,_,n in SLOTS:
        labels=[m[1] for m in marks if m[0]==lane]
        out.extend((labels+['']*n)[:n])
    out.extend((' | '.join(row['warnings']),' | '.join(row['notes']),
                ' | '.join(f'{m[1]} {tuple(m[2])}' for m in marks),
                row['level'],' | '.join(row['issues']),
                ' | '.join(f'{k} {n}' for k,n in row.get('starts',{}).items())))
    return ["'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v for v in out]


def export_csv(job,history,path):
    dest=Path(path)
    if dest.suffix.lower()!='.csv' or (dest.exists() and dest.samefile(history.video.path)):
        raise ValueError('请另选 CSV 文件，保留原录像。')
    tmp=None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf-8-sig',newline='',dir=dest.parent,
                                delete=False,suffix='.tmp') as f:
            tmp=Path(f.name)
            writer=csv.writer(f)
            writer.writerow(HEADER)
            for i,(data,) in enumerate(history.db.execute('SELECT data FROM samples ORDER BY id'),1):
                if job.cancel.is_set():
                    return
                writer.writerow(_csv_row(json.loads(data),history.video))
                job.progress=(i,history.count,'')
        if not job.cancel.is_set():
            tmp.replace(dest)
            tmp=None
            return dest
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class Job:
    """A single latest-preview slot prevents a slow UI from retaining video frames."""
    def __init__(self):
        self.cancel=Event()
        self.preview=self.progress=self.value=None
        self.error=''

    def run(self,fn,*args):
        try:
            self.value=fn(self,*args)
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__


def open_dialog(app):
    existing=getattr(app,'_video_panel',None)
    if existing is not None and existing.winfo_exists():
        existing.lift()
        return existing
    if (app._is_busy_ui() or app._bench_editing or app._capture_overlay is not None
            or getattr(app,'_screen_panel',None) is not None or getattr(app,'_closing',False)):
        return
    app._cancel_countdown(quiet=True)
    app._video_panel=Dialog(app)
    return app._video_panel


class Dialog(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app.root)
        self.app=app
        self.busy=self.closed=self.closing=False
        self.job=self.thread=self.timer=self.poll_id=None
        self.history=self.video=self.preview=self.photo=None
        self.index=0
        self.title('录像测试  ·  本地离线识别')
        self.configure(bg=NAV)
        self.protocol('WM_DELETE_WINDOW',self.close)
        w=min(app.px(1290),int(self.winfo_screenwidth()*.93))
        h=min(app.px(875),int(self.winfo_screenheight()*.87))
        self.minsize(min(w,app.px(865)),min(h,app.px(495)))
        self.geometry(f'{w}x{h}')
        self.transient(app.root)
        self.columnconfigure(0,weight=1)
        self.rowconfigure(4,weight=1)
        self.vars=[tk.StringVar(self,value=v) for v in ('0','','5')]
        self.name=tk.StringVar(self,value='支持 MP4、MKV、MOV、AVI 等本地录像')
        self.message=tk.StringVar(self,value='只分析本地文件，不启动游戏，不发送鼠标或键盘操作。')
        self.stats=tk.StringVar(self,value='打开录像后，选择采样范围和间隔。')
        self.position=tk.StringVar(self,value='样本  —')
        self.caption=tk.StringVar(self,value='画面预览')
        self.progress=tk.StringVar(self,value='')
        self.filter=tk.StringVar(self,value=DEFAULT_FILTER)

        def label(host,text,fg=WHITE,bold=False,**kw):
            opts={'textvariable':text} if isinstance(text,tk.Variable) else {'text':text}
            return tk.Label(host,bg=host['bg'],fg=fg,anchor='w',justify='left',
                            font=app.f_body_bold if bold else app.f_small,**opts,**kw)
        def button(host,text,fn,bg='#25506a',fg=WHITE):
            return tk.Button(host,text=text,command=fn,fg=fg,bg=bg,activebackground='#32748a',
                             activeforeground='white',disabledforeground='#77959f',font=app.f_small,
                             relief='flat',bd=0,padx=12,pady=7,cursor='hand2')
        header=tk.Frame(self,bg=NAV)
        header.grid(row=0,column=0,sticky='ew',padx=15,pady=(12,9))
        header.columnconfigure(2,weight=1)
        label(header,'录像测试',MINT,True).grid(row=0,column=0,padx=(0,16))
        self.choose_btn=button(header,'打开录像',self.choose)
        self.choose_btn.grid(row=0,column=1)
        label(header,self.name,HINT,width=1).grid(row=0,column=2,sticky='ew',padx=12)
        self.export_btn=button(header,'导出逐帧明细 CSV',self.export)
        self.export_btn.grid(row=0,column=3)

        controls=tk.Frame(self,bg=PANEL,padx=12,pady=8)
        controls.grid(row=1,column=0,sticky='ew',padx=15)
        self.fields=[]
        for title,var,width in zip(('起点','终点','间隔（秒）'),self.vars,(9,9,6)):
            label(controls,title).pack(side='left',padx=(0,6))
            entry=tk.Entry(controls,textvariable=var,width=width,relief='flat',bg=DARK,fg=WHITE,
                           disabledbackground='#112b40',disabledforeground=HINT,insertbackground=MINT,
                           highlightthickness=1,highlightbackground='#36566e',highlightcolor=MINT,
                           font=app.f_small)
            entry.pack(side='left',ipady=4,padx=(0,13))
            self.fields.append(entry)
            watch_write(self, var, self.estimate)
        self.stop_btn=button(controls,'中止',self.stop,'#654055')
        self.stop_btn.pack(side='right')
        self.run_btn=button(controls,'开始测试',self.start,MINT,NAV)
        self.run_btn.pack(side='right',padx=(5,8))
        label(controls,'间隔填 0 可逐帧测试',HINT,width=1).pack(side='left',fill='x',expand=True)

        status=tk.Frame(self,bg=NAV)
        status.grid(row=2,column=0,sticky='ew',padx=15,pady=(7,6))
        label(status,self.progress,MINT).pack(side='right',padx=(10,0))
        self.notice=label(status,self.message,HINT,wraplength=max(300,w-210))
        self.notice.pack(side='left',fill='x',expand=True)
        self.notice.bind('<Configure>',lambda e:self.notice.configure(wraplength=max(240,e.width-10)))
        track=tk.Frame(self,bg='#244154',height=3)
        track.grid(row=3,column=0,sticky='ew',padx=15)
        self.bar=tk.Frame(track,bg=MINT)
        self.bar.place(x=0,y=0,relheight=1,relwidth=0)

        body=tk.Frame(self,bg=NAV)
        body.grid(row=4,column=0,sticky='nsew',padx=15,pady=(9,8))
        body.rowconfigure(1,weight=1)
        body.columnconfigure(0,weight=1)
        title=tk.Frame(body,bg=PANEL,pady=6,padx=10)
        title.grid(row=0,column=0,sticky='ew')
        label(title,self.caption,WHITE,width=1).pack(fill='x')
        self.canvas=tk.Canvas(body,bg=DARK,highlightthickness=0)
        self.canvas.grid(row=1,column=0,sticky='nsew')
        self.canvas.bind('<Configure>',self.resize)
        browse=tk.Frame(body,bg=PANEL,padx=6,pady=6)
        browse.grid(row=2,column=0,sticky='ew')
        self.prev_btn=button(browse,'上一帧',lambda:self.jump(self.index-1))
        self.prev_btn.pack(side='left')
        self.next_btn=button(browse,'下一帧',lambda:self.jump(self.index+1))
        self.next_btn.pack(side='right',padx=(4,6))
        label(browse,self.position,HINT).pack(side='right',padx=6)
        self.slider=tk.Scale(browse,orient='horizontal',from_=1,to=1,showvalue=False,highlightthickness=0,
                             resolution=1,bg=PANEL,troughcolor='#34556e',activebackground=MINT,
                             sliderrelief='flat',sliderlength=16,relief='flat',bd=0,fg=WHITE,length=24)
        self.slider.pack(fill='x',expand=True,padx=7)
        for key in ('<ButtonRelease-1>','<KeyRelease-Left>','<KeyRelease-Right>'):
            self.slider.bind(key,lambda e:self.jump(self.slider.get()))

        side=tk.Frame(body,bg=PANEL,padx=10,pady=7)
        side.grid(row=0,column=1,rowspan=3,sticky='nsew',padx=(9,0))
        find=tk.Frame(side,bg=PANEL)
        find.pack(fill='x',pady=(0,7))
        self.issue_btn=button(find,'下一段',self.issue)
        self.issue_btn.pack(side='right',padx=(6,0))
        self.filters=tk.Menubutton(find,bg='#225163',fg=MINT,disabledforeground=HINT,
                            activebackground='#306a78',activeforeground=WHITE,anchor='w',
                            font=app.f_small,padx=7,pady=7,bd=0,cursor='hand2',width=12)
        self.filters.pack(side='left',fill='x',expand=True)
        self.menu=tk.Menu(self.filters,tearoff=False,font=app.f_small)
        self.filters.configure(menu=self.menu)
        label(side,'区域与分数',WHITE,True).pack(fill='x',pady=(0,4))
        self.detail=tk.Text(side,width=31 if w>=1050 else 25,height=4,bg=PANEL,fg=WHITE,font=app.f_small,
                            wrap='char',bd=0,highlightthickness=0,spacing3=3,selectbackground='#236573')
        scroll=tk.Scrollbar(side,command=self.detail.yview)
        scroll.pack(side='right',fill='y')
        self.detail.configure(yscrollcommand=scroll.set)
        self.detail.pack(fill='both',expand=True)
        self.detail.tag_configure('section',foreground=MINT,spacing1=8,font=app.f_body_bold)
        self.detail.tag_configure('attention',foreground=AMBER)
        self.detail.tag_configure('hint',foreground=HINT)
        footer=tk.Frame(self,bg=PANEL,padx=11,pady=8)
        footer.grid(row=5,column=0,sticky='ew',padx=15,pady=(0,12))
        label(footer,'统计',MINT,True).pack(side='left',padx=(0,12))
        summary=label(footer,self.stats,WHITE,wraplength=max(300,w-120))
        summary.pack(side='left',fill='x',expand=True)
        summary.bind('<Configure>',lambda e:summary.configure(wraplength=max(200,e.width-10)))
        self._details(None)
        self.controls()
        self.grab_set()

    def controls(self):
        def enable(button,ok):
            button.configure(state='normal' if ok else 'disabled')
        idle=not self.busy
        count=self.history.count if self.history else 0
        enable(self.choose_btn,idle)
        for f in self.fields:
            enable(f,idle)
        enable(self.run_btn,idle and self.video)
        enable(self.stop_btn,self.busy and not self.job.cancel.is_set())
        enable(self.export_btn,idle and count)
        enable(self.prev_btn,idle and self.index>1)
        enable(self.next_btn,idle and self.index<count)
        enable(self.filters,idle and count)
        if idle:
            self.menu.delete(0,'end')
            for key in FILTERS:
                if key in (CRITICAL[0],SCENES[0],NOTICES[0]):
                    self.menu.add_separator()
                n=self.history.segments[key] if count else 0
                self.menu.add_radiobutton(label=f'{key}    {n} 段',variable=self.filter,value=key,
                                          command=self.filter_changed,state='normal' if n else 'disabled')
        key=self.filter.get()
        n=self.history.segments[key] if count and idle else 0
        self.filters.configure(text=f'{key}   {n} 段  ▾' if idle else '按类别定位  ▾')
        enable(self.issue_btn,idle and n)
        enable(self.slider,idle and count>1)

    def note(self,text,warning=False):
        self.message.set(text)
        self.notice.configure(fg=AMBER if warning else HINT)

    def estimate(self,*_):
        if self.video and not self.busy:
            try:
                plan=self.video.plan(*(x.get() for x in self.vars))
                self.note(f'预计分析 {len(plan):,} 帧。起止可填秒数或时分秒，终点留空测至片尾。')
            except ValueError as exc:
                self.note(str(exc),True)

    def choose(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self,title='选择完整 16∶9 本地游戏录像',
                    filetypes=[('本地录像',' '.join('*'+suffix for suffix in FORMATS))])
        if path:
            self.launch(inspect_video,'正在读取录像信息…',path)

    def start(self):
        if self.busy or not self.video:return
        try:
            plan=self.video.plan(*(x.get() for x in self.vars))
            cfg=self.app._read_config_from_ui()
            fresh=History(self.video)
        except Exception as exc:
            self.note(str(exc),True)
            return
        self.clear_history()
        self.history=fresh
        self.preview=self.photo=None
        self.caption.set('正在解码第一帧…')
        self.stats.set('正在识别商店、资金、备战和装备…')
        self._details(None)
        self.draw()
        self.progress.set(f'0 / {len(plan):,}')
        self.bar.place_configure(relwidth=0)
        self.launch(scan,'离线识别中。中止后仍可回看并导出已完成的样本。',fresh,plan,cfg)

    def clear_history(self):
        if self.history:
            self.history.close()
            self.history=None
        self.index=0
        self.filter.set(DEFAULT_FILTER)
        self.position.set('样本  —')
        self.slider.configure(to=1)
        self.progress.set('')
        self.bar.place_configure(relwidth=0)

    def jump(self,index):
        if self.busy or not self.history or not 1<=index<=self.history.count or index==self.index:return
        self.launch(review,f'正在定位第 {index} 个样本…',self.history,index)

    def issue(self):
        if not self.busy and self.history:
            index=self.history.next_review(self.index,self.filter.get())
            if index:self.jump(index)

    def filter_changed(self):
        if self.busy or not self.history:return
        self.controls()
        index=self.history.next_review(0,self.filter.get())
        if index==self.index:
            self._details(self.current)
        elif index:
            self.jump(index)

    def export(self):
        if self.busy or not self.history or not self.history.count:return
        path=filedialog.asksaveasfilename(parent=self,title='导出逐帧识别明细',
              defaultextension='.csv',filetypes=[('CSV 明细','*.csv')],
              initialfile=self.video.path.stem+'_录像测试.csv')
        if path:
            self.launch(export_csv,'正在写入逐帧明细…',self.history,path)

    def launch(self,fn,note,*args):
        self.operation=fn
        self.job=Job()
        self.last=None
        self.busy=True
        self.controls()
        self.note(note)
        self.thread=Thread(target=self.job.run,args=(fn,*args),daemon=True,name='video-test')
        self.thread.start()
        self.poll_id=self.after(50,self.poll)

    def poll(self):
        if self.closed:return
        self.poll_id=None
        done=not self.thread.is_alive()
        job=self.job
        if self.closing:
            if done:
                self.shutdown()
                return
        else:
            if job.progress:
                n,total,summary=job.progress
                self.progress.set(f'{n:,} / {total:,}    {n/total:.1%}')
                self.bar.place_configure(relwidth=n/total)
                if summary:self.stats.set(summary)
            if self.operation is scan and job.preview is not None and job.preview is not self.last:
                self.show(job.preview)
            if done:
                self.finish()
                return
        self.poll_id=self.after(60,self.poll)

    def finish(self):
        self.busy=False
        job=self.job
        if job.error:
            self.note('测试未完成。'+job.error,True)
        elif job.cancel.is_set():
            self.note('已中止。已完成的样本可继续查看和导出。' if self.history and self.history.count else '已中止。')
        elif self.operation is inspect_video:
            self.clear_history()
            self.video=v=job.value
            self.name.set(f'{timestamp(v.count/v.fps)}    {v.width} × {v.height}    {v.fps:.3f} fps    {v.path.name}')
            self.stats.set('待测试。沿用当前识别配置和标定，不会修改设置。')
            for var,value in zip(self.vars,('0','','5')):
                var.set(value)
            self.show(job.preview)
        elif self.operation is scan:
            self.note('测试完成。选择右侧分类可定位首段，「下一段」跳过连续同类样本。黄色标注保留在明细中。')
        elif self.operation is review:
            self.show(job.preview)
            self.note('回看原采样画面和当时的识别结果。黄色标注需人工核对。')
        elif self.operation is export_csv:
            self.note('已导出逐帧明细  '+str(job.value))
        if self.history:
            self.stats.set(self.history.summary())
            self.slider.configure(to=max(1,self.history.count),state='normal')
            self.slider.set(max(1,self.index))
        self.job=self.thread=self.last=None
        self.controls()

    def show(self,pair):
        self.last=pair
        self.preview,row=pair
        if row:
            self.index=row['index']
            self.position.set(f'样本 {self.index}')
            self.caption.set(f'{timestamp(row["seconds"])}    ·    第 {row["frame"]+1} 帧    ·    {row["state"]}')
        else:
            self.caption.set('首帧预览    ·    尚未识别')
        self._details(row)
        self.draw()

    def _details(self,row):
        self.current=row
        t=self.detail
        t.configure(state='normal')
        t.delete('1.0','end')
        def add(text,style=''):
            t.insert('end',text+'\n',style)
        if not row:
            add('01    选择录像','section')
            add('使用完整 16∶9 游戏画面。桌面边缘、标题栏和黑边会影响位置识别。')
            add('02    设定采样','section')
            add('时间可填秒数或时分秒。终点留空测至片尾。间隔填 0 可按原片逐帧识别。')
            add('03    核对结果','section')
            add('默认排查资金、刷新和标定等关键问题。界面变化、未确认卡名和装备待核可单独筛选。')
            add('中止后仍能回看和导出。关闭窗口会清除临时明细。','hint')
        else:
            def percent(n):
                return f'{n}%' if n else '未确认'
            add('检测 '+percent(row['detected'])+'    采用 '+(percent(row['used']) if row['used'] else '原尺寸'),'section')
            add(f'90% 拟合 {row["fit90"]:.3f}    100% 拟合 {row["fit100"]:.3f}','hint')
            add(f'本帧识别 {row["ms"]:.0f} 毫秒','hint')
            if row['issues']:
                for severity,keys in (('关键问题',CRITICAL),('界面变化',SCENES),('一般提示',NOTICES)):
                    labels=[k for k in row['issues'] if k in keys]
                    if labels:add(severity+'  ·  '+'、'.join(labels),'attention' if keys is CRITICAL else 'hint')
                groups=[f'{k} #{i}' for k,i in row['starts'].items() if k in FILTERS[self.filter.get()]]
                if groups:add('段首样本  '+'    '.join(groups),'section')
            for msg in row['warnings']:add(msg,'attention')
            for title,lanes in screen_test.GROUPS:
                group=[m for m in row['marks'] if m[0] in lanes]
                if group:
                    add(title,'section')
                    for lane,text,box,color in group:
                        add(text,'attention' if color==screen_test.AMBER else '')
            add('分数与区域来源','section')
            add('匹为模板相似度，检为检测置信度，点为外观匹配点数。','hint')
            for line in row['notes']:add(line,'hint')
        t.yview_moveto(0)
        t.configure(state='disabled')

    def resize(self,event):
        if self.timer:self.after_cancel(self.timer)
        self.timer=self.after(80,self.draw)

    def draw(self):
        if self.timer:self.after_cancel(self.timer)
        self.timer=None
        c=self.canvas
        c.delete('all')
        w,h=c.winfo_width(),c.winfo_height()
        if min(w,h)<5:return
        if self.preview is None:
            x,y=w//2,h//2-25
            c.create_rectangle(x-33,y-22,x+33,y+22,outline='#408297',width=2)
            c.create_polygon(x-6,y-10,x+10,y,x-6,y+10,fill=MINT)
            c.create_text(x,y+55,text='正在读取录像…' if self.history else '打开本地录像开始测试',
                          fill=HINT,font=self.app.f_body_bold)
            return
        img=ImageOps.contain(self.preview,(w,h),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(img,master=self)
        dx,dy=(w-img.width)//2,(h-img.height)//2
        c.create_image(dx,dy,image=self.photo,anchor='nw')
        if not self.current:return
        sx,sy=img.width/self.video.width,img.height/self.video.height
        for lane,text,(x,y,r,b),color in self.current['marks']:
            left,top,right,bottom=x*sx+dx,y*sy+dy,r*sx+dx,b*sy+dy
            c.create_rectangle(left,top,right,bottom,outline=color,width=2)
            if lane in ('card','bench','coin') and right-left>=24:
                c.create_rectangle(left+1,top+1,left+21,top+19,fill=DARK,outline='')
                c.create_text(left+11,top+10,text=text.split()[0],fill=color,font=('Segoe UI',9,'bold'))

    def stop(self):
        if self.busy:
            self.job.cancel.set()
            self.stop_btn.configure(state='disabled')
            self.note('正在中止，等当前帧处理完即停止。')

    def close(self):
        if self.busy:
            self.closing=True
            self.stop()
        else:
            self.shutdown()

    def shutdown(self):
        if self.closed:return
        self.closed=True
        if self.job:self.job.cancel.set()
        for timer in (self.poll_id,self.timer):
            if timer:self.after_cancel(timer)
        if self.history and not (self.thread and self.thread.is_alive()):
            self.history.close()
        self.history=self.preview=self.photo=self.last=None
        self.app._video_panel=None
        self.grab_release()
        self.destroy()
