"""Offline material review. Decoding a package never changes the active roster."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import materials
from tk_traces import watch_write


NAV, INK, MUTED = '#0e2133', '#162d43', '#536980'
BG, PAPER = '#eef3f7', '#ffffff'
TEAL, MINT = '#00776f', '#61ebc4'
WARN, ERROR = '#915209', '#b51c39'
WAIT, SKIP = 'wait', 'skip'
HELP = ('ZIP 根目录放 materials.json 和对应的 PNG 文件。可用子目录，每包最多 50 条、32 MiB。'
        '单张 PNG 不超过 4 MiB。每名干员在同一包里只写一次。\n\n'
        '{"version": 1, "items": [\n'
        '  {"name": "干员名", "skin": "时装名",\n'
        '   "card": "card.png", "body": "body.png"}\n'
        ']}\n\n'
        'skin 可省略。新增干员须同时提供商店文字图和备战本体图。'
        '更新时可只提供一张，另一张沿用原图。')


@dataclass
class Row:
    item: object
    matches: tuple
    target: int | str | None

    @property
    def action(self):
        if self.target == SKIP:
            return '跳过'
        if self.target == WAIT:
            return '待选' if self.matches else '缺图'
        return '新增' if self.target is None else '更新'


def review(items, roster):
    """Do not infer consent to update, even if a name matches only one entry."""
    rows = []
    for item in items:
        matches = tuple(i for i, name in roster.items() if materials.name_key(name) == materials.name_key(item.name))
        target = WAIT if matches or not (item.card and item.body) else None
        rows.append(Row(item, matches, target))
    return rows


def _roster_paths(app):
    # Two profiles can have the exact same names and indices but distinct images.
    return tuple(map(str,app.template_paths)), tuple(map(str,app.template_bodies))


def _read_pack(path, out):
    try:
        out.put((materials.read_pack(path), ''))
    except Exception as exc:
        out.put((None, str(exc) or '无法读取离线包'))


def _preview(source, size, master):
    if not isinstance(source,bytes) and str(source).startswith(('\\\\','//')):
        raise ValueError('仅显示本地图片')
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError('原图太大')
        original = f'{image.width} × {image.height}'
        ratio = min(size[0]/image.width, size[1]/image.height, 3.)
        dims = tuple(max(1, round(v*ratio)) for v in image.size)
        thumb = image.convert('RGBA').resize(dims, Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(thumb, master=master), original


def open_dialog(app):
    dialog = getattr(app, '_materials_dialog', None)
    if dialog is not None and dialog.winfo_exists():
        dialog.lift()
        return dialog
    if (app._is_busy_ui() or app._closing or app._bench_editing or
            getattr(app,'_video_panel',None) is not None or getattr(app,'_offline_dialog',False) or
            app._capture_overlay is not None or app._screen_panel is not None or
            app._hotkey_capture is not None or app.root.grab_current() is not None):
        return None
    app._cancel_countdown(quiet=True)
    dialog = Dialog(app)
    app._materials_dialog = dialog
    app._bench_editing = True
    return dialog


class Dialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app.root)
        self.app, self.p = app, app.px
        self.title('离线素材库')
        self.configure(bg=BG)
        self.transient(app.root)
        p = self.p
        w = min(p(960), self.winfo_screenwidth()-42)
        h = min(p(645), self.winfo_screenheight()-88)
        self.minsize(min(w, p(780)), min(h, p(516)))
        self.geometry(f'{w}x{h}+{(self.winfo_screenwidth()-w)//2}+{(self.winfo_screenheight()-h)//2-p(10)}')
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<Escape>', self.close)
        self.closed = self.busy = self.saving = False
        self.poll_job = None
        self.mode = None
        self.paths = {'card': None, 'body': None}
        self.rows = []
        self.index = 0
        self.roster = materials.roster(app)
        self.name, self.skin = tk.StringVar(self), tk.StringVar(self)
        self.target_ids = []
        self.images = {}
        self._build()
        watch_write(self, self.name, self.changed)
        watch_write(self, self.skin, self.changed)
        self.switch('single')
        self.grab_set()

    def label(self, parent, text, font=None, color=INK, **kw):
        return tk.Label(parent, text=text, bg=parent['bg'], fg=color, bd=0,
                        padx=0, pady=0, anchor='w', justify='left',
                        font=font or self.app.f_small, **kw)

    def button(self, parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, relief='flat', bd=0,
                         font=self.app.f_button, cursor='hand2', padx=self.p(11), pady=self.p(6),
                         bg=TEAL if primary else '#e8f0f5', fg=PAPER if primary else INK,
                         disabledforeground='#accac7' if primary else '#8091a2',
                         activebackground='#075e5b' if primary else '#d0e4e8',
                         activeforeground=PAPER if primary else INK)

    def _build(self):
        a, p = self.app, self.p
        header = tk.Frame(self, bg=NAV, padx=p(18), pady=p(11))
        header.pack(fill='x')
        self.label(header, '离线素材库', a.f_section, PAPER).pack(side='left')
        self.label(header, '校验图片后预览，确认导入才会写入名单', color='#c1d5e6').pack(side='left', padx=p(16))
        self.count = self.label(header, '', a.f_body_bold, MINT)
        self.count.pack(side='right')
        footer = tk.Frame(self, bg=PAPER, padx=p(15), pady=p(10))
        footer.pack(side='bottom', fill='x')
        self.confirm = self.button(footer, '确认导入', self.apply, True)
        self.confirm.pack(side='right')
        self.button(footer, '关闭', self.close).pack(side='right', padx=p(9))
        self.status = tk.Text(footer, height=2, width=12, bg=PAPER, bd=0, highlightthickness=0,
                              cursor='arrow', font=a.f_small, wrap='char', state='disabled')
        scroll = ttk.Scrollbar(footer, command=self.status.yview)
        scroll.pack(side='right', fill='y')
        self.status.configure(yscrollcommand=scroll.set)
        self.status.pack(fill='both', expand=True)
        main = tk.Frame(self, bg=BG)
        main.pack(fill='both', expand=True, padx=p(12), pady=p(12))
        main.columnconfigure(0, weight=4, uniform='panes')
        main.columnconfigure(1, weight=6, uniform='panes')
        main.rowconfigure(0, weight=1)
        left = tk.Frame(main, bg=PAPER, padx=p(14), pady=p(12))
        left.grid(row=0, column=0, sticky='nsew', padx=(0,p(10)))
        right = tk.Frame(main, bg=PAPER, padx=p(14), pady=p(12))
        right.grid(row=0, column=1, sticky='nsew')
        tabs = tk.Frame(left, bg=PAPER)
        tabs.pack(fill='x', pady=(0,p(10)))
        self.tabs = {}
        for mode, text in (('single','单个干员'), ('batch','批量导入 ZIP')):
            b = self.button(tabs, text, lambda key=mode:self.switch(key))
            b.pack(side='left', fill='x', expand=True, padx=1)
            self.tabs[mode] = b
        self.single = tk.Frame(left, bg=PAPER)
        self.batch = tk.Frame(left, bg=PAPER)
        self._single()
        self._batch()
        self._comparison(right)

    def _single(self):
        a, p = self.app, self.p
        self.check = self.button(self.single, '校验并预览', self.prepare)
        self.check.pack(side='bottom', fill='x', pady=(p(5),0))
        # Keep the preview action reachable when a large UI font wraps the hints.
        canvas = tk.Canvas(self.single,bg=PAPER,bd=0,highlightthickness=0,width=1,height=1)
        scroll = ttk.Scrollbar(self.single,command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(fill='both',expand=True)
        self.form = f = tk.Frame(canvas,bg=PAPER)
        window = canvas.create_window(0,0,window=f,anchor='nw')
        def fit(*_):
            w,h = canvas.winfo_width(),canvas.winfo_height()
            canvas.itemconfigure(window,width=w)
            canvas.configure(scrollregion=(0,0,w,max(h,f.winfo_reqheight())))
            if f.winfo_reqheight()>h:
                if not scroll.winfo_manager():scroll.pack(side='right',fill='y',before=canvas)
            else:
                scroll.pack_forget()
                canvas.yview_moveto(0)
        canvas.bind('<Configure>',fit)
        f.bind('<Configure>',fit)
        def wheel(event):
            if str(event.widget).startswith(str(canvas)) and scroll.winfo_manager():
                canvas.yview_scroll(-int(event.delta/120),'units')
        self.bind('<MouseWheel>',wheel)
        self.label(f,'干员姓名', a.f_body_bold).pack(fill='x')
        self.names = ttk.Combobox(f, values=sorted(set(self.roster.values())),
                                  textvariable=self.name, font=a.f_body, width=10)
        self.names.pack(fill='x', pady=(p(3),p(8)))
        self.label(f,'时装名（随本体图保存，可选）', a.f_body_bold).pack(fill='x')
        ttk.Entry(f, textvariable=self.skin, font=a.f_body, width=10).pack(fill='x', pady=(p(3),p(8)))
        self.file_labels = {}
        for key,title,hint in [('card','商店文字图','裁出一张卡的姓名和盟约，不含价格或插画。'),
                               ('body','备战本体图','保留头部和躯干，避开角标、特效和邻格。')]:
            row = tk.Frame(f, bg=PAPER)
            row.pack(fill='x', pady=(p(5),p(4)))
            self.button(row, '选择'+title, lambda k=key:self.pick(k)).pack(side='left')
            self.button(row, '清除', lambda k=key:self.set_file(k,None)).pack(side='right')
            label = self.label(f, '未选择 PNG', color=TEAL)
            label.pack(fill='x')
            self.file_labels[key] = label
            tip = self.label(f, hint, color=MUTED, wraplength=p(270))
            tip.pack(fill='x', pady=(p(3),p(4)))
            tip.bind('<Configure>',lambda e:e.widget.configure(wraplength=max(80,e.width-4)))

    def _batch(self):
        f, a, p = self.batch, self.app, self.p
        bar = tk.Frame(f, bg=PAPER)
        bar.pack(fill='x')
        self.choose_zip = self.button(bar,'打开离线包',self.pick_pack,True)
        self.choose_zip.pack(side='left')
        self.button(bar,'格式示例',lambda:messagebox.showinfo('离线包格式',HELP,parent=self)).pack(side='right')
        self.pack_name = self.label(f,'未选择 ZIP', color=MUTED)
        self.pack_name.pack(fill='x',pady=p(8))
        self.summary = self.label(f,'',a.f_small,TEAL)
        self.summary.pack(side='bottom',fill='x',pady=(p(7),0))
        frame = tk.Frame(f,bg=BG)
        frame.pack(fill='both',expand=True)
        self.listing = tk.Listbox(frame, relief='flat', bg=BG, fg=INK, font=a.f_body, width=10,
                                  selectbackground=TEAL, selectforeground=PAPER, exportselection=False,
                                  height=4, activestyle='none', bd=0, highlightthickness=0)
        scroll = ttk.Scrollbar(frame, command=self.listing.yview)
        scroll.pack(side='right',fill='y')
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.pack(fill='both',expand=True)
        self.listing.bind('<<ListboxSelect>>', self.select)

    def _comparison(self, f):
        a, p = self.app, self.p
        self.title_label = self.label(f,'',a.f_section)
        self.title_label.pack(fill='x')
        self.target = ttk.Combobox(f, state='disabled', font=a.f_body, width=10)
        self.target.pack(fill='x',pady=(p(8),p(6)))
        self.target.bind('<<ComboboxSelected>>',self.choose_target)
        self.identity = self.label(f,'', color=MUTED, wraplength=p(350))
        self.identity.pack(fill='x')
        self.identity.bind('<Configure>',lambda e:e.widget.configure(wraplength=max(80,e.width-2)))
        tip = self.label(f,'导入后先停用，并清除分组、自动卖、精锐卖和用币选项。请到「干员与装备」重新设置并启用。',
                         color=WARN,wraplength=p(340))
        tip.pack(side='bottom',fill='x',pady=(p(8),0))
        tip.bind('<Configure>',lambda e:e.widget.configure(wraplength=max(80,e.width-2)))
        board = tk.Frame(f,bg=PAPER)
        board.pack(fill='both',expand=True,pady=(p(6),0))
        self.tiles = {}
        for i,title in enumerate(('当前名单','导入后')):
            board.columnconfigure(i,weight=1,uniform='images')
            self.label(board,title,a.f_body_bold,TEAL if i else INK).grid(row=0,column=i,sticky='ew',padx=p(3))
            for j,key in enumerate(('card','body')):
                pos = 1+2*j
                board.rowconfigure(pos,weight=j+2,uniform='pictures')
                box = tk.Frame(board,bg='#192f43' if i else '#273c50',width=1,height=1)
                box.grid(row=pos,column=i,sticky='nsew',padx=p(3),pady=(p(6),p(3)))
                pic = tk.Label(box, bg=box['bg'], fg='#bdd1df', font=a.f_small, bd=0)
                pic.place(relx=.5,rely=.5,anchor='center')
                cap = self.label(board,'',color=MUTED)
                cap.grid(row=pos+1,column=i,sticky='ew',padx=p(3))
                self.tiles[i,key] = (pic,cap)
                box.bind('<Configure>',lambda e,k=(i,key):self.draw(k))

    def say(self, text, color=MUTED):
        self.status.configure(state='normal', fg=color)
        self.status.delete('1.0','end')
        self.status.insert('1.0',text)
        self.status.configure(state='disabled')
        self.status.yview_moveto(0)

    def switch(self, mode):
        if self.busy or self.saving or mode==self.mode:return
        self.mode = mode
        for key,b in self.tabs.items():
            b.configure(bg=TEAL if key==mode else '#e8f0f5', fg=PAPER if key==mode else INK)
        self.single.pack_forget()
        self.batch.pack_forget()
        (self.single if mode=='single' else self.batch).pack(fill='both',expand=True)
        self.reset()

    def reset(self):
        self.rows = []
        self.index = 0
        self.listing.delete(0,'end')
        self.pack_name.configure(text='未选择 ZIP')
        self.refresh()
        self.say('输入新姓名或从下拉框选已有干员。新增需两张 PNG，换装只需更新本体图。' if self.mode=='single'
                 else '请选择带 materials.json 的本地 ZIP。可以逐项核对，也可跳过不想导入的条目。')

    def changed(self, *_):
        if not self.closed and self.mode=='single' and self.rows:
            self.reset()

    def set_file(self, key, path):
        self.paths[key] = path
        self.file_labels[key].configure(text=Path(path).name if path else '未选择 PNG')
        self.changed()

    def pick(self, key):
        path = filedialog.askopenfilename(parent=self,title='选择商店文字图' if key=='card' else '选择备战本体图',
                                          filetypes=[('PNG 图像','*.png')])
        if path:self.set_file(key,path)

    def prepare(self):
        if self.busy or self.saving:return
        self.reset()
        try:
            if self.skin.get().strip() and not self.paths['body']:
                raise ValueError('保存时装名需要备战本体图。只更新商店文字图时，请将时装名留空。')
            item = materials.prepare(self.name.get().strip(), skin=self.skin.get().strip(), **self.paths)
            self.present([item])
        except (ValueError, OSError) as exc:
            self.say(str(exc),ERROR)

    def pick_pack(self):
        if self.busy or self.saving:return
        path = filedialog.askopenfilename(parent=self,title='打开离线素材包',filetypes=[('离线素材包','*.zip')])
        if not path:return
        self.reset()
        self.busy = True
        self.choose_zip.configure(state='disabled')
        self.pack_name.configure(text=Path(path).name)
        self.say('正在校验清单和图片，尚未写入名单。',TEAL)
        self.out = SimpleQueue()
        Thread(target=_read_pack,args=(path,self.out),daemon=True).start()
        self.poll_job = self.after(40,self.poll)

    def poll(self):
        self.poll_job = None
        if self.closed:return
        try:
            items,error = self.out.get_nowait()
        except Empty:
            self.poll_job = self.after(40,self.poll)
            return
        self.busy = False
        self.choose_zip.configure(state='normal')
        if error:self.say(error,ERROR)
        else:self.present(items)

    def present(self, items):
        self.roster = materials.roster(self.app)
        self.reviewed_paths = _roster_paths(self.app)
        self.rows = review(items,self.roster)
        self.index = 0
        self.refresh()
        self.instructions()

    def instructions(self):
        if not self.rows:
            self.say('没有可导入的素材。',WARN)
        elif any(row.target==WAIT for row in self.rows):
            self.say('同名更新需要指定原条目。缺少图片的新干员请补齐两图，或在批量导入时跳过。',WARN)
        else:
            self.say('请核对姓名和两张图片。未提供的图片沿用原图。',TEAL)

    def select(self, *_):
        selected = self.listing.curselection()
        if selected and selected[0]!=self.index:
            self.index = selected[0]
            self.show_row()

    def choose_target(self, *_):
        i = self.target.current()
        if self.rows and 0<=i<len(self.target_ids):
            self.rows[self.index].target = self.target_ids[i]
            self.refresh()
            self.instructions()

    def refresh(self):
        self.count.configure(text=f'名单中已有 {len(self.roster)} 个条目')
        self.listing.delete(0,'end')
        for i,row in enumerate(self.rows):
            self.listing.insert('end',f'  {row.action}   {row.item.name}')
            if row.target==WAIT:self.listing.itemconfigure(i,fg=WARN)
            if row.target==SKIP:self.listing.itemconfigure(i,fg=MUTED)
        if self.rows:
            self.listing.selection_set(self.index)
            self.listing.see(self.index)
        unresolved = sum(row.target==WAIT for row in self.rows)
        adding = sum(row.target is None for row in self.rows)
        updating = sum(isinstance(row.target,int) for row in self.rows)
        self.summary.configure(text=f'新增 {adding}    更新 {updating}    待处理 {unresolved}')
        ready = adding+updating and not unresolved
        self.confirm.configure(state='normal' if ready else 'disabled',
                               text=f'确认导入 {adding+updating} 项' if ready else '确认导入')
        self.show_row()

    def show_row(self):
        row = self.rows[self.index] if self.rows else None
        self.images = {}
        self.target_ids = []
        if row is None:
            self.title_label.configure(text='图像预览')
            self.target.configure(state='disabled',values=())
            self.target.set('等待选择素材')
            self.identity.configure(text='详情姓名库未收录的干员不能自动出售。',fg=MUTED)
        else:
            item = row.item
            self.title_label.configure(text=item.name+('  ·  '+item.skin if item.skin and item.body else ''))
            choices = {}
            if row.matches:
                choices[WAIT] = '同名干员，请指定要更新的条目'
                for idx in row.matches:
                    state='已启用' if self.app._is_template_enabled(idx) else '已停用'
                    choices[idx]=f'更新第 {idx+1} 项  ·  {self.roster[idx]}  ·  {state}'
            elif row.target==WAIT or not (item.body and item.card):
                choices[WAIT]='新增需同时提供商店文字图和备战本体图'
            else:
                choices[None]='新增干员'
            if self.mode=='batch':choices[SKIP]='本次跳过'
            self.target_ids=list(choices)
            self.target.configure(state='readonly' if len(choices)>1 else 'disabled',values=list(choices.values()))
            self.target.current(self.target_ids.index(row.target))
            known = materials.known_name(item.name)
            self.identity.configure(text='详情姓名库已收录。自动出售前仍需独立核验。' if known else
                                    '详情姓名库未收录，不能自动出售。',fg=TEAL if known else WARN)
            idx = row.target if isinstance(row.target,int) else None
            if idx is None and len(row.matches)==1:idx=row.matches[0]
            for key,paths in [('card',self.app.template_paths),('body',self.app.template_bodies)]:
                old = paths[idx] if idx is not None and idx<len(paths) else None
                self.images[0,key] = old
                self.images[1,key] = getattr(item,key) or old
        for key in self.tiles:self.draw(key)

    def draw(self, key):
        pic,cap = self.tiles[key]
        col,kind = key
        title = ('原卡面' if col==0 else '商店文字') if kind=='card' else '备战本体'
        source=self.images.get(key)
        photo=None
        desc='未选择'
        if source:
            size=(max(1,pic.master.winfo_width()-8),max(1,pic.master.winfo_height()-8))
            try:
                photo,desc = _preview(source,size,self)
                if col and not isinstance(source,bytes):desc='沿用原图'
            except (ValueError,OSError,Image.DecompressionBombError):
                desc='图片不可读'
        elif self.rows:
            desc='无原图' if not col else '缺少图片'
        pic.configure(image=photo or '',text='' if photo else desc)
        pic.photo=photo
        cap.configure(text=title+('   '+desc if photo else ''))

    def apply(self):
        if (self.busy or self.saving or self.closed or self.app._closing or self.app._is_busy_ui()
                or any(row.target==WAIT for row in self.rows)):return
        selected=[row for row in self.rows if row.target!=SKIP]
        if not selected:return
        updates=[row.item.name for row in selected if row.target is not None]
        self.saving=True
        try:
            if updates:
                names='、'.join(updates[:6])+('等' if len(updates)>6 else '')
                if not messagebox.askokcancel('确认更新名单',
                        f'将更新 {len(updates)} 项，包括{names}。\n\n更新后这些条目会停用，原分组、自动卖、精锐卖和用币选项将清除。'
                        '旧图片文件会保留。',parent=self,default='cancel'):
                    return
            if self.closed or self.app._closing or self.app._is_busy_ui():return
            if self.roster!=materials.roster(self.app) or self.reviewed_paths!=_roster_paths(self.app):
                self.present([row.item for row in self.rows])
                self.say('名单已变化，请重新核对更新对象。',WARN)
                return
            materials.apply(self.app,[row.item for row in selected],[row.target for row in selected])
        except (ValueError,OSError) as exc:
            self.say(str(exc),ERROR)
            return
        finally:
            self.saving=False
        self.roster=materials.roster(self.app)
        self.names.configure(values=sorted(set(self.roster.values())))
        self.reset()
        self.name.set('')
        self.skin.set('')
        for key in self.paths:self.set_file(key,None)
        note=f'已导入 {len(selected)} 项，其中更新 {len(updates)} 项。请到「干员与装备」核对后启用。'
        self.say(note,TEAL)
        self.app._log(note)

    def close(self, *_):
        if not self.saving:self.destroy()

    def destroy(self):
        if self.closed:return
        self.closed=True
        if self.poll_job:self.after_cancel(self.poll_job)
        if getattr(self.app,'_materials_dialog',None) is self:
            self.app._materials_dialog=None
            self.app._bench_editing=False
        super().destroy()
