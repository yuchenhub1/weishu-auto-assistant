"""On-demand frozen screenshot. File mode does not consult any game window."""
from pathlib import Path
from datetime import datetime
from queue import SimpleQueue, Empty
from threading import Thread
import tkinter as tk
from tkinter import filedialog,messagebox
import numpy as np
from PIL import Image,ImageTk,ImageOps
from PIL.PngImagePlugin import PngInfo
import dashboard215,game_ui,screen_test

BG='#112338'
FG='#e4effa'
HINT='#adc4d9'
ACCENT='#006c76'


def open_panel(app):
    if app._is_busy_ui() or app._bench_editing or app._capture_overlay is not None:
        return
    app._cancel_countdown(quiet=True)
    if getattr(app,'_screen_panel',None) and app._screen_panel.winfo_exists():
        app._screen_panel.lift()
        return app._screen_panel
    panel=Panel(app)
    app._screen_panel=panel
    return panel


class ScanQueue(SimpleQueue):
    def __init__(self,origin,cache):
        super().__init__()
        self.origin=origin
        self.cache=cache


def work(rgb,path,cfg,queue):
    token=screen_test.bench_cache.set(getattr(queue,'cache',None))
    try:
        if path:
            with Image.open(path) as source:
                if source.width*source.height>16000000:
                    raise ValueError('图片过大，请选用不超过 1600 万像素的游戏截图。')
                rgb=np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
        elif rgb is not None and rgb.flags.writeable:
            rgb=rgb.copy()
            rgb.flags.writeable=False
        result=screen_test.analyze(rgb,cfg)
        result.origin=getattr(queue,'origin','本地截图' if path else '窗口截图')
        queue.put((rgb,screen_test.render(rgb,result),result))
    except Exception as exc:
        queue.put((None,None,str(exc)))
    finally:
        screen_test.bench_cache.reset(token)


class Panel(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app.root)
        self.app=app
        self.title('截图测试  ·  仅识别，不操作游戏')
        self.geometry(f'{min(app.px(1260),int(self.winfo_screenwidth()*.92))}x{min(app.px(930),int(self.winfo_screenheight()*.85))}')
        self.configure(bg=BG)
        self.minsize(min(app.px(825),self.winfo_screenwidth()-45),min(app.px(400),self.winfo_screenheight()-90))
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.queue=SimpleQueue()
        self.busy=False
        self.zoom=False
        self.source=self.rendered=self.photo=None
        self.timer=self.poll_job=self.snap_job=self.source_job=None
        self.root_state=None
        self.closed=False
        self.cache={}
        self.file_name=''
        self.source_path=None
        self.mode=app.game_ui_mode.get()
        self.result=None
        self.origin='本地截图'
        self.saved_parts=set()
        self.instructions=tk.StringVar(self,value='选择普通商店的完整画面。只在点击「保存并应用」时写入标定。')
        self.editing=False
        bar=tk.Frame(self,bg=BG)
        bar.pack(fill='x',padx=12,pady=(12,6))
        def button(caption,action,host=bar):
            b=tk.Button(host,text=caption,command=action,relief='flat',bg=ACCENT,fg='white',
                        activebackground='#108790',activeforeground='white',disabledforeground='#779fa4',
                        font=('Microsoft YaHei UI',10),padx=10,pady=6,cursor='hand2')
            b.pack(side='left',padx=(0,7))
            return b
        self.load_button=button('打开本地截图',self.choose)
        self.capture_button=button('截取游戏窗口',self.capture)
        self.repeat_button=button('重新检测',self.repeat)
        self.zoom_button=button('原图大小',self.toggle)
        self.export_button=button('保存标注图',self.save)
        self.ui=tk.Menubutton(bar,bg='#274059',fg=FG,padx=10,pady=6,cursor='hand2')
        menu=tk.Menu(self.ui,tearoff=False)
        for k,v in game_ui.MODES.items():
            menu.add_radiobutton(label=v,variable=app.game_ui_mode,value=k,command=self.change)
        self.ui.configure(menu=menu)
        self.ui.pack(side='right')
        self.sync()
        self.msg=tk.StringVar(value='选择本地截图即可测试。截取游戏窗口仅在主动点击时执行，不会启动游戏。')
        self.notice=tk.Label(self,textvariable=self.msg,anchor='w',bg=BG,fg=HINT,padx=14,pady=6,
                 font=('Microsoft YaHei UI',10),wraplength=app.px(740),justify='left')
        self.notice.pack(fill='x')
        self.notice.bind('<Configure>',lambda e:self.notice.configure(wraplength=max(e.width-50,100)))
        footer=tk.Frame(self,bg='#183149',padx=12,pady=9)
        footer.pack(side='bottom',fill='x')
        hint=tk.Label(footer,textvariable=self.instructions,bg=footer['bg'],fg='#c1daeb',
                      font=app.f_small,justify='left',anchor='w',wraplength=app.px(655))
        hint.pack(fill='x',pady=(0,7))
        hint.bind('<Configure>',lambda e:hint.configure(wraplength=max(e.width-8,90)))
        controls=tk.Frame(footer,bg=footer['bg'])
        controls.pack(fill='x')
        self.five=button('①  校正五区',lambda:self.edit('five'),controls)
        self.ten=button('②  校正十格',lambda:self.edit('ten'),controls)
        self.details=button('收起明细',self.toggle_details,controls)
        self.report_button=button('导出明细',self.save_details,controls)
        self.finish=button('已核对，进入总览',self.accept,controls)
        self.finish.pack_configure(side='right',padx=0)
        self.finish.configure(bg='#62ebc4',fg='#0f273c',disabledforeground='#639698')
        pane=tk.Frame(self,bg=BG)
        pane.pack(fill='both',expand=True,padx=12,pady=(0,10))
        pane.rowconfigure(0,weight=1)
        pane.columnconfigure(0,weight=1)
        self.canvas=c=tk.Canvas(pane,bg='#0b1c2b',highlightthickness=0)
        c.grid(row=0,column=0,sticky='nsew')
        sx=tk.Scrollbar(pane,orient='horizontal',command=c.xview)
        sy=tk.Scrollbar(pane,orient='vertical',command=c.yview)
        sx.grid(row=1,column=0,sticky='ew')
        sy.grid(row=0,column=1,sticky='ns')
        c.configure(xscrollcommand=sx.set,yscrollcommand=sy.set)
        c.bind('<Configure>',self.resize)
        c.bind('<Button-1>',lambda e:c.scan_mark(e.x,e.y))
        c.bind('<B1-Motion>',lambda e:c.scan_dragto(e.x,e.y,gain=1))
        c.bind('<MouseWheel>',lambda e:c.yview_scroll(-int(e.delta/120),'units'))
        self.detail_box=tk.Frame(pane,bg='#183149',padx=9,pady=6)
        self.detail_box.grid(row=0,column=2,sticky='nsew',padx=(8,0))
        tk.Label(self.detail_box,text='识别明细',font=app.f_body_bold,bg='#183149',fg=FG,anchor='w').pack(fill='x',pady=4)
        self.listing=t=tk.Text(self.detail_box,wrap='char',width=27,height=4,bd=0,
                    highlightthickness=0,state='disabled',bg='#183149',fg=FG,
                    font=app.f_small,spacing3=app.px(4),selectbackground='#246574')
        sc=tk.Scrollbar(self.detail_box,command=t.yview)
        t.configure(yscrollcommand=sc.set)
        sc.pack(side='right',fill='y')
        t.pack(fill='both',expand=True)
        t.tag_configure('title',foreground='#76f3cd',spacing1=app.px(9),font=app.f_body_bold)
        t.tag_configure('warn',foreground='#ffcd85')
        self.show_details(None)
        self.set_busy(False)
        self.grab_set()

    def toggle_details(self):
        if self.detail_box.winfo_manager():
            self.detail_box.grid_remove()
            self.details.configure(text='展开明细')
        else:
            self.detail_box.grid()
            self.details.configure(text='收起明细')

    def show_details(self,result):
        t=self.listing
        t.configure(state='normal')
        t.delete('1.0','end')
        def add(text,tag=''):
            t.insert('end',text+'\n',tag)
        if not result:
            for title,note in [('01  准备画面','请保留完整六张卡、右下角金色数字、备战区和装备栏。'),
                    ('02  核对识别','黄色表示待核对。匹表示模板相似度，检表示检测置信度，点表示外观匹配点数。'),
                    ('03  修正偏移','使用下方按钮在同一张完整截图上分别标定五区和十格。保存后自动复测。')]:
                add(title,'title')
                add(note)
        else:
            add(self.origin+'   '+str(self.source.shape[1])+' × '+str(self.source.shape[0]),'title')
            if self.file_name:add(self.file_name)
            for line in result.warnings:add(line,'warn')
            for title,marks in result.groups():
                add(title,'title')
                for mark in marks:
                    add(mark.text.replace('\n','   '),'warn' if mark.color==screen_test.AMBER else '')
            add('分数说明','title')
            for line in result.notes:add(line)
        t.yview_moveto(0)
        t.configure(state='disabled')

    def accept(self):
        if self.busy or self.editing or self.closed or not self.result:return
        if self.result.review_blocked:return
        self.close()
        self.app.ui.finish_scan()

    def edit(self,part):
        if part not in ('five','ten') or not self.can_edit():return
        a=self.app
        if not a.var_relative.get():
            self.instructions.set('请关闭测试，到「窗口与标定」开启窗口相对坐标后再校正。')
            return
        self.editing=a._bench_editing=True
        self.grab_release()
        self.withdraw()
        rgb=self.source
        size=(rgb.shape[1],rgb.shape[0])
        committed=False
        def saved():
            nonlocal committed
            committed=True
            self.saved_parts.add(part)
        def finish():
            overlay=a._capture_overlay
            if overlay:
                overlay.grab_release()
                overlay.destroy()
            a._capture_overlay=None
            self.editing=a._bench_editing=False
            self.deiconify()
            self.lift()
            self.grab_set()
            if committed:self.repeat()
        try:
            # Re-opening an editor on the same frame must keep manual corrections.
            automatic=part not in self.saved_parts
            if part=='five':
                a._show_region_editor(rgb,automatic,(0,0),size,finish,from_image=True,saved=saved)
            else:
                a._show_ten_editor(rgb,automatic,(0,0),size,finish,saved=saved)
        except Exception as exc:
            finish()
            self.notice.configure(fg='#ff9d9d')
            self.msg.set('标定失败，'+str(exc))
            a.ui.error('标定失败',str(exc))

    def sync(self):
        self.ui.configure(text='UI  '+game_ui.MODES[self.app.game_ui_mode.get()]+'  ▾')

    def change(self):
        if self.closed:return
        selected=self.app.game_ui_mode.get()
        if self.busy or self.editing:
            self.app.game_ui_mode.set(self.mode)
            return
        if selected==self.mode:return
        if not self.app._save_config_silent():
            self.app.game_ui_mode.set(self.mode)
            self.sync()
            self.notice.configure(fg='#ff9d9d')
            self.msg.set('UI 比例未保存，已恢复原设置。请检查配置和目录写入权限。')
            return
        self.mode=selected
        self.sync()
        if self.source is not None:
            self.repeat()

    def close(self):
        if self.editing or self.closed:return
        self.destroy()

    def destroy(self):
        if self.closed:return
        self.closed=True
        for job in (self.timer,self.poll_job,self.snap_job,self.source_job):
            if job:self.after_cancel(job)
        self.restore_root()
        if getattr(self.app,'_screen_panel',None) is self:
            self.app._screen_panel=None
        self.photo=self.source=self.rendered=self.queue=self.cache=None
        super().destroy()

    def restore_root(self):
        if self.root_state and self.root_state!='withdrawn' and not getattr(self.app,'_closing',False):
            self.app.root.state(self.root_state)
        self.root_state=None

    def can_edit(self):
        if self.closed or self.busy or self.editing or not self.result or self.source is None:
            return False
        h,w=self.source.shape[:2]
        return (self.result.state=='普通商店' and h>=360 and abs(w/h-16/9)<=.025
                and sum(m.lane=='card' for m in self.result.marks)==6)

    def set_busy(self,flag):
        self.busy=flag
        for b in (self.load_button,self.capture_button,self.ui):
            b.configure(state='disabled' if flag else 'normal')
        for b in (self.export_button,self.report_button,self.repeat_button,self.zoom_button):
            b.configure(state='disabled' if flag or self.rendered is None else 'normal')

        full=self.can_edit()
        for w in (self.five,self.ten):w.configure(state='normal' if full else 'disabled')
        self.five.configure(text='五区已保存  ✓' if 'five' in self.saved_parts else '①  校正五区')
        self.ten.configure(text='十格已保存  ✓' if 'ten' in self.saved_parts else '②  校正十格')
        ready=not flag and self.result is not None and not self.result.review_blocked
        self.finish.configure(state='normal' if ready else 'disabled')

    def choose(self):
        self.source_job=None
        if self.closed or self.busy or self.editing:return
        path=filedialog.askopenfilename(parent=self,title='打开游戏客户区或完整商店六格截图',
                filetypes=[('截图','*.png *.jpg *.jpeg *.webp *.bmp')])
        if path:
            self.start(path=path)

    def capture(self):
        self.source_job=None
        if self.closed or self.busy or self.editing:
            return
        self.saved_parts.clear()
        self.cache={}
        self.file_name=''
        self.source_path=None
        self.origin='窗口截图'
        self.result=self.source=self.rendered=None
        self.show_details(None)
        self.instructions.set('正在截取游戏窗口。请保持画面不动。')
        self.set_busy(True)
        self.redraw()
        self.grab_release()
        self.withdraw()
        self.root_state=self.app.root.state()
        self.app.root.withdraw()
        self.snap_job=self.after(480,self.snap)

    def snap(self):
        self.snap_job=None
        if self.closed:return
        try:
            cfg=self.app._read_config_from_ui()
            view=self.app._view_backend()
            rgb=dashboard215.capture(view,cfg,view.client_origin(cfg.target_window))
        except Exception as exc:
            self.msg.set('截图失败，'+str(exc))
            self.notice.configure(fg='#ff9d9d')
            self.app.ui.error('截图失败',str(exc))
            self.instructions.set('关闭测试后重新选择窗口，让普通商店完整露出。也可以改用本地截图。')
            return
        finally:
            self.restore_root()
            self.deiconify()
            self.lift()
            self.grab_set()
            self.set_busy(False)
            self.redraw()
        self.start(rgb=rgb)

    def repeat(self):
        if self.source is not None and not self.busy:
            self.start(rgb=self.source)

    def start(self,rgb=None,path=None):
        if self.closed or self.busy or self.editing:return
        if path or rgb is not self.source:
            self.origin='本地截图' if path else '窗口截图'
            self.file_name=Path(path).name if path else ''
            self.source_path=Path(path).absolute() if path else None
            self.saved_parts.clear()
            self.cache={}
        self.queue=ScanQueue(self.origin,self.cache)
        self.result=self.source=self.rendered=None
        self.show_details(None)
        try:
            cfg=self.app._read_config_from_ui()
        except Exception as exc:
            self.msg.set(str(exc))
            self.notice.configure(fg='#ff9d9d')
            self.app.ui.error('截图配置错误',str(exc))
            self.set_busy(False)
            self.redraw()
            return
        self.set_busy(True)
        self.notice.configure(fg=HINT)
        self.msg.set('正在识别商店、资金、备战区和装备格…')
        self.instructions.set('仅分析当前图片，不会点击或购买。')
        self.redraw()
        Thread(target=work,args=(rgb,path,cfg,self.queue),daemon=True).start()
        self.poll_job=self.after(40,self.poll)

    def poll(self):
        if self.closed:return
        self.poll_job=None
        try:
            self.source,self.rendered,result=self.queue.get_nowait()
        except Empty:
            self.poll_job=self.after(40,self.poll)
            return
        self.result=result if self.rendered is not None else None
        if self.result:self.result.origin=self.origin
        self.show_details(self.result)
        self.set_busy(False)
        if self.rendered is None:
            self.instructions.set('重新选择完整的 16∶9 游戏客户区截图，去掉黑边、桌面和窗口标题。')
            self.msg.set('未能测试，'+result)
            self.notice.configure(fg='#ff9d9d')
            self.app.ui.error('截图测试失败',result)
        else:
            self.app.ui.record_scan(result,self.origin)
            self.finish.configure(text='已核对，进入总览' if result.state=='普通商店' else '返回启动引导')
            if result.state=='仅商店裁图':
                self.instructions.set('这张裁图只能核对六格卡名。导入完整游戏截图后才能校正五区和十格。')
            elif screen_test.SHOP_OPENING in result.warnings:
                self.instructions.set(screen_test.SHOP_OPENING)
            elif screen_test.CARDS_RISING in result.warnings:
                self.instructions.set(screen_test.CARDS_RISING)
            elif result.state!='普通商店':
                self.instructions.set('尚未确认普通商店。请关闭遮挡和弹窗，展开六张商店卡后重新截图。')
            elif result.wrong_mode:
                self.instructions.set('请在右上角改用自动检测或与截图一致的 UI 比例。复测后再核对。')
            elif result.shop_conflict:
                self.instructions.set('原商店框与截图不符，请先校正五区。保存后将重新核对六张卡。')
            elif result.refresh_conflict:
                self.instructions.set('刷新点偏离已确认的按钮，请先校正五区，把十字放在黄色刷新按钮中心。')
            elif 'five' in self.saved_parts and 'ten' not in self.saved_parts:
                self.instructions.set('已按新五区重新识别。下一步请校正十格，空位也要保留。')
            elif {'five','ten'}<=self.saved_parts:
                self.instructions.set('五区和十格均已保存并复测。请核对资金、卡名和黄框，再进入总览。')
            else:
                self.instructions.set('请核对资金、六张卡和十格位置。黄框需人工核对。可直接校正本图，保存后自动复测。')
            text=self.origin+'    '+result.headline()
            warning='  '.join(result.warnings)
            if warning:
                text+='    '+(warning if len(warning)<=60 else f'{len(result.warnings)} 条提示，请查看明细')
            self.msg.set(text)
            self.notice.configure(fg='#ffd68a' if result.warnings else '#8bebd4')
            if self.app.ui.message and self.app.ui.message[0] in ('截图失败','截图测试失败'):
                self.app.ui.dismiss()
            self.app._log('截图测试  '+text)
        self.redraw()

    def exportable(self,path):
        if not path:return False
        dest=Path(path)
        if self.source_path and (dest.absolute()==self.source_path or
                (dest.exists() and self.source_path.exists() and dest.samefile(self.source_path))):
            self.notice.configure(fg='#ffd68a')
            self.msg.set('请另选文件名保存，保留未标注的原图以便后续校正。')
            return False
        return True

    def save(self):
        if self.busy or self.rendered is None:return
        path=filedialog.asksaveasfilename(parent=self,defaultextension='.png',
              filetypes=[('PNG 标注图','*.png')],initialfile=datetime.now().strftime('截图测试_%Y%m%d_%H%M%S.png'))
        try:
            if self.exportable(path):
                info=PngInfo()
                info.add_itxt('Description',self.result.report(self.source.shape[1::-1]))
                self.rendered.save(path,format='PNG',pnginfo=info)
                self.msg.set('已保存  '+str(path))
        except OSError as exc:
            messagebox.showerror('保存失败',str(exc),parent=self)

    def save_details(self):
        if self.busy or self.result is None:return
        path=filedialog.asksaveasfilename(parent=self,defaultextension='.txt',
              filetypes=[('识别明细','*.txt')],initialfile=datetime.now().strftime('截图明细_%Y%m%d_%H%M%S.txt'))
        try:
            if self.exportable(path):
                data=self.result.report(self.source.shape[1::-1])
                if self.file_name:data=self.file_name+'\n'+data
                Path(path).write_text(data,encoding='utf-8-sig')
                self.msg.set('已保存明细  '+str(path))
        except OSError as exc:
            messagebox.showerror('保存失败',str(exc),parent=self)

    def toggle(self):
        self.zoom=not self.zoom
        self.zoom_button.configure(text='适应窗口' if self.zoom else '原图大小')
        self.redraw()

    def resize(self,event):
        if self.timer:
            self.after_cancel(self.timer)
        self.timer=self.after(70,self.redraw)

    def redraw(self):
        if self.timer:self.after_cancel(self.timer)
        self.timer=None
        c=self.canvas
        c.delete('all')
        w,h=c.winfo_width(),c.winfo_height()
        im=self.rendered
        if im is None:
            self.photo=None
            c.configure(scrollregion=(0,0,w,h))
            c.create_text(w//2,h//2,fill=HINT,font=('Microsoft YaHei UI',14),
                text='正在识别…' if self.busy else '请打开本地截图，或截取游戏窗口',width=max(100,w-55),justify='center')
            return
        if not self.zoom:
            im=ImageOps.contain(im,(max(10,w),max(10,h)),Image.Resampling.LANCZOS)
        self.photo=ImageTk.PhotoImage(im,master=self)
        c.create_image(max(0,(w-im.width)//2),max(0,(h-im.height)//2),anchor='nw',image=self.photo)
        c.configure(scrollregion=(0,0,max(w,im.width),max(h,im.height)))
        c.xview_moveto(0)
        c.yview_moveto(0)

