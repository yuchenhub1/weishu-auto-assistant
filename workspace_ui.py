"""Tk workspace for the assistant. All navigation and configuration checks are local."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import os
import re
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw

import core
import fund_cycle
import game_ui
import dashboard215
import screen_panel
import strategy_ui
import stack_cards
from threading import Thread
from queue import SimpleQueue, Empty
import workspace_art, startup_check, workspace_tools
from tk_traces import watch_write

NAV='#0e2133'
NAV_ACTIVE='#1b4152'
MINT='#61ebc4'
INK='#162d43'
SECOND='#536980'
PAPER='#ffffff'
BG='#eef3f7'
LINE='#dce5ed'
TEAL='#00776f'
SOFT='#e3f6f1'
RED='#b51c39'
AMBER='#915209'
PAGES={'welcome':'启动引导','home':'运行总览','monitor':'效率与健康','bench':'备战与保护',
       'cal':'窗口与标定','cards':'干员与装备','rules':'买卖策略','prefs':'操作设置',
       'tools':'本地工具','logs':'日志与诊断','guide':'从零开始'}


def purchase_preview(path, role, max_size):
    """Resolve the very same purchase template as the engine, independently of the display alias."""
    try:
        template = core.purchase_template(core.load_template(path), role == fund_cycle.ECON)
        if template.shop_text:
            # The portrait on a preset PNG is only for the roster chooser.
            # shop_names._strip uses the left-hand glyphs, never the card art on the right.
            rgb = template.rgb[:, :111]
            label = '姓名与盟约 · ' + template.shop_text.split('_', 1)[1]
        else:
            rgb = template.rgb
            label = '按原图匹配'
            if re.fullmatch(r'商店_[0-9]{16,20}\.png', path.name, re.I):
                label = '旧版商店截图 · 可能只含头像，请核对或用「识别商店」重新添加'
        preview = Image.fromarray(rgb)
        preview.thumbnail(max_size, Image.Resampling.LANCZOS)
        return preview, label
    except (OSError, ValueError, KeyError, Image.DecompressionBombError):
        return None, '模板无法读取，请重新添加'


def severity(text):
    if text.startswith(('出错，已停止','已停止：','配置错误','启动失败','保存失败','界面异常','配置未保存')):
        return 'error'
    text=text.removeprefix('异常回放已开启')
    if any(k in text for k in ('重试','失败','未能','无法','不一致','异常','待核','警告','不在前台','未通过','未确认','未保存','未找到','不匹配','不符')):
        return 'warn'
    return 'info'


def advice(message):
    # Specific tests precede generic words such as “出售” and “识别”.
    for keys,page,tip in [
        (('保护格','受保护','手动保护'),'bench','查看受保护格位和本轮十格记录，请勿直接解除不确定的保护。'),
        (('交易回放','素材包','配置方案','录像测试'),'tools','请在本地工具中检查文件和诊断开关。'),
        (('初始化','干员图库缺失','文字与盟约','区域定位  '), 'welcome','请确认完整解压了程序和资源，修正后点「重新检查」。'),
        (('排除名单','出售键','三合一'), 'rules','查看买卖策略中的奖励排除和出售设置。'),
        (('命中后点击','命中点击','识别间隔'), 'prefs','检查操作设置中的点击次数和识别间隔。'),
        (('目录权限','写入磁盘','配置未保存','保存失败'), 'logs','确认解压目录可写，再点击「保存配置」。'),
        (('目标窗口','前台','标题包含','客户区','坐标','标定','五区','分辨率','检测区域','连点位置','窗口尺寸'), 'cal','检查目标窗口、相对坐标和五区标定。'),
        (('分组','经济组','叠层组','资金切换','盟约目标','启动时','清仓'), 'rules','检查干员分组、资金上下限和启动保护。'),
        (('本体','模板','未启用','干员图像','识别图像','已启用的干员'), 'cards','检查已启用的卡片，通过「设置」核对模型和卖牌方式。'),
        (('金币','备战区','十格','格位','界面比例','商店','UI','读数','资金','金额','装备槽','卡面'), 'cal','打开「截图测试」查看识别框和分数，核对 UI 比例及标定。'),
        (('晋升','奖励','出售','三合一','卖出','切换','保护','盟约'), 'rules','核对奖励选项和卖牌设置。必要时在「日志与诊断」查看奖励诊断。'),
        (('间隔','阈值','复核','偏移','整数','必须是','毫秒','热键','次数','等待'), 'prefs','检查操作设置中的数值范围和快捷键。')]:
        if any(k in message for k in keys):
            return page,tip
    return 'logs','打开运行日志查看报错前后的操作，必要时导出日志。'


def verify(cfg):
    """Check local configuration and required files. Never query a target window."""
    cfg.validate()
    need=set(cfg.auto_sell_template_indices())|set(cfg.elite_sell_template_indices())
    for i in cfg.enabled_template_indices():
        name=(cfg.template_names[i] if i<len(cfg.template_names) else '') or Path(cfg.templates[i]).stem
        if not Path(cfg.templates[i]).is_file():
            raise ValueError(f'找不到「{name}」的卡片模板，请重新添加。')
        if cfg.fund_cycle and cfg.template_kind_at(i)=='operator' and i<len(cfg.template_roles) and cfg.template_roles[i] in ('stack','economy'):
            need.add(i)
        if i in need and (i>=len(cfg.template_bodies) or not Path(cfg.template_bodies[i]).is_file()):
            raise ValueError(f'找不到「{name}」的本体图，请在「设置」中选择 PRTS 正面模型。')
    for i,path in enumerate(cfg.reward_exclude_templates):
        if cfg.reward_enabled and (i>=len(cfg.reward_exclude_enabled) or cfg.reward_exclude_enabled[i]) and not Path(path).is_file():
            raise ValueError('找不到奖励排除名单中的模板，请在买卖策略里检查排除名单。')
    for path in cfg.coin_templates if cfg.use_coins_template_indices() else []:
        if not Path(path).is_file():
            raise ValueError('金币模板文件缺失，请在干员与装备中重新导入或恢复内置。')


def icon(c,key,color,s):
    """Small vector navigation symbols at the current display scale."""
    def pts(x):return [round(v*s) for v in x]
    def line(*p): c.create_line(*pts(p),fill=color,width=max(1,round(s*1.6)),capstyle='round',joinstyle='round')
    def rect(*p):c.create_rectangle(*pts(p),outline=color,width=max(1,round(s*1.5)))
    def oval(*p):c.create_oval(*pts(p),outline=color,width=max(1,round(s*1.5)))
    if key=='welcome':
        line(3,12,20,3,14,21,10,14,3,12)
        line(10,14,20,3)
    if key=='home':
        for x,y in [(3,3),(13,3),(3,13),(13,13)]:rect(x,y,x+7,y+7)
    if key=='monitor':
        line(2,13,6,13,9,5,14,19,17,10,22,10)
    if key=='bench':
        line(12,2,21,6,20,14,17,18,12,22,7,18,4,14,3,6,12,2)
        line(8,12,11,15,16,9)
    if key=='tools':
        rect(2,6,22,20);line(8,6,8,3,16,3,16,6)
        line(2,12,22,12);rect(10,11,14,14)
    if key=='cal':
        for x,y,i,j in [(3,3,1,1),(20,3,-1,1),(3,20,1,-1),(20,20,-1,-1)]:
            line(x+i*5,y,x,y,x,y+j*5)
        oval(8,8,15,15)
    if key=='cards':
        rect(3,6,17,20);line(7,3,20,3,20,16);oval(8,8,12,12);line(6,17,8,15,12,15,14,17)
    if key=='rules':
        line(3,7,20,7,16,3);line(20,16,3,16,7,20)
    if key=='prefs':
        for i,x in enumerate((8,16,10)):
            y=5+i*7;line(2,y,x-2,y);oval(x-2,y-2,x+2,y+2);line(x+2,y,21,y)
    if key=='logs':
        rect(4,2,19,21)
        for i in (7,12,17):line(8,i,15 if i<17 else 12,i)
    if key=='guide':
        line(2,4,7,4,12,6,17,4,22,4,22,18,17,18,12,20,7,18,2,18,2,4);line(12,6,12,19)


class Workspace:
    def __init__(self,app,assets,slider,font_options):
        self.slider,self.font_options=slider,font_options
        self.a=app
        self.p=app.px
        self.root=root=app.root
        self.page=None
        self.panels={}
        self.nav={}
        self.errors=self.warns=0
        self.message=None
        self.dismissed=False
        self._log_serial=0
        self._row_heights=deque()
        self.log_filter='all'
        self.updated=0.
        self.initialized=False
        self.assets=assets
        root.title(f'{core.APP_NAME}  V{core.VERSION}')
        root.configure(bg=BG)
        self.logo=ImageTk.PhotoImage(Image.open(assets/'icon.png').resize((self.p(43),self.p(43)),Image.Resampling.LANCZOS),master=root)
        root.iconphoto(True,self.logo)
        self.switches=[]
        for enabled in (False,True):
            pic=Image.new('RGB',(156,80),'white')
            d=ImageDraw.Draw(pic)
            d.rounded_rectangle((0,0,140,79),radius=39,fill=TEAL if enabled else '#9daebe')
            left=69 if enabled else 9
            d.ellipse((left,8,left+62,70),fill='white')
            self.switches.append(ImageTk.PhotoImage(pic.resize((self.p(39),self.p(20)),Image.Resampling.LANCZOS),master=root))
        self.style()
        self.sidebar()
        self.main=tk.Frame(root,bg=BG)
        self.main.pack(side='left',fill='both',expand=True)
        self.header()
        self.alert_area=tk.Frame(self.main,bg=BG)
        self.alert_area.configure(height=1)
        self.alert_area.pack(fill='x')
        self.hint=tk.Frame(self.main,bg=BG)
        self.hint.configure(height=1)
        self.hint.pack(fill='x')
        self.tip=self.label(self.hint,'',fg=TEAL,font=app.f_body_bold,wraplength=self.p(540))
        self.tip.configure(textvariable=app.var_tip)
        watch_write(self.tip, app.var_tip, self.tip_changed)
        self.body=tk.Frame(self.main,bg=BG)
        self.local_status=tk.StringVar(root,value='配置保存在本机')
        self.settings_buttons=[]
        self.settings_status=tk.StringVar(root,value='将策略、干员、装备、刷新与购买设置备份为 ZIP。')
        footer=tk.Frame(self.main,bg=PAPER)
        footer.pack(side='bottom',fill='x')
        self.body.pack(fill='both',expand=True)
        self.saved=self.flow(footer,'',width=270)
        self.saved.configure(textvariable=self.local_status)

        self.btn(footer,'保存配置',self.save,primary=True,lock=True).pack(side='right',padx=self.p(16),pady=self.p(4))
        self.btn(footer,'检查配置',self.check).pack(side='right')
        self.saved.pack(side='left',fill='x',expand=True,padx=self.p(18),pady=self.p(7))
        for key in PAGES:
            self.new_page(key)
            getattr(self,'build_'+key)()
        self.show('welcome')
        self.geometry()
        self.initialized=True

    def style(self):
        a=self.a
        s=a.style
        s.configure('.',background=BG,foreground=INK,font=a.f_body)
        s.configure('TButton',padding=(self.p(10),self.p(6)),background='#e3edf5',borderwidth=0,foreground=INK)
        s.map('TButton',background=[('active','#d0e6ef')])
        s.configure('Primary.TButton',foreground='white',background=TEAL)
        s.map('Primary.TButton',background=[('active','#00645f')])
        s.configure('TEntry',padding=self.p(4),fieldbackground=PAPER,bordercolor=LINE)
        s.configure('TNotebook.Tab',padding=(self.p(12),self.p(8)),background=BG)
        s.map('TNotebook.Tab',foreground=[('selected',TEAL)],background=[('selected',PAPER)])
        s.configure('Treeview',rowheight=self.p(32),background=PAPER,fieldbackground=PAPER)
        s.map('Treeview',background=[('selected','#cee9e7')],foreground=[('selected',INK)])
        s.configure('Treeview.Heading',background='#e2ebf2',font=a.f_body_bold)

    def geometry(self):
        r,p=self.root,self.p
        sw,sh=r.winfo_screenwidth(),r.winfo_screenheight()
        w,h=min(sw-p(30),p(1230)),min(sh-p(86),p(856))
        r.minsize(min(w,p(830)),min(h,p(535)))
        r.geometry(f'{w}x{h}+{max(0,(sw-w)//2)}+{max(0,(sh-h)//2-p(22))}')

    def label(self,parent,text,fg=INK,font=None,**kwargs):
        return tk.Label(parent,text=text,fg=fg,font=font or self.a.f_body,bg=parent.cget('bg'),
                        anchor='w',justify='left',bd=0,**kwargs)

    def btn(self,parent,text,cmd,*,primary=False,lock=False,danger=False):
        p=self.p
        bg,fg,hover=(TEAL,'white','#00645f') if primary else ('#eaf1f7',INK,'#d9e6ef')
        if danger:bg,fg,hover=RED,'white','#961b32'
        b=tk.Button(parent,text=text,command=cmd,bg=bg,fg=fg,relief='flat',bd=0,highlightthickness=0,
                    activebackground=hover,activeforeground=fg,cursor='hand2',padx=p(13),pady=p(7),
                    disabledforeground='#7990a4',font=self.a.f_body_bold if primary or danger else self.a.f_small)
        if lock:self.a._register_config_widget(b)
        workspace_art.soften(b,p(7))
        b.bind('<Enter>',lambda e:b.configure(activebackground=hover) if b['state']!='disabled' else None)
        return b

    def sidebar(self):
        a,p=self.a,self.p
        side=tk.Frame(self.root,bg=NAV,width=p(199))
        side.pack(side='left',fill='y')
        side.pack_propagate(False)
        brand=tk.Frame(side,bg=NAV)
        brand.pack(fill='x',padx=p(15),pady=(p(22),p(22)))
        crest=tk.Canvas(brand,width=p(42),height=p(44),bg=NAV,bd=0,highlightthickness=0)
        crest.pack(side='left',padx=(0,p(7)))
        for points,tint in [([(1,8),(21,1),(41,8),(37,29),(21,43),(5,29)],MINT),
                            ([(6,11),(21,6),(36,11),(33,26),(21,37),(9,26)],NAV),
                            ([(10,13),(32,13),(30,18),(12,18)],MINT),
                            ([(14,21),(19,21),(21,26),(23,21),(28,21),(21,33)],'white')]:
            crest.create_polygon(*[p(x) for point in points for x in point],fill=tint,outline='')

        self.label(brand,'卫戍助手','white',a.f_section).pack(fill='x')
        self.label(brand,'自动倒转   V'+core.VERSION,'#a5bdd2',a.f_tiny).pack(fill='x')
        for key,title in PAGES.items():
            if key in ('cal','tools'):
                tk.Frame(side,bg='#2e4356',height=1).pack(fill='x',padx=p(18),pady=p(6))
            line=tk.Frame(side,bg=NAV,cursor='hand2',height=p(41))
            line.pack(fill='x',padx=p(9),pady=p(2))
            line.pack_propagate(False)
            edge=tk.Frame(line,width=p(3),bg=NAV)
            edge.pack(side='left',fill='y')
            c=tk.Canvas(line,bg=NAV,width=p(24),height=p(24),bd=0,highlightthickness=0)
            c.pack(side='left',padx=(p(13),p(11)))
            label=self.label(line,title,'#cdddeb',a.f_body_bold)
            label.pack(side='left',fill='both',expand=True)
            for w in (line,c,edge,label):
                w.bind('<Button-1>',lambda e,k=key:self.show(k))
                w.bind('<Enter>',lambda e,k=key:self.nav_style(k,True))
                w.bind('<Leave>',lambda e,k=key:self.nav_style(k,False))
            self.nav[key]=(line,c,label,edge)
        self.side_status=self.label(side,'本地运行','#a5bdd2',a.f_small)
        def fit_nav(event):
            tall=event.height>=p(700)
            if tall and not self.side_status.winfo_manager():
                self.side_status.pack(side='bottom',padx=p(22),pady=p(14),anchor='w')
            elif not tall and self.side_status.winfo_manager():
                self.side_status.pack_forget()
            pad=p(22 if tall else 10)
            brand.pack_configure(pady=pad)
            height=min(p(45),max(p(24),(event.height-p(118 if tall else 96))//len(PAGES)-p(4)))
            for row,_,__,___ in self.nav.values():
                row.configure(height=height)
        side.bind('<Configure>',fit_nav)

    def nav_style(self,key,hover=False):
        active=key==self.page
        line,c,label,edge=self.nav[key]
        bg=NAV_ACTIVE if active else '#1d3549' if hover else NAV
        edge.configure(bg=MINT if active else bg)
        for widget in (line,c,label):widget.configure(bg=bg)
        label.configure(fg='white' if active else '#d0dfec')
        c.delete('all')
        icon(c,key,MINT if active else '#afc7d9',self.a.S)

    def header(self):
        a,p=self.a,self.p
        bar=tk.Frame(self.main,bg=PAPER,padx=p(20),pady=p(16))
        bar.pack(fill='x')
        heading=tk.Frame(bar,bg=PAPER)
        self.title=self.label(heading,'',font=a.f_title)
        self.title.grid(row=0,column=0,sticky='w')
        a.btn_stop=self.btn(bar,'停止  F9',a._stop_clicking,danger=True)
        a.btn_stop.pack(side='right',padx=(p(8),0))
        a.btn_stop.configure(state='disabled',bg='#e7eef4')
        a.btn_start=self.btn(bar,'开始  F8',a._start_clicking,primary=True)
        a.btn_start.pack(side='right',padx=(p(8),0))
        a.btn_screen_test=self.btn(bar,'截图测试',self.open_shot,lock=True)
        a.btn_screen_test.pack(side='right')
        heading.pack(side='left',fill='x',expand=True)
        a.lbl_status=self.label(heading,'',SECOND,a.f_small)
        a.lbl_status.configure(textvariable=a.var_status)
        a.lbl_status.configure(bg='#eff5f8',padx=p(10),pady=p(4))
        def fit_heading(event):
            compact=event.width<p(330)
            a.lbl_status.grid(row=int(compact),column=int(not compact),sticky='w',
                              padx=(0 if compact else p(16),0))
        heading.bind('<Configure>',fit_heading)
        workspace_art.soften(a.lbl_status,p(8))
        a.btn_stop._round()
        tk.Frame(self.main,height=1,bg=LINE).pack(fill='x')

    def tip_changed(self,*args):
        if self.a.var_tip.get():
            self.tip.pack(fill='x',padx=self.p(20),pady=self.p(6))
        else:
            self.tip.pack_forget()
            self.hint.configure(height=1)

    def new_page(self,key):
        panel=tk.Frame(self.body,bg=BG)
        canvas=tk.Canvas(panel,bg=BG,bd=0,highlightthickness=0,yscrollincrement=self.p(16))
        sy=ttk.Scrollbar(panel,command=canvas.yview)
        sx=ttk.Scrollbar(panel,command=canvas.xview,orient='horizontal')
        def scrollbar(top,bottom):
            sy.set(top,bottom)
            if float(top)<=0 and float(bottom)>=1:sy.grid_remove()
            else:sy.grid(row=0,column=1,sticky='ns')
        canvas.configure(yscrollcommand=scrollbar,xscrollcommand=sx.set)
        panel.rowconfigure(0,weight=1)
        panel.columnconfigure(0,weight=1)
        canvas.grid(row=0,column=0,sticky='nsew')
        sy.grid(row=0,column=1,sticky='ns')
        content=tk.Frame(canvas,bg=BG,padx=self.p(19),pady=self.p(15))
        # Attaching a Tk canvas window lays out all its children, even on
        # hidden pages. Attach only once this page has a real viewport.
        window=None
        last_size=None
        def fit(*_):
            nonlocal last_size,window
            w,h=canvas.winfo_width(),canvas.winfo_height()
            if w<2 or h<2:return
            if window is None:
                window=canvas.create_window(0,0,anchor='nw',window=content)
            natural=content.winfo_reqwidth()
            size=(w,h,natural,content.winfo_reqheight())
            if size==last_size:return
            last_size=size
            cw=max(w,natural)
            canvas.itemconfigure(window,width=cw)
            canvas.configure(scrollregion=(0,0,cw,max(h,content.winfo_reqheight())))
            if natural>w+2:sx.grid(row=1,column=0,sticky='ew')
            else:
                sx.grid_remove()
                canvas.xview_moveto(0)
        canvas.bind('<Configure>',fit)
        content.bind('<Configure>',fit)
        self.panels[key]=(panel,canvas,content,fit)
        self.content=content

    def show(self,key):
        if self.page:self.panels[self.page][0].pack_forget()
        self.page=key
        panel,canvas,content,fit=self.panels[key]
        self.a.scroll_canvas=canvas
        self.a.content=content
        panel.pack(fill='both',expand=True)
        self.title.configure(text=PAGES[key])
        for k in self.nav:self.nav_style(k)
        self.root.after_idle(fit)
        canvas.yview_moveto(0)
        if self.initialized:self.update(force=True)
        if key=='logs':self.refresh_log(reset=True)

    def wheel(self,event):
        if event.widget.winfo_toplevel()!=self.root or isinstance(event.widget,tk.Text):return
        canvas=self.a.scroll_canvas
        if canvas.yview()!=(0.,1.):
            canvas.yview_scroll(round(-event.delta/40),'units')

    def card(self,title,sub='',parent=None):
        p=self.p
        outer=self.sheet(parent)
        self.label(outer,title,font=self.a.f_section).pack(fill='x')
        if sub:self.flow(outer,sub,width=495).pack(fill='x',pady=(p(4),0))
        inner=tk.Frame(outer,bg=PAPER)
        inner.pack(fill='x',pady=(p(9),0))
        return inner

    def line(self,container,space=3):
        row=tk.Frame(container,bg=container['bg'])
        row.pack(fill='x',pady=self.p(space))
        return row

    def action(self,row,text,cmd,main=False,lock=True):
        b=self.btn(row,text,cmd,primary=main,lock=lock)
        b.pack(side='left',padx=(0,self.p(7)))
        return b

    def toggle(self,parent,name,var,text,cmd=None):
        b=self.a._checkbutton(parent,text,var,command=cmd,wrap=500,small=False)
        b.configure(indicatoron=False,image=self.switches[0],selectimage=self.switches[1],compound='left',
                    relief='flat',offrelief='flat',overrelief='flat',padx=self.p(4),takefocus=1)
        b.pack(fill='x',pady=self.p(3))
        self.a._register_config_widget(b)
        setattr(self.a,'chk_'+name,b)
        return b

    def entry(self,row,var,width=12,flex=False):
        e=self.a._entry(row,var,width=width,justify='left' if flex else 'center')
        e.pack(side='left',fill='x' if flex else 'none',expand=flex,padx=(0,self.p(8)),ipady=self.p(5))
        return self.a._register_config_widget(e)

    def sheet(self,parent=None,**kwargs):
        p=self.p
        outer=tk.Frame(parent or self.content,bg=PAPER)
        outer.pack(fill='x',pady=(0,p(13)))
        workspace_art.soften(outer,p(12))
        frame=tk.Frame(outer,bg=PAPER,**kwargs)
        frame.pack(fill='both',expand=True,padx=p(20),pady=p(15))
        return frame

    def flow(self,parent,text,fg=SECOND,font=None,width=468,**kwargs):
        w=self.label(parent,text,fg,font or self.a.f_small,wraplength=self.p(width),width=1,**kwargs)
        w.bind('<Configure>',lambda e:w.configure(wraplength=max(72,e.width-self.p(4))) if abs(e.width-self.p(4)-int(w['wraplength']))>2 else None)
        return w

    def settings_bar(self):
        import profiles
        box=self.sheet()
        actions=tk.Frame(box,bg=PAPER)
        actions.pack(side='right',padx=(self.p(12),0))
        for label,command in (('导出设置',profiles.export_settings),('导入设置',profiles.import_settings)):
            button=self.btn(actions,label,lambda fn=command:fn(self.a),lock=True)
            if command is profiles.import_settings:
                button.configure(fg=TEAL,bg=SOFT,activebackground='#c9ede5',activeforeground=TEAL)
                button._round()
            button.pack(side='left',padx=(self.p(7),0))
            self.settings_buttons.append(button)
        self.label(box,'本地设置',font=self.a.f_body_bold).pack(anchor='w')
        self.flow(box,'',textvariable=self.settings_status).pack(fill='x',pady=(self.p(3),0))

    def build_welcome(self):
        a,p=self.a,self.p
        self.pending=True
        self.warming=False
        self.failures={}
        self.worker=None
        self.check_started=0.
        self.active_stage=None
        self.reviewed=False
        self.report=None
        self.ready=False
        self.last_scan=None
        hero=tk.Frame(self.content,bg='#102b40')
        hero.pack(fill='x',pady=(0,p(13)))
        right=tk.Label(hero,bg='#102b40',bd=0)
        right.place(relx=1,anchor='ne',relheight=1,relwidth=.46)
        paint_job=None
        def paint():
            nonlocal paint_job
            paint_job=None
            if not right.winfo_ismapped():return
            im=workspace_art.art(right.winfo_width(),right.winfo_height())
            right.im=ImageTk.PhotoImage(im,master=right)
            right.configure(image=right.im)
        def resize_art(event):
            nonlocal paint_job
            if paint_job:self.root.after_cancel(paint_job)
            paint_job=self.root.after(45,paint)
        right.bind('<Configure>',resize_art)
        right.bind('<Map>',resize_art)
        workspace_art.soften(hero,p(13))
        hero._colors=None
        for w in hero._corners:w.lift()
        hero.columnconfigure(0,weight=1)
        box=tk.Frame(hero,bg=hero['bg'])
        box.grid(row=0,column=0,padx=p(25),pady=p(20),sticky='w')
        self.stage_text=self.label(box,'01    /    03     采集画面',MINT,a.f_button)
        self.stage_text.pack(anchor='w')
        self.welcome_title=self.label(box,'先截一张商店画面','white',(a.font_family,-p(28),'bold'))
        self.welcome_title.pack(anchor='w',pady=(p(6),p(5)))
        self.welcome_note=self.label(box,'展开六张商店卡，关闭弹窗并松开鼠标。\n没有打开游戏时，可以直接导入本地截图。','#c9dae6',a.f_small)
        self.welcome_note.pack(anchor='w')
        r=self.line(box,0)
        r.pack_configure(pady=(p(15),0))
        self.snap_btn=self.action(r,'截取游戏窗口',lambda:self.open_shot('capture'),True)
        self.snap_btn.configure(bg=MINT,fg=NAV,activeforeground=NAV,activebackground='#94f6dc')
        self.file_btn=self.action(r,'导入本地截图',lambda:self.open_shot('file'))
        self.file_btn.configure(bg='#25475b',fg='white',activebackground='#305567',activeforeground='white')
        for w in (self.snap_btn,self.file_btn):w._round()
        self.settings_bar()
        b=self.sheet()
        r=self.line(b,0)
        self.label(r,'目标窗口',font=a.f_body_bold).pack(side='left',padx=(0,p(15)))
        self.pick_window=self.btn(r,'选择窗口  ▾',lambda:a._show_window_menu(self.pick_window),lock=True)
        self.pick_window.pack(side='right')
        self.flow(r,'',INK,a.f_body,width=280,textvariable=a.var_target).pack(side='left',fill='x',expand=True)
        self.next_hint=self.flow(b,'请让游戏窗口位于助手正下方。只有点击截图按钮时才采集画面。',width=510)
        self.next_hint.pack(fill='x',pady=(p(4),0))
        self.scan_row=tk.Frame(b,bg=PAPER)
        self.scan_info=self.flow(self.scan_row,'',TEAL,a.f_body_bold)
        self.scan_info.pack(fill='x',pady=p(5))
        self.next_action=self.action(self.line(self.scan_row),'下一步   选择干员',lambda:self.show('cards'),True)
        self.status_box=b=self.sheet()
        r=self.line(b,0)
        self.label(r,'识别模块与模板',font=a.f_section).pack(side='left')
        self.retry_btn=self.btn(r,'重新检查',self.initialize,lock=True)
        self.retry_btn.pack(side='right')
        self.total=self.label(r,'等待初始化',TEAL,a.f_small)
        self.total.pack(side='right',padx=p(12))
        self.track=tk.Frame(b,bg='#e5eef2',height=p(4))
        self.track.pack(fill='x',pady=(p(8),p(9)))
        self.progress=tk.Frame(self.track,bg=TEAL)
        self.progress.place(relheight=1,relwidth=0)
        self.stage_rows=[]
        for name in startup_check.STAGES:
            r=self.line(b,3)
            icon=self.label(r,'○',SECOND,a.f_body_bold,width=3)
            icon.pack(side='left',anchor='n')
            self.label(r,name,INK,a.f_body_bold,width=10).pack(side='left',anchor='n')
            state=self.label(r,'待检查',SECOND,a.f_small,width=7)
            state.pack(side='right',anchor='n')
            text=self.flow(r,'等待初始化',width=290)
            text.pack(side='left',fill='x',expand=True)
            self.stage_rows.append((icon,text,state))
        tk.Frame(b,height=1,bg=LINE).pack(fill='x',pady=p(9))
        self.risk_hint=self.flow(b,'',AMBER,a.f_small)
        self.risk_hint.pack(fill='x',pady=(0,p(7)))
        r=self.line(b,0)
        self.skip=self.action(r,'沿用已有配置，进入总览',self.use_existing)
        self.action(r,'从零开始配置',lambda:self.show('guide'),lock=False)
        self.action(r,'调整旧牌保护',lambda:strategy_ui.show(a,protect=True))
        r=self.line(b)
        self.action(r,'管理配置方案',lambda:workspace_tools.launch(self,'profiles'))
        self.action(r,'本地录像测试',lambda:workspace_tools.launch(self,'video'))
        self.check_controls()

    def check_controls(self):
        locked=self.warming or self.a._is_busy_ui()
        self.retry_btn.configure(state='disabled' if locked else 'normal')
        for button in self.settings_buttons:
            button.configure(state='disabled' if locked or self.a.engine is not None else 'normal')
        for w in (self.snap_btn,self.file_btn,self.a.btn_screen_test,self.skip):
            w.configure(state='normal' if self.ready and not locked else 'disabled')

    def start_allowed(self):
        """Only an explicit review or reuse may unlock the start hotkey."""
        if self.warming or (not self.ready and not self.failures):
            hint='正在初始化，请稍候。完成后请核对截图或选择沿用已有配置。'
        elif self.failures:
            hint='初始化失败。请修正提示中的问题后点击「重新检查」。'
            if self.dismissed or not self.message or self.message[0]!='初始化失败':
                self.show_check_errors(log=False)
        elif self.pending:
            hint='请先在「启动引导」核对完整商店截图，或点击「沿用已有配置，进入总览」。'
        else:
            return True
        if self.page!='welcome':self.show('welcome')
        self.notice(hint,error=bool(self.failures))
        return False

    def open_shot(self,source=None):
        if self.warming or not self.ready:
            self.start_allowed()
            return
        panel=screen_panel.open_panel(self.a)
        if panel and source and not panel.busy and not getattr(panel,'source_job',None):
            panel.source_job=panel.after_idle(panel.capture if source=='capture' else panel.choose)
        return panel

    def set_stage(self,i,state,text):
        mark,label,status=self.stage_rows[i]
        glyph,color,value={'ok':('✓',TEAL,'已就绪'),'active':('●','#116abf','载入中'),
            'error':('!',RED,'失败'),'empty':('○',AMBER,'待设置'),'wait':('○',SECOND,'等待中')}[state]
        mark.configure(text=glyph,fg=color)
        status.configure(text=value,fg=color)
        label.configure(text=text,fg=color if state in ('error','empty') else SECOND)

    def initialize(self):
        if self.warming or self.a._is_busy_ui() or self.a._closing:return
        if self.a._screen_panel is not None:
            self.notice('请先关闭截图测试窗口，再重新检查。')
            return
        self.warming=True
        self.ready=False
        self.failures={}
        self.active_stage=None
        self.check_started=time.monotonic()
        if self.message and self.message[0]=='初始化失败':self.dismiss()
        self.check_controls()
        self.progress.place_configure(relwidth=0)
        self.progress.configure(bg=TEAL)
        self.total.configure(text='正在初始化',fg=TEAL)
        for i in range(len(self.stage_rows)):self.set_stage(i,'wait','等待载入')
        self.notice('正在载入本地识别模块…')
        self.jobs=SimpleQueue()
        try:
            cfg=self.a._read_config_from_ui()
            self.worker=Thread(target=startup_check.check,args=(cfg,self.assets,self.jobs),name='startup-check',daemon=True)
            self.worker.start()
        except Exception as exc:
            self.failures[None]=str(exc) or type(exc).__name__
            self.finish_check()
            return
        self.update(True)
        self.root.after(40,self.poll_check)

    def show_check_errors(self,*,log=True):
        self.error('初始化失败','\n'.join((startup_check.STAGES[k]+'  ' if k is not None else '')+v
                                      for k,v in self.failures.items()),log=log)

    def finish_check(self):
        self.warming=False
        self.ready=not self.failures
        self.active_stage=None
        self.check_controls()
        if self.ready:
            self.total.configure(text='初始化完成',fg=TEAL)
            self.progress.configure(bg=TEAL)
            self.a._log('识别模块初始化完成。可在「启动引导」查看各项检查结果。')
            if self.message and self.message[0]=='初始化失败':self.dismiss()
            self.notice('初始化完成，请核对截图或沿用已有配置。' if self.pending else '初始化完成。')
        else:
            self.total.configure(text=f'{len(self.failures)} 项失败',fg=RED)
            self.progress.configure(bg=RED)
            self.notice('初始化失败，修正后可重新检查。',error=True)
            self.show_check_errors()
        self.update(True)

    def poll_check(self):
        if self.a._closing:return
        n=len(self.stage_rows)
        # Confirm worker exit *before* reading the queue so the final event
        # cannot arrive between seeing Empty and checking is_alive().
        exited=self.worker is not None and not self.worker.is_alive()
        while True:
            try:i,state,text=self.jobs.get_nowait()
            except Empty:
                if exited:
                    self.failures[self.active_stage]='检查意外中断，请重新检查。'
                    if self.active_stage is not None:
                        self.set_stage(self.active_stage,'error',self.failures[self.active_stage])
                    self.finish_check()
                    return
                self.root.after(45,self.poll_check)
                return
            if state=='done':
                self.finish_check()
                return
            if state=='active':
                self.active_stage=i
                self.failures.pop(i,None)
            elif state=='error':self.failures[i]=text
            else:self.failures.pop(i,None)
            self.set_stage(i,state,text)
            self.total.configure(text=f'正在初始化   {i+1} / {n}')
            self.progress.place_configure(relwidth=(i+(.2 if state=='active' else 1))/n)

    def use_existing(self):
        if self.warming:return
        if not self.ready or self.failures:
            self.initialize()
            return
        if not self.check():return
        self.pending=False
        self.show('home')
        self.notice('已沿用当前配置，请确认窗口和标定仍然适用')

    def record_scan(self,result,source):
        self.pending=True
        self.reviewed=False
        self.report=result
        self.last_scan=source+'    ·    '+result.headline()
        self.scan_row.pack(fill='x',pady=(self.p(7),0))
        self.scan_info.configure(text=self.last_scan+('\n'+'  '.join(result.warnings) if result.warnings else ''),
                                 fg=AMBER if result.warnings or result.state!='普通商店' else TEAL)
        if result.state=='普通商店':
            self.stage_text.configure(text='02    /    03     核对识别')
            self.welcome_title.configure(text='核对区域和干员名单')
            self.welcome_note.configure(text='确认资金和格位后，检查启用目标与卖牌方式。\n如有偏移，可重新截图并在原图上标定。')
            self.next_action.configure(text='下一步   选择干员',command=lambda:self.show('cards'))
        else:
            self.stage_text.configure(text='01    /    03     重新采集')
            self.welcome_title.configure(text='请提供完整商店画面')
            self.welcome_note.configure(text='当前画面只能核对部分信息。\n请截取完整的 16∶9 游戏画面，保留六张卡。')
            self.next_action.configure(text='检查窗口与标定',command=lambda:self.show('cal'))

    def finish_scan(self):
        if not self.report:return
        if (self.report.state!='普通商店' or getattr(self.report,'review_blocked',False)
                or not self.ready or self.warming):
            self.show('welcome')
            return
        self.reviewed=True
        self.pending=False
        self.stage_text.configure(text='03    /    03     确认配置')
        self.skip.configure(text='检查配置，进入总览')
        self.show('home')
        self.notice('已查看截图，请核对目标、卖牌方式和旧牌保护')


    def build_monitor(self):
        import monitor_ui
        self.monitor=monitor_ui.build(self.content,self.a)
        b=self.sheet()
        r=self.line(b,0)
        self.action(r,'导出本次统计',lambda:workspace_tools.export(self),True,False)
        self.action(r,'调整速度模式',lambda:self.show('prefs'),lock=False)

    def build_bench(self):
        import bench_status
        self.bench_panel=bench_status.build(self.content,self.a)

    def build_tools(self):
        self.tools=workspace_tools.Tools(self)

    def build_home(self):
        a,p=self.a,self.p
        self.settings_bar()
        self.check_controls()
        strip=self.sheet()
        self.metrics={}
        for i,title in enumerate(('运行时长','当前资金','刷新次数','购买次数','出售次数')):
            strip.columnconfigure(i,weight=1)
            col=tk.Frame(strip,bg=PAPER)
            col.grid(row=0,column=i,sticky='ew',padx=p(5))
            self.label(col,title,SECOND,a.f_small).pack(anchor='w')
            value=self.label(col,'—',TEAL if i==1 else INK,a.f_title)
            value.pack(anchor='w',pady=(p(4),0))
            self.metrics[title]=value
        self.detail_stats=self.flow(strip,'',width=460)
        self.detail_stats.grid(row=1,column=0,columnspan=5,sticky='ew',pady=(p(12),0))
        b=self.card('当前任务')
        self.task=self.flow(b,'',TEAL,a.f_body_bold)
        self.task.pack(fill='x',pady=(0,p(4)))
        self.holdings=self.flow(b,'')
        self.holdings.pack(fill='x',pady=(0,p(3)))
        self.latest=self.flow(b,'')
        self.latest.pack(fill='x',pady=(0,p(6)))
        r=self.line(b)
        self.action(r,'统计与实时预览',lambda:dashboard215.open_panel(a),lock=False)
        self.action(r,'查看运行日志',lambda:self.show('logs'),lock=False)
        self.action(r,'重新截图',self.open_shot)
        r=self.line(b)
        self.action(r,'效率与健康',lambda:self.show('monitor'),True,False)
        self.action(r,'备战与保护',lambda:self.show('bench'),lock=False)
        self.action(r,'导出统计',lambda:workspace_tools.export(self),lock=False)
        b=self.card('运行配置')
        self.steps=[]
        for i,(title,key) in enumerate([('游戏窗口','cal'),('识别区域','cal'),('购买目标','cards'),('买卖策略','rules')]):
            if i:tk.Frame(b,height=1,bg=LINE).pack(fill='x')
            row=self.line(b,5)
            mark=self.label(row,'',TEAL,a.f_body_bold,width=4)
            mark.pack(side='left')
            self.label(row,title,font=a.f_body_bold,width=10).pack(side='left')
            self.btn(row,'查看  ›',lambda k=key:self.show(k)).pack(side='right')
            note=self.flow(row,'',width=243)
            note.pack(side='left',fill='x',expand=True)
            self.steps.append((mark,note))
        self.check_note=self.flow(b,'',TEAL)
        self.check_note.pack(fill='x',pady=(p(5),0))
        self.protect=self.flow(b,'',AMBER)
        self.protect.pack(fill='x',pady=(p(5),0))

    def build_cal(self):
        a,p=self.a,self.p
        b=self.card('1   绑定游戏窗口','选择游戏或模拟器窗口。请使用 16:9 游戏画面，确保窗口没有被遮挡。')
        r=self.line(b)
        self.label(r,'目标窗口',width=12).pack(side='left')
        self.entry(r,a.var_target,20,True)
        a.btn_choose_window=self.action(r,'选择窗口  ▾',a._show_window_menu)
        r=self.line(b)
        self.label(r,'游戏 UI 比例',width=12).pack(side='left')
        menu=tk.Menubutton(r,bg='#eaf1f7',fg=INK,font=a.f_body_bold,padx=p(14),pady=p(6),cursor='hand2')
        choices=tk.Menu(menu,tearoff=False)
        menu.configure(menu=choices)
        for k,v in game_ui.MODES.items():
            choices.add_radiobutton(label=v,variable=a.game_ui_mode,value=k,command=a._save_config_silent)
        def refresh(*_):
            menu.configure(text=game_ui.MODES.get(a.game_ui_mode.get(),'自动检测')+'   ▾')
        watch_write(menu, a.game_ui_mode, refresh)
        refresh()
        menu.pack(side='left')
        a.btn_ui_mode=a._register_config_widget(menu)
        self.label(r,'助手字号可在「操作设置」调整。',SECOND,a.f_small,wraplength=p(275)).pack(side='left',padx=p(12))
        self.toggle(b,'relative',a.var_relative,'使用窗口相对坐标，按游戏客户区计算位置',a._on_toggle_relative)
        self.toggle(b,'foreground',a.var_foreground_only,'仅在目标窗口位于前台时点击，防止误操作其他窗口')
        b=self.card('2   标定五区','商店包含完整六张卡。备战区覆盖十格，装备槽覆盖五格。资金只框金色数字，预留两位，避开左侧菱形。')
        r=self.line(b)
        a.btn_regions=self.action(r,'自动标定五区',lambda:a._edit_reward_bench(True,True),True)
        a.btn_region_edit=self.action(r,'人工修正五区',lambda:a._edit_reward_bench(False,True))
        a.btn_test_money=self.action(r,'测试读资金',a._test_money_reading)
        self.flow(b,'手动输入顺序为左、上、宽、高。单独标定时按倒计时指示把光标移到两个对角。').pack(fill='x',pady=p(7))
        for title,var,cal,preview,clear in [
            ('商店六格',a.var_region,a._calibrate_region,a._preview_detection_region,a._clear_region),
            ('备战区',a.var_bench_region,a._calibrate_bench_region,a._preview_bench_region,a._clear_bench_region),
            ('装备槽',a.var_coin_region,a._calibrate_coin_region,a._preview_coin_region,a._clear_coin_region),
            ('资金数字',a.var_money_region,a._calibrate_money_region,a._preview_money_region,a._clear_money_region)]:
            r=self.line(b)
            self.label(r,title,width=10).pack(side='left')
            self.entry(r,var,18,True)
            for label,fn in [('标定',cal),('预览',preview),('清除',clear)]:
                self.action(r,label,fn)
        r=self.line(b)
        self.label(r,'刷新点',width=10).pack(side='left')
        for var,k in [(a.var_click_x,'X'),(a.var_click_y,'Y')]:
            self.label(r,k,SECOND,a.f_small).pack(side='left',padx=(0,p(4)))
            self.entry(r,var,7)
        a.btn_pick_click=self.action(r,'拾取',a._pick_click_point)
        b=self.card('3   校正备战十格','保留全部十个格位，包括空格。每格从左上角等阶标上方框到脚底，十字应落在干员身上。')
        r=self.line(b)
        a.btn_yolo=self.action(r,'识别十格与干员',lambda:a._edit_reward_bench(True),True)
        a.btn_adjust=self.action(r,'人工修正十格',lambda:a._edit_reward_bench(False))
        a.bench_status=tk.StringVar(self.root,value='使用默认十格')
        self.label(r,'',SECOND,a.f_small,textvariable=a.bench_status).pack(side='left',padx=p(6))
        self.action(self.line(b),'下一步    选择干员与装备   ›',lambda:self.show('cards'),lock=False)

    def build_cards(self):
        a,p=self.a,self.p
        b=self.card('干员名单','点「启用」或「停用」切换购买目标。点「设置」选择本体、卖牌方式、金币和最低资金。')
        r=self.line(b)
        self.action(r,'选择叠层干员',a._stack_roster,True)
        self.action(r,'导入图片',lambda:a._add_templates_via_dialog('operator'))
        self.action(r,'截屏添加',lambda:a._capture_template('operator'))
        self.action(r,'识别商店',a._scan_shop)
        self.action(self.line(b),'更新识别素材库',lambda:workspace_tools.launch(self,'materials'))
        self.list_label=self.flow(b,'')
        self.list_label.pack(fill='x',pady=p(5))
        a.operator_template_list_frame=tk.Frame(b,bg=PAPER)
        a.operator_template_list_frame.pack(fill='x')
        a.template_list_frame=a.operator_template_list_frame
        self.action(self.line(b),'下一步   买卖策略   ›',lambda:self.show('rules'),lock=False)
        b=self.card('商店装备','仅用于购买商店里的装备。买入干员后投放的盟约之币在下方单独配置。')
        r=self.line(b)
        self.action(r,'导入图片',lambda:a._add_templates_via_dialog('equipment'))
        self.action(r,'截屏添加',lambda:a._capture_template('equipment'))
        a.equipment_template_list_frame=tk.Frame(b,bg=PAPER)
        a.equipment_template_list_frame.pack(fill='x')
        b=self.card('金币识别模板','默认使用内置图。添加自定义图后只使用自定义图。右键图片可移除。')
        r=self.line(b)
        self.action(r,'导入图片',a._add_coin_templates_via_dialog)
        self.action(r,'截屏添加',lambda:a._capture_template('coin'))
        a.btn_coin_builtin=self.action(r,'恢复内置',a._use_builtin_coin_templates)
        a.coin_template_list_frame=tk.Frame(b,bg='#f7f9fc')
        a.coin_template_list_frame.pack(fill='x',pady=(p(6),0))
        a.coin_template_list_frame.columnconfigure(0,weight=1)

    def templates(self):
        a,p=self.a,self.p
        a._thumbnails=[]
        a._template_cards={}
        a.template_summary_labels={}
        for kind,table in [('operator',a.operator_template_list_frame),('equipment',a.equipment_template_list_frame)]:
            for child in table.winfo_children():child.destroy()
            indices=[i for i in range(len(a.template_paths)) if a._template_kind_at(i)==kind]
            on=sum(a._is_template_enabled(i) for i in indices)
            if kind=='operator':
                self.list_label.configure(text=f'已启用 {on} / {len(indices)} 名干员     ·     左侧显示买牌时用的模板。手动截图请保留完整名字和盟约。')
            if not indices:
                self.label(table,'还没有购买目标，请先选择叠层干员或导入图片。' if kind=='operator' else '尚未添加装备',SECOND,a.f_small).pack(anchor='w',pady=p(12))
                continue
            for i in indices:
                tk.Frame(table,bg=LINE,height=1).pack(fill='x')
                row=self.line(table,4)
                on=a._is_template_enabled(i)
                name=a._template_name_full(i)
                path=a.template_paths[i]
                preview_label=''
                if kind=='operator' and path.is_file():
                    image,preview_label=purchase_preview(path,fund_cycle.role(a,i),(p(75),p(54)))
                    photo=ImageTk.PhotoImage(image,master=self.root) if image is not None else None
                else:
                    photo=a._make_thumb(path) if path.is_file() else None
                if photo:
                    a._thumbnails.append(photo)
                    tk.Label(row,image=photo,bg=PAPER,bd=0).pack(side='left',padx=(0,p(9)))
                right=self.btn(row,'设置  ▾',lambda:None)
                def pop(button=right,idx=i):
                    a._show_template_menu(idx,SimpleNamespace(x_root=button.winfo_rootx(),y_root=button.winfo_rooty()+button.winfo_height()))
                right.configure(command=pop)
                right.pack(side='right')
                flip=self.btn(row,'停用' if on else '启用',lambda idx=i:a._toggle_template_at(idx))
                flip.pack(side='right',padx=p(7))
                name_box=tk.Frame(row,bg=PAPER,cursor='hand2')
                name_box.pack(side='left',fill='x',expand=True)
                title=('●  已启用    ' if on else '○  已停用    ')+name
                nm=self.flow(name_box,title,TEAL if on else SECOND,a.f_body_bold,width=212)
                nm.pack(fill='x')
                detail=[preview_label] if preview_label else []
                if kind=='operator':
                    role=a.template_roles[i] if i<len(a.template_roles) else 'none'
                    if a.fund_cycle:detail.append({'stack':'叠层组','economy':'经济组'}.get(role,'不参与分组'))
                    detail.append('精锐后再卖' if a._is_template_elite_sell(i) else '买后立即卖' if a._is_template_auto_sell(i) else '保留干员')
                    if a._is_template_use_coins(i):detail.append('叠层时停用金币' if a._coins_inactive(i) else '自动用币')
                    if name in stack_cards.NAMES:detail.append(stack_cards.pact_label(name))
                low=a._template_min_fund(i)
                if low:detail.append(f'资金 ≥ {low}')
                if not path.is_file():detail.append('缺少图片')
                detail_color=RED if not photo else AMBER if preview_label.startswith('旧版') else SECOND
                info=self.flow(name_box,'   ·   '.join(detail) or '无最低资金限制',detail_color,width=212)
                info.pack(fill='x')
                for widget in row.winfo_children()+name_box.winfo_children():
                    if widget not in (right,flip):
                        widget.bind('<Button-1>',lambda e,idx=i:a._toggle_template_at(idx))
                        widget.bind('<Button-3>',lambda e,idx=i:a._show_template_menu(idx,e))
                a._template_cards[i]={'controls':(right,flip)}
        a._refresh_reward_exclude_tree()
        a._refresh_coin_template_tree()
        self.updated=0
        for k in ('cards','rules'):self.root.after_idle(self.panels[k][3])

    def build_rules(self):
        a,p=self.a,self.p
        b=self.card('分组与盟约','选择参与购买的干员和切换条件。关闭资金切换后，按已启用的名单购买。')
        r=self.line(b)
        a.fund_button=self.action(r,'资金切换',a._fund_roster,True)
        self.action(r,'盟约目标与策略',lambda:strategy_ui.show(a))
        self.action(r,'管理干员',lambda:self.show('cards'),lock=False)
        self.action(r,'检查配置',self.check,lock=False)
        self.strategy=self.flow(b,'',INK,a.f_body)
        self.strategy.pack(fill='x',pady=(p(10),p(4)))
        self.safety=self.flow(b,'',AMBER)
        self.safety.pack(fill='x',pady=(p(4),p(5)))
        self.action(self.line(b),'逐格保护   ›',lambda:self.show('bench'),lock=False)
        b=self.card('三合一与奖励','精锐和奖励分别设置。出售精锐需在「干员与装备」中为目标开启「精锐后再卖」。')
        self.toggle(b,'reward_enabled',a.var_reward_enabled,'自动处理晋升奖励，优先选择已启用的目标')
        self.toggle(b,'reward_auto_sell',a.var_reward_auto_sell,'自动卖出奖励干员，先核对备战区变化和姓名')
        self.toggle(b,'coin_sell_use_drag',a.var_coin_sell_use_drag,'用完金币后拖动出售，取消勾选则使用出售键')
        r=self.line(b)
        self.label(r,'出售键',width=10).pack(side='left')
        self.entry(r,a.var_sell_key,5)
        self.label(r,'单个字母或数字，默认 X。',SECOND,a.f_small).pack(side='left')
        b=self.card('奖励排除名单','只在领取奖励时避开已启用的干员。点卡片切换排除状态，右键可改名或移除。')
        r=self.line(b)
        self.action(r,'导入图片',a._add_reward_exclude_via_dialog)
        self.action(r,'截屏添加',lambda:a._capture_template('reward_exclude'))
        a.reward_exclude_list_frame=tk.Frame(b,bg='#f7f9fc')
        a.reward_exclude_list_frame.pack(fill='x',pady=(p(5),0))
        a.reward_exclude_list_frame.columnconfigure(0,weight=1)


    def build_prefs(self):
        SlimSlider,UI_FONT_OPTIONS=self.slider,self.font_options
        a,p=self.a,self.p
        self.speed_panel=workspace_tools.Speed(self)
        b=self.card('刷新与购买','间隔是两次操作之间的最短等待时间。画面未稳定或正在购买时，会延后刷新。')
        for name,var,low,high,note in [
            ('连点间隔',a.var_click_interval,10,60000,'毫秒，控制刷新和双击的最短间隔'),
            ('识别间隔',a.var_detect_interval,10,60000,'毫秒，控制画面检查频率'),
            ('触发后等待',a.var_after_trigger,0,60000,'毫秒，给交易留出响应时间'),
            ('命中后点击',a.var_hit_clicks,1,10,'次，购买干员时设为 2'),
            ('复核等待',a.var_verify_delay,0,5000,'毫秒，等待后复核同一张牌')]:
            r=self.line(b)
            self.label(r,name,width=13).pack(side='left')
            sp=a._spinbox(r,var,from_=low,to=high,width=7)
            sp.pack(side='left',ipady=p(4),padx=(0,p(12)))
            a._register_config_widget(sp)
            self.label(r,note,SECOND,a.f_small,wraplength=p(320)).pack(side='left')
        r=self.line(b)
        self.label(r,'匹配阈值',width=13).pack(side='left')
        a.threshold_scale=SlimSlider(r,a.var_threshold,a._on_threshold_changed,width=p(280),height=p(29),bg=PAPER)
        a.threshold_scale.pack(side='left')
        a._register_config_widget(a.threshold_scale)
        a.lbl_threshold=self.label(r,'',TEAL,a.f_body_bold,textvariable=a.var_threshold_label)
        a.lbl_threshold.pack(side='left',padx=p(8))
        r=self.line(b)
        self.label(r,'触发偏移',width=13).pack(side='left')
        for axis,var in [('X',a.var_offset_x),('Y',a.var_offset_y)]:
            self.label(r,axis,SECOND,a.f_small).pack(side='left',padx=(0,p(5)))
            self.entry(r,var,6)
        self.label(r,'像素，默认均为 0',SECOND,a.f_small).pack(side='left')
        self.toggle(b,'verify',a.var_verify_click,'普通自定义模板也复核。备战跟踪、切组、保留资金和预设卡始终复核')
        self.toggle(b,'single',a.var_single_trigger,'同一次出现仅触发一次，匹配分回落后允许再次触发')
        b=self.card('金币拖动','开启后缩短按住、移动和修正落点的时间。若原格仍有金币，恢复原速度重试。关闭后使用原有拖动时长。')
        self.toggle(b,'coin_fast',a.var_coin_fast,'快速拖动金币，未及时到账时恢复原速度重试')
        self.flow(b,'只改变投币速度。切组时仍会核验余币，无法确认到账的遮挡格会暂停处理。').pack(fill='x',pady=p(3))
        b=self.card('快捷键与安全','点快捷键按钮后按下新键或组合键，按 Esc 取消录入。')
        r=self.line(b)
        for which,var in [('start',a.var_hotkey_start_label),('stop',a.var_hotkey_stop_label)]:
            button=self.action(r,'',lambda w=which:a._begin_hotkey_capture(w))
            button.configure(textvariable=var)
            setattr(a,'btn_hotkey_'+which,button)
        self.toggle(b,'corner',a.var_corner_stop,'鼠标移到屏幕左上角时紧急停止')
        self.toggle(b,'stop_on_error',a.var_stop_on_error,'买后处理失败时停止。即使关闭，关键校验失败仍会停止。')
        b=self.card('助手字号','只影响助手里的文字。游戏 UI 比例在「窗口与标定」中设置。')
        r=self.line(b)
        for title,val in UI_FONT_OPTIONS:
            a.ui_font_buttons[val]=self.action(r,title,lambda v=val:a._set_ui_font_scale(v),lock=False)

    def build_logs(self):
        a,p=self.a,self.p
        a._report_view=None
        b=self.card('问题排查','每种筛选显示最近 500 条。导出包含本次启动以来的全部日志。')
        r=self.line(b)
        a.btn_export_log=self.action(r,'导出日志',a._export_log,True,False)
        a.btn_reports=self.action(r,'奖励诊断',a._show_reports,lock=False)
        self.action(r,'统计与实时预览',lambda:dashboard215.open_panel(a),lock=False)
        self.action(r,'困难样本',lambda:self.open_local('困难样本'),lock=False)
        r=self.line(b)
        self.action(r,'漏买复查',lambda:self.open_local('困难样本/漏买复查'),lock=False)
        self.action(r,'交易回放',lambda:self.open_local('交易回放'),lock=False)
        self.action(r,'诊断保存设置',lambda:self.show('tools'),lock=False)
        self.log_buttons={}
        r=self.line(b,7)
        for key,text in [('all','全部'),('warn','警告与错误'),('error','仅错误')]:
            self.log_buttons[key]=self.action(r,text,lambda k=key:self.filter(k),lock=False)
        self.count=self.label(r,'',SECOND,a.f_small)
        self.count.pack(side='right')
        frame=tk.Frame(b,bg=LINE,padx=1,pady=1)
        frame.pack(fill='both',expand=True)
        a.log_text=t=tk.Text(frame,width=40,height=20,bg='#f8fafc',fg=INK,bd=0,highlightthickness=0,
                             font=a.f_log,wrap='char',padx=p(10),pady=p(8),spacing3=p(6),state='disabled',
                             selectbackground='#c8e7f3',selectforeground=INK)
        a.log_scroll=ttk.Scrollbar(frame,orient='vertical',command=t.yview)
        t.configure(yscrollcommand=a.log_scroll.set)
        a.log_scroll.pack(side='right',fill='y')
        t.pack(side='left',fill='both',expand=True)
        t.tag_configure('error',foreground=RED,background='#ffe3e7',font=a.f_body_bold)
        t.tag_configure('warn',foreground=AMBER,background='#fff1d5')
        self.filter('all')

    def build_guide(self):
        b=self.card('第一次配置','先完成窗口、区域和目标设置，再检查策略。仅打开本地图片测试时无需启动游戏。')
        r=self.line(b)
        self.action(r,'打开图文说明',lambda:self.open_local('从零开始配置.html'),True,False)
        self.action(r,'返回启动引导',lambda:self.show('welcome'),lock=False)
        for num,(title,note,key) in enumerate([
            ('选择游戏窗口','选好目标窗口，使用 16∶9 画面，检查前台限制、相对坐标和 UI 比例。','cal'),
            ('标定五区和十格','自动标定五区，逐区检查并保存。再识别十格与干员，空位也要保留。','cal'),
            ('选择要买的干员','从叠层预设中选择，或导入自己的模板。点每行「设置」绑定本体和卖牌方式。','cards'),
            ('配置买卖规则','核对领奖、出售、资金切换和旧牌保护。首次使用先确认哪些牌会被卖掉。','rules'),
            ('设置保护格','在备战与保护中选择要保留的格位。受保护的干员不会被自动出售或投币。','bench'),
            ('测试录像与切换方案','在本地工具中按时间段检查录像、更新素材或切换设备配置。','tools'),
            ('先测试后运行','点「截图测试」导入图片，核对识别框和分数。检查配置通过后，回到游戏商店再按开始热键。','home'),
            ('查看错误和导出日志','红色提示可直接定位设置。导出日志时会保留完整记录。','logs')],1):
            row=self.line(b,8)
            self.btn(row,'前往  ›',lambda k=key:self.show(k)).pack(side='right',padx=(self.p(12),0))
            self.label(row,f'{num:02d}',TEAL,self.a.f_section,width=4).pack(side='left',anchor='n')
            text=tk.Frame(row,bg=PAPER)
            text.pack(side='left',fill='x',expand=True)
            self.label(text,title,font=self.a.f_body_bold).pack(fill='x')
            self.flow(text,note,width=365).pack(fill='x',pady=(self.p(3),0))

    def open_local(self,filename):
        path=self.a.base_dir/filename
        if not path.exists() and filename in ('困难样本','困难样本/漏买复查','交易回放'):
            self.notice('暂无'+Path(filename).name+'。可在「本地工具」检查诊断保存设置。')
            return
        try:os.startfile(str(path))
        except OSError as exc:self.error('无法打开本地文件',str(exc))

    def notice(self,text,error=False):
        self.local_status.set(text)
        self.saved.configure(fg=RED if error else SECOND)

    def save(self):
        if self.a._save_config_silent():
            self.notice('配置已保存到本机')
            self.update(True)

    def check(self):
        try:verify(self.a._read_config_from_ui())
        except (OSError,ValueError,TypeError,tk.TclError) as exc:
            self.error('配置检查未通过',str(exc))
            return False
        if self.message and self.message[0]=='配置检查未通过':
            self.dismiss()
        self.notice('本地配置检查通过，仍需核对实际截图')
        self.update(True)
        return True

    def error(self,title,reason,*,log=True):
        reason=str(reason).strip() or '未返回详细原因'
        if self.message==(title,reason) and not self.dismissed:return
        self.message=(title,reason)
        self.dismissed=False
        if log:self.a._append_log(title+' · '+reason,level='error',alert=False)
        self.draw_error()

    def draw_error(self):
        if not self.message:return
        title,reason=self.message
        p=self.p
        self.dismissed=False
        for child in self.alert_area.winfo_children():child.destroy()
        page,tip=advice(reason)
        alert=tk.Frame(self.alert_area,bg='#fff0f1',highlightthickness=1,highlightbackground='#edabb6')
        alert.pack(fill='x',padx=p(19),pady=(p(12),0))
        tk.Frame(alert,bg=RED,width=p(5)).pack(side='left',fill='y')
        actions=tk.Frame(alert,bg=alert['bg'])
        actions.pack(side='right',padx=p(12),pady=p(10))
        if title=='初始化失败':
            if any(k in self.failures for k in (0,1,3)):
                page,tip=advice('初始化')
            self.btn(actions,'重新检查',self.initialize,danger=True).pack(fill='x')
            if page!='welcome':
                self.btn(actions,'前往'+PAGES[page],lambda:self.show(page)).pack(fill='x',pady=(p(5),0))
        else:
            self.btn(actions,'前往'+PAGES[page],lambda:self.show(page),danger=True).pack(fill='x')
        self.btn(actions,'收起提示',self.dismiss).pack(fill='x',pady=(p(5),0))
        main=tk.Frame(alert,bg=alert['bg'])
        main.pack(side='left',fill='both',expand=True,padx=p(12),pady=p(10))
        self.label(main,'!   '+title,RED,self.a.f_section).pack(fill='x')
        if len(reason)>98 or reason.count('\n')>2:
            field=tk.Frame(main,bg=alert['bg'])
            field.pack(fill='x',pady=p(3))
            self.long_error=t=tk.Text(field,wrap='char',height=3,width=20,font=self.a.f_small,
                          bg=alert['bg'],fg='#84172a',relief='flat',bd=0,highlightthickness=0)
            scroll=ttk.Scrollbar(field,command=t.yview)
            t.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right',fill='y')
            t.pack(fill='x',expand=True)
            t.insert('1.0',reason)
            t.configure(state='disabled')
        else:
            self.flow(main,reason,'#811a30',self.a.f_body,width=320).pack(fill='x',pady=p(3))
        self.flow(main,tip,'#78253a',width=320).pack(fill='x')
        self.update(True)

    def dismiss(self):
        self.dismissed=True
        for child in self.alert_area.winfo_children():child.destroy()
        self.alert_area.configure(height=1)

    def filter(self,key):
        self.log_filter=key
        for k,b in self.log_buttons.items():
            b.configure(bg=SOFT if k==key else '#eaf1f7',fg=TEAL if k==key else SECOND)
            b._round()
        self.refresh_log(reset=True)

    @property
    def recent(self):
        return self.a.events.snapshot('all',-1)[-1]

    def refresh_log(self,reset=False):
        data=self.a.events.snapshot(self.log_filter,-1 if reset else self._log_serial)
        if data is None:return
        serial,errors,warns,latest,view=data
        if errors and not self.errors:
            self.nav['logs'][2].configure(text='日志与诊断  !',fg='#ffb3be')
        if reset or (errors,warns)!=(self.errors,self.warns):
            self.count.configure(text=f'错误 {errors}    警告 {warns}')
        self.errors,self.warns=errors,warns
        if latest:
            line,level=latest
            self.latest.configure(text=line,fg={'error':RED,'warn':AMBER,'info':SECOND}[level])
        if reset or (self.page=='logs' and view):
            self.write_lines(view,reset)
        self._log_serial=serial

    def write_lines(self,view,reset):
        """一批记录只跨一次 Tcl 插入调用，后台页面等切回时再重绘。"""
        t=self.a.log_text
        t.configure(state='normal')
        try:
            if reset or len(view)>=self.a.events.LIMIT:
                t.delete('1.0','end')
                self._row_heights.clear()
            contents=[]
            for s,k in view:
                tag={'error':'错误','warn':'警告','info':'信息'}[k]
                contents.extend((tag+'   '+s+'\n',k))
                self._row_heights.append(s.count('\n')+1)
            if contents:
                t.insert('end',*contents)
            # 按整条记录淘汰，避免一条多行报错只剩后半截。
            remove=0
            while len(self._row_heights)>self.a.events.LIMIT:
                remove+=self._row_heights.popleft()
            if remove:
                t.delete('1.0',f'{remove+1}.0')
            t.see('end')
        finally:
            t.configure(state='disabled')


    def running(self,on):
        a=self.a
        a.btn_stop.configure(bg=RED if on else '#e7eef4')
        a.btn_stop._round()
        a.btn_start._round()
        if on and self.page=='welcome':self.show('home')
        if on and self.message and self.message[0] not in ('配置未保存','界面异常'):
            self.dismiss()
        if not on and not a.coin_custom_paths:
            a.btn_coin_builtin.configure(state='disabled')
        if not on:self.check_controls()
        for item in a._template_cards.values():
            for b in item['controls']:b.configure(state='disabled' if on else 'normal')
        self.updated=0

    def update(self,force=False):
        if not force and time.monotonic()-self.updated<.40:return
        self.updated=time.monotonic()
        a=self.a
        eng=a.engine or a.last_engine215
        snap=eng.snapshot() if eng else a._last_finished_state
        session=getattr(eng,'session',None)
        stats=session.stats.copy() if session else {}
        video=getattr(a,'_video_panel',None) is not None
        on=a._is_busy_ui() and not video
        if self.page=='monitor':self.monitor.update()
        if self.page=='bench':self.bench_panel.update()
        if self.page=='prefs':self.speed_panel.sync()
        if self.page=='tools':self.tools.update(force)
        el=int(snap.elapsed) if snap else 0
        vals=[f'{el//3600:02d}:{el//60%60:02d}:{el%60:02d}',
              snap.funds if snap and snap.funds is not None else '—',stats.get('刷新',0),
              stats.get('购买',0),stats.get('出售',0)]
        for label,value in zip(self.metrics.values(),vals):
            label.configure(text=str(value))
        self.detail_stats.configure(text='      '.join(f'{k}   {stats.get(k,0)}' for k in ('合成','奖励','奖励出售','金币','切换','恢复','资金异常')))
        if video:state,fg='离线测试',TEAL
        elif a._stop_requested:state,fg='正在停止',AMBER
        elif on:state,fg='运行中',TEAL
        elif self.warming:state,fg='初始化中',TEAL
        elif self.failures:state,fg='初始化失败',RED
        elif snap and snap.last_error:state,fg='出错停止',RED
        elif not self.ready:state,fg='等待初始化',SECOND
        elif self.pending:state,fg='待核对',AMBER
        elif snap:state,fg='已停止',SECOND
        else:state,fg='未运行',SECOND
        a.var_status.set('●  '+state)
        a.lbl_status.configure(fg=fg)
        a.btn_start.configure(text='开始   '+a.var_hotkey_start.get())
        a.btn_stop.configure(text='停止   '+a.var_hotkey_stop.get())
        if video:
            task='正在离线测试录像，运行热键已锁定。'
        elif on:
            task=f'{getattr(session,"mode","启动中")}    {getattr(session,"action","正在检查配置")}     ·     命中 {snap.hits} 次    匹配 {snap.score:.2f}'
        elif self.warming:
            i=self.active_stage
            module=startup_check.STAGES[i] if i is not None else '识别模块'
            elapsed=int(time.monotonic()-self.check_started)
            task=f'正在载入{module}，已用 {elapsed} 秒。可以继续查看设置。'
            if self.local_status.get()!=task:self.notice(task)
        elif self.failures:task='初始化失败。请查看「启动引导」中的失败项，修正后重新检查。'
        elif not self.ready:task='正在准备初始化识别模块。'
        elif self.pending:task='请先到「启动引导」截图，或选择沿用已有配置。'
        elif snap:task=snap.last_error or snap.stop_reason or '本次运行结束'
        else:task='核对下方目标和卖牌策略后，回到普通商店按 '+a.var_hotkey_start.get()+' 开始。'
        if session and isinstance(getattr(session,'holdings',None),str):
            overview='备战区    '+str(session.holdings)
        elif self.report:
            marks=getattr(self.report,'marks',()) or ()
            funds=next((m.text for m in marks if m.text.startswith('资金')),'资金未确认')
            hits=[m.text.split('★')[-1].split('  匹')[0] for m in marks if '★' in m.text]
            overview='上次截图    '+funds+'    ·    命中目标  '+('、'.join(hits) or '无')
        else:overview='本次尚未截图，建议先确认商店、资金与十格位置。'
        self.holdings.configure(text=overview)
        self.task.configure(text=task,fg=RED if fg==RED else TEAL)
        if not force and (on or self.page not in ('welcome','home','rules')):return
        region_count=sum(bool(v.get().strip()) for v in (a.var_region,a.var_money_region,a.var_bench_region,a.var_coin_region))
        region_count+=int(bool(a.var_click_x.get().strip() and a.var_click_y.get().strip()))
        enabled=[a._template_name_full(i) for i in range(len(a.template_paths)) if a._is_template_enabled(i)]
        summary='、'.join(enabled)
        if a.fund_cycle:
            grouped={}
            for i in range(len(a.template_paths)):
                if not a._is_template_enabled(i):continue
                role=a.template_roles[i] if i<len(a.template_roles) else ''
                label='装备' if a._template_kind_at(i)=='equipment' else {'economy':'经济','stack':'叠层'}.get(role,'不参与')
                grouped.setdefault(label,[]).append(a._template_name_full(i))
            summary='    '.join(k+'组  '+'、'.join(v) for k,v in grouped.items())
        policy=f'低于 {a.fund_low} 买经济，高于 {a.fund_high} 买叠层' if a.fund_cycle else '不切组，按启用名单购买'
        sale=('自动出售奖励' if a.var_reward_auto_sell.get() else '保留奖励干员') if a.var_reward_enabled.get() else '不自动领奖'
        for text,test in [('合成后卖精锐',a._is_template_elite_sell),('买后即卖',a._is_template_auto_sell)]:
            names=[a._template_name_full(i) for i in range(len(a.template_paths)) if a._is_template_enabled(i) and test(i)]
            if names:sale+='    ·    '+text+'  '+'、'.join(names)
        if a.strategy.get('targets'):sale+='\n盟约目标    '+'    '.join(f'{k} × {v}' for k,v in a.strategy['targets'].items())
        window=a.var_target.get().strip()
        rows=[(bool(window),f'{window}    ·    UI {game_ui.MODES.get(a.game_ui_mode.get(),"未知")}' if window else '请先选择游戏窗口'),
              (region_count==5,f'已填写 {region_count} / 5 区    ·    '+('十格已校正' if a.reward_boxes else '使用默认十格')),
              (bool(enabled),summary if enabled else '尚未启用干员或装备'),
              (True,policy+'    ·    '+sale)]
        for (mark,note),(ok,text) in zip(self.steps,rows):
            mark.configure(text='✓' if ok else '!',fg=TEAL if ok else AMBER)
            note.configure(text=text,fg=SECOND if ok else AMBER)
        unprotected=a.strategy.get('initial',False)
        risk=('旧牌保护已关闭。启动时就可能切组并卖出已有的目标干员。若有精锐或想留牌，请先恢复保护。'
              if unprotected else '旧牌保护已开启。切组时保留启动前的目标牌，本次合成的精锐仍按单卡设置处理。')
        if not a.fund_cycle:
            risk='未开启资金切换，按单卡卖牌设置处理。'
        color=AMBER if unprotected and a.fund_cycle else SECOND
        positions=a.strategy.get('protected_slots',[])
        if positions:risk+='  手动保护第 '+ '、'.join(str(x) for x in positions)+' 格。'
        self.risk_hint.configure(text=risk,fg=color)
        self.protect.configure(text=risk,fg=color)
        self.safety.configure(text=risk+' 可在「盟约目标与策略」的「保护与恢复」中修改。',fg=color)
        self.strategy.configure(text=policy+('。\n两条线之间保持当前组，启动时先叠层。' if a.fund_cycle else '。')+
                                f'\n已设置 {len(a.strategy.get("targets",{}))} 个盟约目标。')
        if self.page=='home' and not self.warming and not on:
            try:
                cfg=a._read_config_from_ui()
                cfg.validate()
            except (ValueError,TypeError,tk.TclError) as exc:
                self.check_note.configure(text='待处理    '+str(exc),fg=AMBER)
            else:
                self.check_note.configure(text='基本参数已填写。点击「检查配置」还可以核对图片文件。',fg=TEAL)
        if force:self.root.after_idle(self.panels[self.page][3])
        self.side_status.configure(text=f'刷新下限    {a.var_click_interval.get()} ms')

