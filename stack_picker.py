"""Preset chooser. Changes are applied only on explicit confirmation."""
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk,Image
import stack_cards as cards

BG='#f6f8fb'
INK='#1b2d40'
ACCENT='#007e8a'


class StackPicker(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app.root)
        self.title('选择叠层干员')
        self.transient(app.root)
        self.resizable(False,False)
        self.configure(background=BG,padx=16,pady=14)
        self.result=None
        self.bind('<Escape>',lambda _e:self.destroy())
        self.chosen={n for n,i in cards.current(app.template_paths).items() if app._is_template_enabled(i)}
        self.manual=cards.manual_names(app)
        self.tiles={}
        self.pics=[]
        self.elite=tk.BooleanVar(self,value=True)
        self.skip_coins=bool(getattr(app,'fund_cycle',False))
        self.coins=tk.BooleanVar(self,value=not self.skip_coins)
        head=tk.Frame(self,bg=BG)
        head.pack(fill='x',pady=(0,12))
        tk.Label(head,text='选择叠层干员',font=('Microsoft YaHei UI',14,'bold'),bg=BG,fg=INK).pack(side='left')
        self.summary=tk.Label(head,bg=BG,fg='#506783')
        self.summary.pack(side='right')
        grid=tk.Frame(self,bg=BG)
        grid.pack(fill='x')
        data=cards.preload()
        for i,(name,tier) in enumerate(zip(cards.NAMES,cards.TIERS)):
            face=data[name][0].resize((app.px(54),app.px(45)),Image.Resampling.LANCZOS)
            self.pics.append(ImageTk.PhotoImage(face,master=self))
            tile=tk.Frame(grid,highlightthickness=2,cursor='arrow' if name in self.manual else 'hand2')
            tile.columnconfigure(1,weight=1)
            pic=tk.Label(tile,image=self.pics[-1],bd=0)
            pic.grid(row=0,column=0,rowspan=2,padx=(5,6),pady=5)
            caption=tk.Label(tile,anchor='w',text=f'{name} · {tier} 阶',font=('Microsoft YaHei UI',10,'bold'),fg=INK,bd=0,padx=0)
            caption.grid(row=0,column=1,sticky='w',pady=(3,0))
            sub=tk.Label(tile,text=cards.pact_label(name),anchor='w',fg='#405971',font=('Microsoft YaHei UI',9),bd=0,padx=0)
            sub.grid(row=1,column=1,columnspan=2,sticky='w',padx=(0,4),pady=(0,3))
            mark=tk.Label(tile,width=4 if name in self.manual else 2,font=('Microsoft YaHei UI',10,'bold'))
            mark.grid(row=0,column=2,padx=(0,3))
            self.tiles[name]=tile,pic,caption,sub,mark
            for w in self.tiles[name]:
                w.bind('<Button-1>',lambda e,n=name:self.toggle(n))
        # Measure the actual font at the current DPI, including the longest pact list.
        self.update_idletasks()
        tile_width=max(w[0].winfo_reqwidth() for w in self.tiles.values())+6
        available=self.winfo_screenwidth()-64
        cols=next((c for c in (5,4,3) if c*tile_width<=available),2)
        for c in range(cols):
            grid.columnconfigure(c,weight=1,uniform='cards')
        for i,widgets in enumerate(self.tiles.values()):
            widgets[0].grid(row=i//cols,column=i%cols,padx=3,pady=4,sticky='nsew')
        settings=tk.Frame(self,bg=BG)
        settings.pack(fill='x',pady=(12,4))
        tk.Label(settings,text='首次添加的卡片',bg=BG,fg=INK).pack(side='left')
        tk.Checkbutton(settings,text='精锐后再卖',variable=self.elite,command=self.refresh,bg=BG,activebackground=BG,indicatoron=False,selectcolor=BG,bd=0,relief='flat',offrelief='flat',compound='left',image=app.ui.switches[0],selectimage=app.ui.switches[1],padx=app.px(4),cursor='hand2').pack(side='left',padx=8)
        self.coin_button=tk.Checkbutton(settings,text='卖前使用金币（叠层期间停用）' if self.skip_coins else '卖前使用金币',variable=self.coins,bg=BG,activebackground=BG,indicatoron=False,selectcolor=BG,bd=0,relief='flat',offrelief='flat',compound='left',image=app.ui.switches[0],selectimage=app.ui.switches[1],padx=app.px(4),cursor='hand2')
        self.coin_button.pack(side='left')
        help_text='仅勾选的预设参与购买。已添加卡片保留原策略，可在干员名单中点「设置」调整本体和卖牌方式。'
        if self.manual:
            help_text='标有「自定」的干员已在名单中，请在「干员与装备」调整。全选和清空仅更改预设开关，保留原策略。'
        tk.Label(self,text=help_text,anchor='w',wraplength=cols*tile_width-10,justify='left',bg=BG,fg='#506783').pack(fill='x',pady=(0,12))
        buttons=tk.Frame(self,bg=BG)
        buttons.pack(fill='x')
        for text,cmd in [('全选',lambda:self.set_all(True)),('清空',lambda:self.set_all(False))]:
            ttk.Button(buttons,text=text,command=cmd).pack(side='left',padx=(0,6))
        tk.Button(buttons,text='应用选择',command=self.apply,relief='flat',bg=ACCENT,fg='white',padx=18,pady=5).pack(side='right')
        ttk.Button(buttons,text='取消',command=self.destroy).pack(side='right',padx=10)
        self.refresh()
        self.update_idletasks()
        self.geometry(f'+{max(0,(self.winfo_screenwidth()-self.winfo_reqwidth())//2)}+{max(0,(self.winfo_screenheight()-self.winfo_reqheight())//2-app.px(20))}')
        self.grab_set()

    def toggle(self,name):
        if name in self.manual:
            return
        self.chosen.symmetric_difference_update({name})
        self.refresh()

    def set_all(self,on):
        self.chosen=set(cards.NAMES)-self.manual if on else set()
        self.refresh()

    def refresh(self):
        self.summary.configure(text=f'已选 {len(self.chosen)} 位（可选 {len(cards.NAMES)-len(self.manual)} 位）')
        for name,widgets in self.tiles.items():
            active=name in self.chosen
            fill='#dbf4f4' if active else '#edf2f8'
            for widget in widgets:
                widget.configure(bg=fill)
            widgets[0].configure(highlightbackground=ACCENT if active else '#d8e2ee')
            if name in self.manual:
                widgets[-1].configure(text='自定',fg='#526476',bg=fill)
            else:
                widgets[-1].configure(text='✓' if active else '',fg='white',bg=ACCENT if active else fill)
        self.coin_button.configure(state='normal' if self.elite.get() and not self.skip_coins else 'disabled')

    def apply(self):
        self.result=(self.chosen,self.elite.get(),self.elite.get() and self.coins.get())
        self.destroy()
