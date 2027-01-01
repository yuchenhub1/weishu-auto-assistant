"""Manual, offline PRTS model binding and one-frame shop inspection."""
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps
import prts_catalog as db
from tk_traces import watch_write

BG='#f4f6f8'
TEXT='#152b3e'
ACCENT='#08675e'


def photo(im, w, h, bg='#243747'):
    thumb=ImageOps.contain(im.convert('RGBA'),(w,h),Image.Resampling.LANCZOS)
    out=Image.new('RGBA',(w,h),bg)
    out.alpha_composite(thumb,((w-thumb.width)//2,(h-thumb.height)//2))
    return ImageTk.PhotoImage(out)


class Picker(tk.Toplevel):
    def __init__(self,parent,card,hint='',previous=None,*,adding=False,required=''):
        super().__init__(parent)
        self.title('选择 PRTS 正面模型')
        self.configure(bg=BG,padx=18,pady=14)
        self.transient(parent)
        self.result=None
        self.entries=db.entries()
        self.adding = adding
        if isinstance(card, Image.Image):
            self.card = photo(card, 196, 124)
        else:
            from shop_import import bound_name
            with Image.open(card) as image:
                required = bound_name(image)
                self.card = photo(image, 140, 103)
        self.required = required
        self.bind('<Escape>',lambda e:self.destroy())
        self.query=tk.StringVar()
        self.caption=tk.StringVar()
        tk.Label(self,text='绑定备战区干员',bg=BG,fg=TEXT,font=('Microsoft YaHei UI',14,'bold')).grid(row=0,column=0,columnspan=2,sticky='w')
        help_text = '搜索干员名或皮肤名，选择与游戏中一致的外观。'
        if required:
            help_text = f'文字已确认「{required}」，仅可绑定这名干员的外观。'
        elif adding:
            help_text = '请对照右侧文字，亲自核对干员名。头像建议可能有误，不确定时请取消重截。'
        tk.Label(self,text=help_text,fg='#526476',bg=BG).grid(row=1,column=0,columnspan=2,sticky='w',pady=(5,14))
        left=tk.Frame(self,bg=BG)
        left.grid(row=2,column=0,sticky='nsew',padx=(0,16))
        entry=ttk.Entry(left,textvariable=self.query,width=29)
        entry.pack(fill='x',pady=(0,6))
        scroll=ttk.Scrollbar(left)
        scroll.pack(side='right',fill='y')
        self.list=tk.Listbox(left,exportselection=False,yscrollcommand=scroll.set,relief='flat',
            highlightthickness=1,highlightbackground='#c9d3dd',height=16,width=31,
            selectbackground=ACCENT,selectforeground='white',activestyle='none')
        self.list.pack(fill='both',expand=True)
        scroll.configure(command=self.list.yview)
        self.list.bind('<<ListboxSelect>>',self.show)
        self.list.bind('<Double-Button-1>',self.apply)
        self.list.bind('<Return>',self.apply)
        right=tk.Frame(self,bg=BG)
        right.grid(row=2,column=1,sticky='n')
        tk.Label(right,image=self.card,bd=0).grid(row=0,column=0,padx=(0,6))
        self.portrait=tk.Label(right,bg=BG,bd=0)
        self.portrait.grid(row=0,column=1)
        for j,label in enumerate(['姓名与盟约' if adding else '导入的卡面','图鉴默认头像']):
            tk.Label(right,text=label,fg=TEXT,bg=BG).grid(row=1,column=j,pady=(3,8))
        self.body=tk.Label(right,bg=BG,bd=0)
        self.body.grid(row=2,column=0,columnspan=2)
        tk.Label(right,textvariable=self.caption,bg=BG,fg=ACCENT,wraplength=288).grid(row=3,column=0,columnspan=2,pady=(6,0))
        footer=tk.Frame(self,bg=BG)
        footer.grid(row=3,column=0,columnspan=2,sticky='ew',pady=(16,0))
        self.count=tk.Label(footer,bg=BG,fg='#526476')
        self.count.pack(side='left')
        self.confirm=tk.Button(footer,text='确认姓名并添加' if adding else '绑定此模型',command=self.apply,bg=ACCENT,fg='white',relief='flat',padx=14,pady=5)
        self.confirm.pack(side='right')
        ttk.Button(footer,text='取消',command=self.destroy).pack(side='right',padx=10)
        watch_write(self, self.query, self.search)
        self.query.set(required or next((n for n in sorted({r['name'] for r in self.entries},key=len,reverse=True) if n==hint or (len(n)>1 and n in hint)),''))
        if previous is not None and (not required or self.entries[previous]['name']==required):
            self.query.set(self.entries[previous]['name'])
            self.select(self.ids.index(previous))
        entry.focus_set()
        entry.selection_range(0,'end')
        self.grab_set()

    def select(self,i):
        self.list.selection_clear(0,'end')
        self.list.selection_set(i)
        self.list.see(i)
        self.show()

    def search(self,*_):
        term=self.query.get().strip().casefold()
        self.ids=[i for i,r in enumerate(self.entries)
                  if (not self.required or r['name']==self.required)
                  and term in (r['name']+' '+r['skin']+' '+r['operator']).casefold()]
        self.ids.sort(key=lambda i:(self.entries[i]['name'].casefold()!=term,self.entries[i]['name'],self.entries[i]['skin']!='默认'))
        self.list.delete(0,'end')
        for i in self.ids:
            r=self.entries[i]
            self.list.insert('end',r['name']+' · '+r['skin'])
        self.count.configure(text=f'{len(self.ids)} 个外观')
        if term and self.ids:
            self.select(0)
        else:
            self.show()

    def show(self,*_):
        if not self.list.curselection():
            self.confirm.configure(state='disabled')
            self.caption.set('请选择干员和外观' if self.ids else '未找到该干员')
            self.body.configure(image='')
            self.portrait.configure(image='')
            return
        i=self.ids[self.list.curselection()[0]]
        self.pics=(photo(db.preview(i,True),140,103),photo(db.preview(i),286,186))
        self.portrait.configure(image=self.pics[0])
        self.body.configure(image=self.pics[1])
        self.caption.set(self.entries[i]['name']+' · '+self.entries[i]['skin'])
        self.confirm.configure(state='normal')

    def apply(self,*_):
        if self.list.curselection():
            index=self.ids[self.list.curselection()[0]]
            entry=self.entries[index]
            if self.required and entry['name'] != self.required:
                return
            if self.adding and not self.required and not messagebox.askokcancel(
                    '核对姓名与盟约',
                    f"能在「姓名与盟约」图上读到「{entry['name']}」，且备战外观为「{entry['skin']}」吗？"
                    "\n\n确认后使用这张文字截图。姓名、盟约或职业图标被遮挡时，请取消重截。",
                    parent=self, default='cancel'):
                return
            self.result=index
            self.destroy()


def inspect_shop(parent,rgb,*,client_width=1920,mode='auto'):
    import avatar_match, shop_import
    cards = shop_import.cards(rgb,client_width=client_width,mode=mode)
    dialog=tk.Toplevel(parent)
    dialog.title('商店识别预览 · 仅添加模板')
    dialog.transient(parent)
    dialog.configure(bg=BG,padx=14,pady=14)
    result=[]
    dialog.bind('<Escape>',lambda e:dialog.destroy())
    tk.Label(dialog,text='选择要添加的干员卡',bg=BG,fg=TEXT,font=('Microsoft YaHei UI',13,'bold')).grid(row=0,column=0,columnspan=6,sticky='w')
    tk.Label(dialog,text='上方为原卡，下方为待保存的姓名与盟约。请检查文字完整，核对本体后再添加。',bg=BG,fg=TEXT).grid(row=1,column=0,columnspan=6,sticky='w',pady=(4,12))
    photos=[]
    for j,card in enumerate(cards):
        l,r=(round(i*rgb.shape[1]/6) for i in (j,j+1))
        tile=rgb[:,l:r].copy()
        photos.append(photo(Image.fromarray(tile),125,160))
        tk.Label(dialog,image=photos[-1],bd=0).grid(row=2,column=j,padx=3)
        if card.image is not None:
            photos.append(photo(card.image,125,82))
            tk.Label(dialog,image=photos[-1],bd=0).grid(row=3,column=j,pady=4)
        label=card.reason or card.name or '需手动核对姓名'
        tk.Label(dialog,text=label,bg=BG,fg=ACCENT if card.name else TEXT,wraplength=122).grid(row=4,column=j,pady=4)
        def choose(tile=tile,card=card):
            result.append((card,tile))
            dialog.destroy()
        ttk.Button(dialog,text=f'添加第 {j+1} 格',command=choose,state='normal' if card.image is not None else 'disabled').grid(row=5,column=j)
    tk.Label(dialog,text='新条目默认停用。添加后请核对分组和卖牌设置，再手动启用。',bg=BG,fg=TEXT).grid(row=6,column=0,columnspan=5,sticky='w',pady=(14,0))
    ttk.Button(dialog,text='取消',command=dialog.destroy).grid(row=6,column=5,pady=(14,0))
    dialog.grab_set()
    parent.wait_window(dialog)
    if not result:
        return None
    card,tile = result[0]
    hint = card.name
    if not hint:
        guess, _, reliable = avatar_match.predict(tile,True,True)
        hint = guess if reliable else ''
    picker=Picker(parent,card.image,hint,adding=True,required=card.name)
    parent.wait_window(picker)
    return (card,picker.result) if picker.result is not None else None
