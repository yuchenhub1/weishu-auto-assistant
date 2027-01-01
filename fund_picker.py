"""Fund settings are committed as a group when the user clicks Save."""
import tkinter as tk
from tkinter import ttk,messagebox
from fund_cycle import ROLES
from tk_traces import watch_write

class FundPicker(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app.root)
        self.title('资金切换与干员分组')
        self.transient(app.root)
        self.result=None
        self.bind('<Escape>',lambda e:self.destroy())
        self.enabled=tk.BooleanVar(self,app.fund_cycle)
        self.low=tk.StringVar(self,str(app.fund_low))
        self.high=tk.StringVar(self,str(app.fund_high))
        self.roles=list(app.template_roles)
        self.app=app
        box=ttk.Frame(self,padding=app.px(16))
        box.pack(fill='both',expand=True)
        ttk.Label(box,text="经济与叠层",font=('Microsoft YaHei UI',14,'bold')).pack(anchor='w')
        self.switch=tk.Checkbutton(box,text='按资金自动切换干员组，并清理余牌',variable=self.enabled,
               font=app.f_body_bold,bg='#f1f5f9',activebackground='#f1f5f9',indicatoron=False,
               image=app.ui.switches[0],selectimage=app.ui.switches[1],compound='left',padx=app.px(5),
               selectcolor='#f1f5f9',offrelief='flat',relief='flat',bd=0,cursor='hand2')
        self.switch.pack(anchor='w',pady=(8,6))
        settings=ttk.Frame(box)
        settings.pack(fill='x')
        for label,var in [('资金下限 X',self.low),('资金上限 Y',self.high)]:
            ttk.Label(settings,text=label).pack(side='left')
            ttk.Entry(settings,width=6,justify='center',textvariable=var).pack(side='left',padx=(7,18),ipady=3)
        self.on_hint=ttk.Label(box,justify='left')
        self.off_hint=ttk.Label(box,justify='left',text=(
            '不勾选　所有已启用干员都按各自设置购买，包括「不参与」。\n'
            '　　　　资金变化不会触发清仓，原有卖牌设置仍生效。'))
        self.on_hint.pack(anchor='w',pady=(8,0))
        self.off_hint.pack(anchor='w',pady=(6,10))
        for var in (self.enabled,self.low,self.high):
            watch_write(self, var, self.update_hints)
        self.update_hints()
        table=ttk.Frame(box)
        table.pack(fill='both',expand=True)
        self.tree=ttk.Treeview(table,columns=('card','on','role'),show='headings',height=7 if self.winfo_screenheight()>=app.px(850) else 5,selectmode='browse')
        for col,title,width in [('card','已添加的干员',200),('on','是否启用',94),('role','分组',134)]:
            self.tree.heading(col,text=title)
            self.tree.column(col,width=app.px(width),anchor='center')
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        self.tree.pack(side='left',fill='both',expand=True)
        for i in range(len(app.template_paths)):
            if app._template_kind_at(i)=='operator':
                self.tree.insert('','end',iid=str(i),values=(app._template_name_full(i),'已启用' if app._is_template_enabled(i) else '停用',ROLES[self.roles[i]]))
        if self.tree.get_children():
            self.tree.selection_set(self.tree.get_children()[0])
        line=ttk.Frame(box)
        line.pack(fill='x',pady=(8,6))
        ttk.Label(line,text="把选中卡片设为").pack(side='left')
        for role,label in ROLES.items():
            ttk.Button(line,text=label,command=lambda r=role:self.assign(r)).pack(side='left',padx=4)
        ttk.Label(box,wraplength=app.px(510),foreground='#536678',justify='left',
            text="开启时每组至少启用一名干员，组内已启用的干员都要绑定本体。「不参与」的干员不购买也不清理。装备仍按原设置购买。").pack(anchor='w',pady=5)
        bottom=ttk.Frame(box)
        bottom.pack(fill='x',pady=(8,0))
        ttk.Button(bottom,text='保存',style='Primary.TButton',command=self.save).pack(side='right')
        ttk.Button(bottom,text='取消',command=self.destroy).pack(side='right',padx=8)
        self.update_idletasks()
        self.geometry(f'+{max(0,(self.winfo_screenwidth()-self.winfo_reqwidth())//2)}+{max(0,(self.winfo_screenheight()-self.winfo_reqheight())//2-app.px(20))}')
        self.grab_set()

    def update_hints(self,*_):
        enabled=self.enabled.get()
        try:
            x,y=int(self.low.get()),int(self.high.get())
            if not 0<x<y<=9999:
                raise ValueError
        except ValueError:
            text='勾选后　请填写 1 到 9999 的整数，下限须小于上限。'
        else:
            text=(f'勾选后　低于 {x} 只买经济干员，卖掉未合成的叠层余牌。\n'
                  f'　　　　高于 {y} 只买叠层干员，卖掉未合成的经济余牌。\n'
                  f'　　　　{x} 到 {y}（含两端）保持当前组，刚启动时先叠层。\n'
                  '　　　　经济组直接用币，转叠层时只核验一轮，清完余币再卖。\n'
                  '　　　　叠层期间不查装备格，不投币。')
        self.on_hint.configure(text=text,foreground='#006f78' if enabled else '#536678')
        self.off_hint.configure(foreground='#536678' if enabled else '#006f78')

    def assign(self,role):
        for i in self.tree.selection():
            self.roles[int(i)]=role
            self.tree.set(i,'role',ROLES[role])

    def save(self):
        try:
            low,high=int(self.low.get()),int(self.high.get())
            if not 0<low<high<=9999:raise ValueError
        except ValueError:
            messagebox.showwarning('资金切换','请输入整数，要求 0 < X < Y ≤ 9999。',parent=self)
            return
        if self.enabled.get():
            active=[int(i) for i in self.tree.get_children() if self.app._is_template_enabled(int(i)) and self.roles[int(i)]!='none']
            if len({self.roles[i] for i in active})<2:
                messagebox.showwarning('资金切换','请启用并分配至少一名经济干员和一名叠层干员。',parent=self)
                return
            if any(not self.app._template_body_path(i) for i in active):
                messagebox.showwarning('资金切换','请为分组中的干员绑定本体后再开启资金切换。',parent=self)
                return
        self.result=self.enabled.get(),low,high,self.roles
        self.destroy()
