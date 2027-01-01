"""五区标定窗口。保留客户区整数坐标，画布只负责显示与编辑。"""
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from regions import NAMES, COLORS, validate

BG="#f3f6fb"
INK="#132846"


class RegionEditor(tk.Toplevel):
    def __init__(self, parent, rgb, rects, scores, save, close):
        super().__init__(parent)
        self.title("五区标定  ·  确认两个对角点")
        self.configure(bg=BG)
        self.image=Image.fromarray(rgb)
        self.w,self.h=self.image.size
        self.initial=list(rects)
        self.rects=list(rects)
        self.scores=scores
        self.save,self.close=save,close
        self.active=rects.index(None) if None in rects else 4
        self.drag=None
        self.drawing=False
        self.history=[]
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        self.top=int(.38*self.h)
        width=int(min(1570,sw*.92,(sh-320)*self.w/(self.h-self.top)))
        self.s=width/self.w
        height=round((self.h-self.top)*self.s)
        self.resizable(False,False)
        head=tk.Frame(self,bg="#102338")
        head.pack(fill="x")
        tk.Label(head,text="游戏区域标定",font=("Microsoft YaHei UI",14,"bold"),
                 bg="#102338",fg="white").pack(side="left",padx=16,pady=9)
        text=("手动校正" if scores is None else f"自动定位 {sum(r is not None for r in rects)} / 5")
        tk.Label(head,text=f"{text}     ·     {self.w} × {self.h}     ·     客户区坐标",
                 bg="#102338",fg="#9cc4e6",font=("Microsoft YaHei UI",10)).pack(side="right",padx=16)
        tabs=tk.Frame(self,bg=BG)
        tabs.pack(fill="x",padx=10,pady=8)
        self.buttons=[]
        for i in range(5):
            btn=tk.Button(tabs,command=lambda j=i:self.select(j),relief="flat",cursor="hand2",
                          font=("Microsoft YaHei UI",10,"bold"),pady=5,bd=0)
            btn.pack(side="left",fill="x",expand=True,padx=3)
            self.buttons.append(btn)
        self.canvas=tk.Canvas(self,width=width,height=height,highlightthickness=0,cursor="crosshair",bg="#0d1825")
        self.canvas.pack()
        self.photo=ImageTk.PhotoImage(self.image.crop((0,self.top,self.w,self.h)).resize((width,height),
                                     Image.Resampling.LANCZOS),master=self)
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        self.canvas.bind("<Button-1>",self.press)
        self.canvas.bind("<B1-Motion>",self.move)
        self.canvas.bind("<ButtonRelease-1>",self.release)
        body=tk.Frame(self,bg=BG)
        body.pack(fill="x",padx=14,pady=10)
        self.preview=tk.Canvas(body,width=235,height=84,bg="#14243b",highlightthickness=0)
        self.preview.pack(side="right",padx=(8,0))
        self.tip=tk.StringVar(self)
        tk.Label(body,textvariable=self.tip,fg="#294565",bg=BG,font=("Microsoft YaHei UI",10)).pack(anchor="w")
        row=tk.Frame(body,bg=BG)
        row.pack(anchor="w",pady=(8,2))
        self.fields=[]
        for k,name in enumerate(["左上 X","Y","右下 X","Y"]):
            tk.Label(row,text=name,fg=INK,bg=BG).pack(side="left",padx=(0,5))
            var=tk.StringVar(self)
            e=tk.Spinbox(row,textvariable=var,from_=0,to=self.w if k%2==0 else self.h,
                         width=6,font=("Consolas",11),command=self.apply_fields)
            e.pack(side="left",padx=(0,9))
            e.bind("<Return>",lambda ev:self.apply_fields())
            self.fields.append(var)
        self.button(row,"更新坐标",self.apply_fields)
        self.info=tk.StringVar(self)
        tk.Label(body,textvariable=self.info,bg=BG,fg="#516885").pack(anchor="w")
        foot=tk.Frame(self,bg=BG)
        foot.pack(fill="x",padx=12,pady=(0,13))
        self.button(foot,"重画当前区域",self.redraw)
        self.button(foot,"撤销",self.undo)
        self.button(foot,"还原本次",self.reset)
        self.button(foot,"保存五区并应用",self.apply,True)
        tk.Button(foot,text="取消",command=self.close,bg="white",fg=INK,relief="flat",
                  padx=15,pady=6,cursor="hand2").pack(side="right",padx=5)
        self.bind("<Control-z>",lambda e:self.undo())
        self.bind("<Escape>",lambda e:self.close())
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.paint()
        self.update_idletasks()
        self.geometry(f"+{max(0,(sw-self.winfo_reqwidth())//2)}+{max(0,(sh-self.winfo_reqheight())//2)}")
        self.grab_set()
        self.lift()
        self.focus_force()

    def button(self,parent,text,cmd,primary=False):
        tk.Button(parent,text=text,command=cmd,padx=12,pady=5,relief="flat",cursor="hand2",
                  bg="#00776f" if primary else "#dfe9f5",fg="white" if primary else INK,
                  font=("Microsoft YaHei UI",10)).pack(side="right" if primary else "left",padx=3)

    def paint(self):
        c=self.canvas
        c.delete("roi")
        for i in [j for j in range(5) if j!=self.active]+[self.active]:
            rect=self.rects[i]
            note="待补画" if not rect else "手动" if rect!=self.initial[i] else (
                f"{self.scores[i]:.0%}" if self.scores and self.scores[i] is not None else "自动定位" if self.scores else "已标定")
            self.buttons[i].configure(text=f"{NAMES[i]}  {note}",
                  fg=INK if i==self.active else "#354861",bg=COLORS[i] if i==self.active else "#e1e9f4")
            if not rect: continue
            l,t,r,b=rect
            x,y,u,v=l*self.s,(t-self.top)*self.s,r*self.s,(b-self.top)*self.s
            color=COLORS[i]
            c.create_rectangle(x,y,u,v,outline=color,width=2 if i==self.active else 1,tags="roi")
            tx=min(x,self.w*self.s-92)
            ty=max(y-23,0)
            if i==4: tx,ty=x-89,y-1
            c.create_rectangle(tx,ty,tx+81,ty+21,fill="#102338",outline=color,tags="roi")
            c.create_text(tx+40,ty+10,text=NAMES[i],font=("Microsoft YaHei UI",9,"bold"),fill=color,tags="roi")
            if i==3:
                a,d=(x+u)/2,(y+v)/2
                for width,stroke in [(4,"#101820"),(2,"white")]:
                    c.create_line(a-9,d,a+9,d,fill=stroke,width=width,tags="roi")
                    c.create_line(a,d-9,a,d+9,fill=stroke,width=width,tags="roi")
            if i==self.active:
                for px in (x,u):
                    for py in (y,v):
                        c.create_rectangle(px-4,py-4,px+4,py+4,fill="white",outline="#112137",tags="roi")
        self.preview.delete("all")
        rect=self.rects[self.active]
        for var,val in zip(self.fields,rect or ("",)*4): var.set(val)
        tip=["框住商店六个卡位，从卡片上沿到名称下方。","覆盖整排十格，从等阶标到木板下沿。",
             "框住横排五个装备槽，空槽也要保留。","框住黄色刷新按钮，白色十字为实际点击位置。",
             "资金区至少预留两位数字。请检查右侧放大图，排除菱形、边框和下方文字。"][self.active]
        self.tip.set("按住鼠标左键，从一个角拖到对角。" if self.drawing or not rect else tip)
        self.info.set("待补画   "+NAMES[self.active]+"    ·    "+tip if not rect else "点击上方区域名切换，拖动框内移动，拖动白色角点调整大小。")
        if rect:
            l,t,r,b=rect
            if r<=l or b<=t: return
            crop=self.image.crop(rect)
            z=min(225/(r-l),75/(b-t))
            self.chip=ImageTk.PhotoImage(crop.resize((max(1,round(z*(r-l))),max(1,round(z*(b-t)))),
                                         Image.Resampling.NEAREST if z>1 else Image.Resampling.LANCZOS),master=self)
            self.preview.create_image(117,42,image=self.chip)
            info=f"区域 {r-l} × {b-t} 像素     ·     拖动框内移动，拖动白色角点调整大小。"
            if self.active==3: info+=f"   刷新点 ({(l+r)//2}, {(t+b)//2})"
            self.info.set(info)

    def select(self,index):
        if self.rects[self.active] and not self.apply_fields(): return
        self.active=index
        self.drawing=False
        self.paint()

    def point(self,event):
        return max(0,min(self.w,round(event.x/self.s))),max(self.top,min(self.h,self.top+round(event.y/self.s)))

    def press(self,event):
        x,y=self.point(event)
        current=self.rects[self.active]
        if not current or self.drawing:
            mode=("draw",x,y)
        else:
            l,t,r,b=current
            for a in (l,r):
                for d in (t,b):
                    if abs(x-a)*self.s<7 and abs(y-d)*self.s<7:
                        self.drag=(("draw",l+r-a,t+b-d),self.rects.copy())
                        return
            order=[self.active]+[i for i in range(5) if i!=self.active]
            for i in order:
                if not self.rects[i]: continue
                l,t,r,b=self.rects[i]
                if l<=x<=r and t<=y<=b:
                    self.active=i
                    break
            else: return
            mode=("move",x,y)
        self.drag=(mode,self.rects.copy())
        self.paint()

    def move(self,event):
        if not self.drag: return
        (kind,x0,y0),old=self.drag
        x,y=self.point(event)
        if kind=="draw":
            rect=(min(x,x0),min(y,y0),max(x,x0),max(y,y0))
        else:
            l,t,r,b=old[self.active]
            dx=max(-l,min(self.w-r,x-x0))
            dy=max(self.top-t,min(self.h-b,y-y0))
            rect=(l+dx,t+dy,r+dx,b+dy)
        self.rects[self.active]=rect
        self.paint()

    def release(self,event):
        if not self.drag: return
        _,old=self.drag
        box=self.rects[self.active]
        if not box or box[2]-box[0]<4 or box[3]-box[1]<4:
            self.rects=old
        elif old!=self.rects:
            self.history.append(old)
        self.drawing=False
        self.drag=None
        self.paint()

    def redraw(self):
        self.drawing=True
        self.paint()

    def undo(self):
        if self.history: self.rects=self.history.pop()
        self.drawing=False
        self.paint()

    def reset(self):
        self.history.append(self.rects.copy())
        self.rects=self.initial.copy()
        self.drawing=False
        self.paint()

    def apply_fields(self):
        try:
            rect=tuple(int(var.get()) for var in self.fields)
            l,t,r,b=rect
            if not (0<=l<=r-4<=self.w-4 and self.top<=t<=b-4<=self.h-4): raise ValueError
        except ValueError:
            self.info.set(NAMES[self.active]+"未完成。请拖动鼠标画出区域，或填写两个对角点。")
            return False
        if self.rects[self.active]!=rect:
            self.history.append(self.rects.copy())
            self.rects[self.active]=rect
            self.paint()
        return True

    def apply(self):
        if not self.apply_fields(): return
        try:
            validate(self.rects,(self.w,self.h))
            self.save(self.rects)
        except (ValueError,OSError) as exc:
            messagebox.showwarning("暂时不能保存",str(exc),parent=self)
            return
        self.close()
