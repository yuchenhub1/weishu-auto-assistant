"""YOLO 备战区定位和十格校正。只在用户请求标定时运行，运行过程不接管原商店。"""
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageTk

from reward_bench import DEFAULT_BOXES, validate_boxes


def _pointer_on_floor(frame, cx, cy):
    """Reject a rendered cursor on a bare bench, never infer an empty slot."""
    # Candidate coordinates and the pointer template share the 1080p reference.
    # A badge, a silhouette, or feet at the bottom all veto the rejection.
    x,y=round(cx-60.5),round(cy-90)
    tile=frame[y:y+180,x:x+121]
    if tile.shape[:2]!=(180,121):
        return False
    badge=cv2.cvtColor(tile[14:44,8:36],cv2.COLOR_RGB2GRAY)
    if cv2.countNonZero(cv2.compare(badge,94,cv2.CMP_LT))>=badge.size*.15:
        return False
    gray=cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
    body=gray[55:152,23:97]
    feet=gray[146:169,28:92]
    if (cv2.countNonZero(cv2.compare(body,94,cv2.CMP_LT))>=body.size*.045
            or cv2.countNonZero(cv2.compare(feet,94,cv2.CMP_LT))>=feet.size*.02):
        return False
    edges=cv2.absdiff(feet[:,1:],feet[:,:-1])
    if cv2.countNonZero(cv2.compare(edges,18,cv2.CMP_GT))>=edges.size*.02:
        return False
    from shop_cursor import arrows
    return any(0<=x<=72 and 20<=y<=110 for x,y in arrows(tile))


def detect(rgb, model):
    """单类 YOLO，输出为每个 16px 网格的物体分数、中心偏移及宽高。"""
    from regions import onnx_forward
    frame = rgb if rgb.shape[:2] == (1080,1920) else cv2.resize(rgb,(1920,1080),interpolation=cv2.INTER_AREA)
    rects, scores = [], []
    # 标准排布的干员中心恰好落在网格行边界，部分格又接近列边界。
    # 仅在标定时对同一帧再平移半格推理，映射回客户区后统一去重。
    for shift in (0, 24):
        strip = frame[525-shift:813-shift]
        if shift:
            strip = cv2.copyMakeBorder(strip[:,:-shift],0,0,shift,0,cv2.BORDER_REPLICATE)
        scaled = cv2.resize(strip,(640,96),interpolation=cv2.INTER_AREA)
        out = onnx_forward(model,scaled).reshape(5,6,40)
        obj, dx, dy = 1. / (1. + np.exp(-np.clip(out[:3], -30, 30)))
        for i,j in zip(*np.where(obj >= .55)):
            cx = 48*(j+float(dx[i,j]))-shift
            cy = 525+48*(i+float(dy[i,j]))-shift
            w,h = np.exp(np.clip(out[3:,i,j], -.3, .3)) * [120,180]
            if 295 <= cx <= 1500 and abs(cy-669) < 45:
                rects.append([round(cx-w/2), round(cy-h/2), round(w), round(h)])
                scores.append(float(obj[i,j]))
    hits = {}
    for k in np.asarray(cv2.dnn.NMSBoxes(rects,scores,.55,.38)).reshape(-1):
        x,y,w,h = rects[k]
        cx,cy = x+w/2, y+h/2
        slot = round((cx-351.5)/121.25)
        if (0 <= slot < 10 and abs(cx-351.5-slot*121.25) < 42
                and slot not in hits and not _pointer_on_floor(frame,cx,cy)):
            hits[slot] = (cx,cy,scores[k])
    # 空位也必须保留。按可见干员的中心位置估计整排的偏移，避免个别检测框抖动。
    dx = dy = 0
    if hits:
        dx = round(float(np.median([cx-DEFAULT_BOXES[i][0]-60.5 for i,(cx,cy,s) in hits.items()])))
        dy = round(float(np.median([cy-669 for cx,cy,s in hits.values()])))
        if abs(dx) <= 3: dx = 0
        if abs(dy) <= 3: dy = 0
    return [(x+dx,y+dy,w,h) for x,y,w,h in DEFAULT_BOXES], hits


class Editor(tk.Toplevel):
    def __init__(self, parent, rgb, initial, hits, save, close, labels=None):
        super().__init__(parent)
        self.title("奖励干员  /  备战区校正")
        self.configure(bg="#f4f7fb")
        self.resizable(False, False)
        self.close, self.save = close, save
        self.initial = list(map(tuple, initial))
        self.boxes = self.initial.copy()
        self.hits = hits
        self.labels = labels or {}
        self.active, self.drag, self.history = 0, None, []
        self.scale = min(1.05, (self.winfo_screenwidth()-90)/1920)
        w,h = round(1920*self.scale),round(394*self.scale)
        shot = cv2.resize(rgb, (1920,1080), interpolation=cv2.INTER_AREA)[440:834]
        self.photo = ImageTk.PhotoImage(Image.fromarray(shot).resize((w,h),Image.Resampling.LANCZOS),master=self)
        title = ("手动校正" if hits is None else
                 f"YOLO 识别到 {len(hits)} 名干员" if hits else "YOLO 未检出干员，请检查画面并手动修正")
        if hits is not None:
            title=f"备战十格   ·   YOLO 检出 {len(hits)} 格   ·   正面库匹配 {len(self.labels)} 格"
        tk.Label(self, text=title, font=("Microsoft YaHei UI",14,"bold"),
                 fg="#15233e", bg="#f4f7fb").pack(anchor="w",padx=18,pady=(14,4))
        guide = ("绿框为检测到的干员，蓝框为推算格位。" if hits is not None else "蓝框为当前格位。")
        tk.Label(self, text=guide+"每格从左上等阶标上方框到脚底，十字为出售点击点。",
                 fg="#40536b",bg="#f4f7fb",font=("Microsoft YaHei UI",10)).pack(anchor="w",padx=18,pady=(0,12))
        self.canvas = tk.Canvas(self,width=w,height=h,highlightthickness=0,cursor="crosshair")
        self.canvas.pack()
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        self.canvas.bind("<Button-1>",self.press)
        self.canvas.bind("<B1-Motion>",self.motion)
        self.canvas.bind("<ButtonRelease-1>",self.release)
        self.canvas.bind("<Button-3>",self.remove)
        self.bind("<Escape>",lambda e: close())
        self.bind("<Control-z>",lambda e:self.undo())
        for key,dx,dy in [("Left",-1,0),("Right",1,0),("Up",0,-1),("Down",0,1)]:
            self.bind("<"+key+">",lambda e,a=dx,b=dy:self.nudge(a,b))
        self.protocol("WM_DELETE_WINDOW",close)
        self.status = tk.StringVar(self)
        tk.Label(self,textvariable=self.status,fg="#224778",bg="#f4f7fb",
                 font=("Microsoft YaHei UI",10)).pack(anchor="w",padx=18,pady=(12,4))
        row=tk.Frame(self,bg="#f4f7fb")
        row.pack(fill="x",padx=15,pady=(6,15))
        def button(label,command,side="left",primary=False):
            tk.Button(row,text=label,command=command,font=("Microsoft YaHei UI",10),
                      relief="flat",fg="white" if primary else "#15233e",
                      bg="#245be7" if primary else "#e1e9f4",padx=12,pady=6,
                      cursor="hand2").pack(side=side,padx=3)
        button("重画选中格",self.redraw)
        button("撤销",self.undo)
        button("还原本次",lambda:self.reset(self.initial))
        button("默认十格",lambda:self.reset(DEFAULT_BOXES))
        button("保存并应用",self.apply,"right",True)
        button("取消",close,"right")
        self.paint()
        self.update_idletasks()
        self.geometry(f"+{max(0,(self.winfo_screenwidth()-self.winfo_reqwidth())//2)}+"
                      f"{max(0,(self.winfo_screenheight()-self.winfo_reqheight())//2)}")
        self.grab_set()
        self.lift()
        self.focus_force()

    def point(self,event):
        return (max(0,min(1920,round(event.x/self.scale))),
                max(440,min(834,440+round(event.y/self.scale))))

    def paint(self):
        c,s=self.canvas,self.scale
        c.delete("mark")
        for i,box in enumerate(self.boxes):
            if not box: continue
            x,y,w,h=box
            l,t,r,b=x*s,(y-440)*s,(x+w)*s,(y-440+h)*s
            hit=(self.hits or {}).get(i)
            identified = self.labels.get(i) if box == self.initial[i] else None
            color="#40f4b0" if hit or identified else "#63c4ff"
            c.create_rectangle(l,t,r,b,outline=color,width=2,tags="mark")
            label=str(i+1) + (f"  {hit[2]:.0%}" if hit else "")
            c.create_rectangle(l,t-22,r,t,fill="#10223b",outline=color,tags="mark")
            c.create_text((l+r)/2,t-11,text=label,fill=color,font=("Segoe UI",9,"bold"),tags="mark")
            if identified:
                name=identified.split(' · ')[0]
                if len(name)>7: name=name[:6]+'…'
                c.create_rectangle(l,b,r,b+22,fill="#10223b",outline=color,tags="mark")
                c.create_text((l+r)/2,b+11,text=name,fill="white",font=("Microsoft YaHei UI",9),tags="mark")
            cx,cy=(l+r)/2,t+.56*(b-t)
            c.create_line(cx-6,cy,cx+6,cy,fill="#fff",width=2,tags="mark")
            c.create_line(cx,cy-6,cx,cy+6,fill="#fff",width=2,tags="mark")
            if i==self.active:
                for a in (l,r):
                    for d in (t,b):
                        c.create_rectangle(a-5,d-5,a+5,d+5,fill="#ffe482",outline="#19283a",tags="mark")
        tip=("拖动内部移动，拖动四角缩放，右键删除。也可用方向键微调。" if self.boxes[self.active]
             else "在截图中按住左键拖出矩形，补回这一格。")
        ident=self.labels.get(self.active,"") if self.boxes[self.active]==self.initial[self.active] else ""
        self.status.set(f"已选第 {self.active+1} 格    {ident}    {tip}    保存前请确认 10 格均已框好。")

    def nudge(self,dx,dy):
        if self.boxes[self.active]:
            x,y,w,h=self.boxes[self.active]
            self.history.append(self.boxes.copy())
            self.boxes[self.active]=(x+dx,y+dy,w,h)
            self.paint()

    def locate(self,x,y):
        for i,box in enumerate(self.boxes):
            if not box: continue
            l,t,w,h=box
            if l<=x<=l+w and t-22/self.scale<=y<=t+h:
                return i

    def press(self,event):
        x,y=self.point(event)
        mode=None
        if not self.boxes[self.active]:
            mode=("draw",x,y)
        else:
            l,t,w,h=self.boxes[self.active]
            for a in (l,l+w):
                for b in (t,t+h):
                    if max(abs(x-a),abs(y-b))<=10/self.scale:
                        mode=("draw",2*l+w-a,2*t+h-b)
            if mode is None:
                i=self.locate(x,y)
                if i is None: return
                self.active=i
                mode=("move",x,y)
        self.drag=(mode,self.boxes.copy())
        self.paint()

    def motion(self,event):
        if not self.drag: return
        (mode,a,b),old=self.drag
        x,y=self.point(event)
        if mode=="move":
            l,t,w,h=old[self.active]
            box=(max(0,min(1920-w,l+x-a)),max(440,min(834-h,t+y-b)),w,h)
        else:
            box=(min(a,x),min(b,y),abs(a-x),abs(b-y))
        self.boxes[self.active]=box
        self.paint()

    def release(self,event):
        if not self.drag: return
        _,old=self.drag
        box=self.boxes[self.active]
        if not box or min(box[2:])<12:
            self.boxes=old
        elif old!=self.boxes:
            self.history.append(old)
        self.drag=None
        self.paint()

    def remove(self,event):
        i=self.locate(*self.point(event))
        if i is not None and None not in self.boxes:
            self.active=i
            self.redraw()

    def redraw(self):
        if self.boxes[self.active]:
            self.history.append(self.boxes.copy())
            self.boxes[self.active]=None
            self.paint()

    def reset(self,boxes):
        self.history.append(self.boxes.copy())
        self.boxes=list(boxes)
        self.paint()

    def undo(self):
        if self.history:
            self.boxes=self.history.pop()
            if None in self.boxes: self.active=self.boxes.index(None)
            self.paint()

    def apply(self):
        try:
            if None in self.boxes: raise ValueError("缺少格位，请补框后保存。")
            validate_boxes(self.boxes)
            self.save(self.boxes)
        except (ValueError,OSError) as exc:
            messagebox.showwarning("暂时不能保存",str(exc),parent=self)
            return
        self.close()
