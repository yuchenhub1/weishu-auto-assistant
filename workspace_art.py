"""Small application chrome, drawn at the host DPI. No screen capture or external assets."""
from functools import lru_cache
from PIL import Image,ImageDraw
import math
import tkinter as tk
from PIL import ImageTk


@lru_cache(maxsize=8)
def corners(back,face,r):
    n=r*4
    im=Image.new('RGB',(2*n,2*n),back)
    ImageDraw.Draw(im).rounded_rectangle((0,0,n*2-1,n*2-1),n,fill=face)
    im=im.resize((2*r,2*r),Image.Resampling.LANCZOS)
    return tuple(im.crop((i*r,j*r,i*r+r,j*r+r)) for i,j in [(0,0),(1,0),(1,1),(0,1)])


def soften(widget,r):
    """Corner insets stay small at any font size. Preserve native keyboard behavior."""
    def update(_=None):
        if not widget._corners:return
        back=widget.master['bg']
        face=widget['bg']
        if (back,face)==widget._colors:return
        widget._colors=back,face
        for j,(w,bmp) in enumerate(zip(widget._corners,corners(back,face,r))):
            if face=='#102b40' and j in (1,2):bmp=corners(back,'#112f44',r)[j]
            w.img=ImageTk.PhotoImage(bmp,master=w)
            w.configure(image=w.img)
            w.lift()
    widget._colors=None
    widget._corners=[]
    def attach(_=None):
        if widget._corners:return
        for where,x,y in [('nw',0,0),('ne',1,0),('se',1,1),('sw',0,1)]:
            lab=tk.Label(widget,bd=0,highlightthickness=0,padx=0,pady=0,bg=widget['bg'])
            lab.place(relx=x,rely=y,anchor=where,bordermode='outside')
            if isinstance(widget,tk.Button):lab.bind('<Button-1>',lambda e:widget.invoke())
            widget._corners.append(lab)
        update()
    widget._round=update
    if widget.winfo_ismapped():attach()
    else:widget.bind('<Map>',attach,add='+')
    return widget


@lru_cache(maxsize=4)
def art(w,h):
    # A layered isometric six-card view with a scan line.
    scale=2 if w<1000 else 1
    W,H=w*scale,h*scale
    im=Image.new('RGB',(W,H),'#102b40')
    d=ImageDraw.Draw(im)
    for i in range(W):
        x=i/W
        ease=math.sin(x*math.pi*.76)**2
        d.line((i,0,i,H),fill=(16+int(2*ease),43+int(36*ease),64+int(28*ease)))
    s=min(W/410,H/228)
    ox=(W-410*s)*.55
    oy=(H-228*s)*.5
    def xy(x,y):return (int(x*s+ox),int(y*s+oy))
    def lw(k):return max(1,int(s*k))
    def line(points,color,width=1):d.line([xy(*p) for p in points],fill=color,width=lw(width),joint='curve')
    def poly(points,color,edge=None,width=1):
        d.polygon([xy(*p) for p in points],fill=color)
        if edge:line(points+[points[0]],edge,width)
    for i in range(-8,13):
        x=264+i*24
        line([(x-200,244),(x+296,-4)],'#1c5363',.5)
        line([(x+200,244),(x-296,-4)],'#1c5363',.5)
    for i in range(65):
        x=int(W*i/184)
        k=i/64
        d.line((x,0,x,H),fill=(16+int(k*1.4),43+int(k*20),64+int(k*16)),width=max(1,W//184+1))
    for x,y in [(124,34),(356,141),(151,175),(95,77),(328,38),(385,75),(320,191)]:
        line([(x-3,y),(x+3,y)],'#58cbb9')
        line([(x,y-3),(x,y+3)],'#58cbb9')
    def pos(u,v,z):return 224+u-v,91+u*.49+v*.49-z
    def rect(x,y,w,h,z,fill,edge=None,r=1):
        pts=[pos(u,v,z) for u,v in [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]]
        poly(pts,fill,edge,r)
    for z,fc,edge in [(-38,'#123e52','#368599'),(-30,'#1b5364','#337d8d'),(-22,'#0b3047','#459ca9'),(-10,'#123448','#71ddd0')]:
        rect(-85,-62,170,124,z,fc,edge,1.4)
    for i in range(10):
        rect(-75+i*15,-49,11,16,-8,'#195568','#359598',.8)
        if i in (0,1,2,5,7,8):rect(-75+i*15,-49,11,16,-5,'#55cfc5','#9ef2de',.9)
    for i in range(6):
        x=-76+i*26
        z=11 if i==3 else -3
        rect(x,-11,22,58,-7,'#0a1f34','#1e5a72')
        rect(x,-11,22,58,z,'#53d6b2' if i==3 else '#23687b','#b6fff1' if i==3 else '#52b0bc',1.1)
        rect(x+3,-7,16,29,z,'#e2fff1' if i==3 else '#66a6b4')
        rect(x+3,27,14,3,z,'#0d5261' if i==3 else '#afebdc')
        rect(x+3,34,9,3,z,'#0d5261' if i==3 else '#72bcb6')
    for h2 in [-10,33]:
        for x,y in [(-91,-68),(91,-68),(-91,68),(91,68)]:
            if h2>0:
                line([pos(x*.78,y,h2),pos(x,y,h2),pos(x,y*.75,h2)],'#98ffdf',1.7)
    for j in range(24):
        col=tuple(int(a+(b-a)*j/24) for a,b in zip((34,115,122),(79,211,175)))
        line([pos(-88,-2,28-j),pos(88,-2,28-j)],col,1.1)
    line([pos(-88,-2,4),pos(88,-2,4)],'#ccffde',2)
    return im.resize((w,h),Image.Resampling.LANCZOS)

