"""Five-region calibration. All returned rectangles use client pixels and exclusive right/bottom."""
from pathlib import Path
import cv2
import numpy as np

NAMES = ("检测区域", "备战区域", "装备槽区域", "刷新区", "资金数字")
COLORS = ("#45ddff", "#68f2af", "#ffbd55", "#ff8298", "#c5a1ff")
# Rectangles transferred from the marked game client, not the desktop screenshot.
REFERENCE = ((362,800,1674,1079), (273,589,1503,781), (786,542,1372,669),
             (1704,694,1898,756), (1788,808,1832,834))
ANCHORS = ((1312,279),(1230,192),(586,127),(199,86),(30,23))


def scale_rect(rect, width, height):
    return tuple(round(x*k) for x,k in zip(rect,(width/1920,height/1080)*2))


def predict(rgb, model):
    h,w=rgb.shape[:2]
    net=cv2.dnn.readNetFromONNX(np.fromfile(Path(model), np.uint8))
    frame=cv2.resize(rgb,(1920,1080),interpolation=cv2.INTER_AREA)
    image=cv2.resize(frame[440:],(384,128),interpolation=cv2.INTER_AREA)
    net.setInput(cv2.dnn.blobFromImage(image,1/255.,swapRB=True))
    pred=net.forward().reshape(5,5,8,24)
    guesses={}
    for i,grid in enumerate(pred):
        prob,dx,dy=1/(1+np.exp(-np.clip(grid[:3],-30,30)))
        y,x=np.unravel_index(prob.argmax(),prob.shape)
        score=float(prob[y,x])
        if score<.52: continue
        cx,cy=(x+float(dx[y,x]))*80,440+(y+float(dy[y,x]))*80
        bw,bh=np.exp(np.clip(grid[3:,y,x],-.3,.3))*ANCHORS[i]
        a,b,c,d=REFERENCE[i]
        if abs(cx-(a+c)/2)>65 or abs(cy-(b+d)/2)>45: continue
        guesses[i]=((cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2),score)
    return guesses


def digit_rect(rgb, scale, cx, cy):
    """Find a compact run of tall gold components, skipping the diamond and the pill border."""
    H,W=rgb.shape[:2]
    l,t=max(0,round(cx-49*scale)),max(0,round(cy-14*scale))
    r,b=min(W,round(cx+49*scale)),min(H,round(cy+14*scale))
    if r-l<5 or b-t<10: return None
    hsv=cv2.cvtColor(rgb[t:b,l:r],cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(12,85,137),(39,255,255))
    candidates=[]
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask,8)[2][1:]:
        # 缩放抗锯齿可能让两位数字粘连，允许其作为整体定位，排除偏左的图标。
        width_ok=(4*scale<=w<=18*scale or
                  (18*scale<w<=38*scale and abs(l+x+w/2-cx)<8*scale))
        if (16*scale<=h<=24*scale and width_ok
                and area>=42*scale*scale and abs(t+y+h/2-cy)<4*scale
                and 0<y and y+h<b-t):
            candidates.append((int(l+x),int(t+y),int(l+x+w),int(t+y+h)))
    groups=[]
    for box in sorted(candidates):
        if not groups or box[0]-groups[-1][-1][2]>8*scale:
            groups.append([])
        groups[-1].append(box)
    if not groups: return None
    group=min(groups,key=lambda g:abs((g[0][0]+g[-1][2])/2-cx))
    if len(group)>4 or abs((group[0][0]+group[-1][2])/2-cx)>12*scale:
        return None
    pad=max(1,round(scale))
    return (group[0][0]-pad,min(a[1] for a in group)-pad,
            group[-1][2]+pad,max(a[3] for a in group)+pad)


def money_region(rgb,scale,cx,cy):
    """用界面中心保留两位数的固定宽度。不要按当前一位数收窄标定框。"""
    digits=digit_rect(rgb,scale,cx,cy)
    if not digits: return None
    l,t,r,b=digits
    return (min(l,round(cx-22*scale)), min(t,round(cy-13*scale)),
            max(r,round(cx+22*scale)), max(b,round(cy+13*scale)))


def money_capture_box(bbox, follow=True):
    """Keep the whole label. A wide zero can be lost if we crop to one component."""
    x,y,w,h=bbox
    # Extend vertically by about two pixels at 1080p. Never widen a manual box.
    pad=max(1,round(h*.08))
    width=max(w,round(1.69*h)) if follow else w
    return (x-(width-w)//2,y-pad,width,h+2*pad)


def money_chip(grab,bbox,follow=True):
    rgb=grab(money_capture_box(bbox,follow))
    if rgb is None or not rgb.size or rgb.max()<95:
        return None
    return rgb


def locate_button(rgb, box):
    h,w=rgb.shape[:2]
    l,t,r,b=scale_rect(box,w,h)
    x,y=max(0,l-round(w*.022)),max(0,t-round(h*.04))
    crop=rgb[y:b+round(h*.04),x:r+round(w*.022)]
    if not crop.size: return None
    mask=cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV),(12,175,200),(37,255,255))
    for left,top,bw,bh,n in cv2.connectedComponentsWithStats(mask,8)[2][1:]:
        if .085*w<bw<.115*w and .042*h<bh<.085*h and n>.28*bw*bh:
            return tuple(map(int,(x+left,y+top,x+left+bw,y+top+bh)))


def card_edges(rgb, dx, dy):
    # The first and last card frames have a long, straight vertical contrast edge.
    # Require both ends to agree with the six-card width, not just one bright line.
    img=cv2.resize(rgb,(1920,1080),interpolation=cv2.INTER_AREA).astype(np.int16)
    band=img[max(0,847+dy):min(1080,1030+dy)]
    change=np.mean(np.max(np.abs(np.diff(band,axis=1)),axis=2)>24,axis=0)
    edges=[]
    for base in (363,1665):
        pos=base+dx
        idx=pos-9+int(np.argmax(change[pos-9:pos+9]))+1
        if change[idx-1]<.50: return None
        edges.append(idx)
    if abs(edges[1]-edges[0]-1302)>7: return None
    return tuple(edges)


def detect(rgb, model):
    guesses=predict(rgb,model)
    # 提示横幅覆盖商店上沿时，增强模型可能漏检。旧网络只补缺失的类别，
    # 两个模型都必须满足同样的几何和置信度要求，再交给下方的像素检查。
    fallback=Path(model).with_name("regions_base.onnx")
    if len(guesses)<len(NAMES) and Path(model).name=="regions_yolo.onnx" and fallback.is_file():
        for i,pair in predict(rgb,fallback).items():
            guesses.setdefault(i,pair)
    h,w=rgb.shape[:2]
    rects=[None]*5
    scores=[None]*5
    if 3 in guesses:
        rects[3]=locate_button(rgb,guesses[3][0])
    # Local button and digit edges refine the shared offset of the game HUD.
    dx=dy=0
    if rects[3]:
        l,t,r,b=rects[3]
        dx=round((l+r)*960/w-1801)
        dy=round((t+b)*540/h-725)
        if abs(dx)<=2: dx=0
        if abs(dy)<=2: dy=0
    sides=card_edges(rgb,dx,dy) if 0 in guesses else None
    for i,(prediction,score) in guesses.items():
        if i<3:
            # Anchor the four edges to the annotated UI when detection agrees within
            # its coarse grid tolerance. Keep the network coordinates for larger deviations.
            ref=REFERENCE[i]
            edges=[]
            for p,q,offset in zip(prediction,ref,(dx,dy,dx,dy)):
                edges.append(q+offset if abs(p-q-offset)<max(23,.025*ANCHORS[i][0]) else p)
            if i==0 and sides:
                left,right=sides
                edges[0]=min(left,362+dx)
                edges[2]=max(right+2,1674+dx)
            l,t,r,b=scale_rect(edges,w,h)
            rects[i]=(max(0,l),max(0,t),min(w,r),min(h,b))
        if i==4:
            a,b,c,d=prediction
            cx,cy=(a+c)/2,(b+d)/2
            # Search a narrow band around the predicted baseline, not the icon.
            if abs(cx-1810-dx)<20 and abs(cy-821-dy)<16:
                rects[i]=money_region(rgb,w/1920,(1810+dx)*w/1920,(821+dy)*h/1080)
        if rects[i]: scores[i]=score
    return rects,scores


def validate(rects,size):
    width,height=size
    for i,rect in enumerate(rects):
        if rect is None: raise ValueError(f"请补画「{NAMES[i]}」。")
        l,t,r,b=rect
        if not (0<=l<r<=width and 0<=t<b<=height and r-l>=4 and b-t>=4):
            raise ValueError(f"「{NAMES[i]}」超出客户区或太小。")
    l,t,r,b=rects[3]
    if not (.83*width<(l+r)/2<width and .53*height<(t+b)/2<.76*height):
        raise ValueError("刷新点偏离右下角按钮，请重新框选。")
    l,t,r,b=rects[4]
    if r-l<round(40*width/1920):
        raise ValueError("资金框太窄，请预留至少两位金色数字的宽度。")
    if r-l>width*.052 or b-t>height*.035:
        raise ValueError("资金数字框过大，请只框住数字，排除菱形图标和边框。")
