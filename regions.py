"""Five-region calibration. All returned rectangles use client pixels and exclusive right/bottom."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
import game_ui

NAMES = ("检测区域", "备战区域", "装备槽区域", "刷新区", "资金数字")
COLORS = ("#45ddff", "#68f2af", "#ffbd55", "#ff8298", "#c5a1ff")
# Rectangles transferred from the marked game client, not the desktop screenshot.
REFERENCE = ((362,800,1674,1079), (273,589,1503,781), (786,542,1372,669),
             (1704,694,1898,756), (1788,808,1832,834))
ANCHORS = ((1312,279),(1230,192),(586,127),(199,86),(30,23))


def scale_rect(rect, width, height):
    return tuple(round(x*k) for x,k in zip(rect,(width/1920,height/1080)*2))


_net_lock = Lock()


@lru_cache(maxsize=4)
def _network(path, mtime_ns, size):
    return cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))


def onnx_forward(model, image):
    """Reuse the startup models. A Net's input and output buffers are mutable."""
    path=Path(model).absolute()
    stat=path.stat()
    blob=cv2.dnn.blobFromImage(image,1/255.,swapRB=True)
    with _net_lock:
        net=_network(path,stat.st_mtime_ns,stat.st_size)
        net.setInput(blob)
        return net.forward().copy()


def _reference_frame(rgb):
    if rgb.shape[:2]==(1080,1920):
        return rgb
    return cv2.resize(rgb,(1920,1080),interpolation=cv2.INTER_AREA)


def predict(rgb, model):
    frame=_reference_frame(rgb)
    image=cv2.resize(frame[440:],(384,128),interpolation=cv2.INTER_AREA)
    pred=onnx_forward(model,image).reshape(5,5,8,24)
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
    found=_digit_components(mask,l,t,scale,cx,cy)
    if found or cv2.countNonZero(mask)<.18*mask.size:
        return found
    # 收入动画会把金色数字和发光背景连成一片。仅在仍有金色底时复核亮字。
    for low,high in (((10,0,210),(42,255,255)),((0,0,195),(179,143,255))):
        found=_digit_components(cv2.inRange(hsv,low,high),l,t,scale,cx,cy)
        if found: return found


def _digit_components(mask,l,t,scale,cx,cy):
    candidates=[]
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask,8)[2][1:]:
        # 缩放抗锯齿可能让两位数字粘连，允许其作为整体定位，排除偏左的图标。
        width_ok=(4*scale<=w<=18*scale or
                  (18*scale<w<=38*scale and abs(l+x+w/2-cx)<8*scale))
        if (16*scale<=h<=24*scale and width_ok
                and area>=42*scale*scale and abs(t+y+h/2-cy)<4*scale
                and 0<y and y+h<mask.shape[0]):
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


def validate_money_width(bbox, follow, calibration_size=()):
    """Reject a clipped units digit before it can drive a strategy switch."""
    _, _, width, height = money_capture_box(bbox, follow)
    minimum = height
    if isinstance(calibration_size, (list, tuple)) and len(calibration_size) == 2:
        minimum = max(minimum, round(40 * calibration_size[0] / 1920))
    if width < minimum:
        raise ValueError(f"资金框太窄，当前取图宽 {width} 像素，至少需要 {minimum} 像素。"
                         "请为两位金色数字留足宽度，避开菱形图标和边框。")


def money_chip(grab,bbox,follow=True):
    rgb=grab(money_capture_box(bbox,follow))
    if rgb is None or not rgb.size or rgb.max()<95:
        return None
    return rgb


def locate_button(rgb, box):
    h,w=rgb.shape[:2]
    l,t,r,b=scale_rect(box,w,h)
    x,y=max(0,l-round(w*.032)),max(0,t-round(h*.05))
    crop=rgb[y:b+round(h*.05),x:r+round(w*.032)]
    if not crop.size: return None
    mask=cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV),(12,162,180),(37,255,255))
    # FREE 标签和鼠标会隔断黄色底。闭运算只用来找边界，面积仍查原始像素，
    # 左右两端都须有黄色实底，排除蓝色冻结键、灰色禁用键和悬浮的小徽标。
    kernel=np.ones((2*round(3*h/1080)+1,2*round(14*w/1920)+1),np.uint8)
    joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,
                            borderType=cv2.BORDER_CONSTANT,borderValue=0)
    for left,top,bw,bh,_ in cv2.connectedComponentsWithStats(joined,8)[2][1:]:
        if not (.089*w<bw<.120*w and .045*h<bh<.082*h and 2.35<bw/bh<3.75):
            continue
        cx,cy=x+left+bw/2,y+top+bh/2
        if (cx<.88*w or abs(cx-(l+r)/2)>.03*w or abs(cy-(t+b)/2)>.045*h):
            continue
        area=mask[top:top+bh,left:left+bw]
        end=max(1,bw//10)
        if (cv2.countNonZero(area)>.31*bw*bh
                and min(cv2.countNonZero(area[:,:end]),cv2.countNonZero(area[:,-end:]))>.32*end*bh):
            return tuple(map(int,(x+left,y+top,x+left+bw,y+top+bh)))


def card_edges(rgb, dx, dy):
    # The first and last card frames have a long, straight vertical contrast edge.
    # Require both ends to agree with the six-card width, not just one bright line.
    img=_reference_frame(rgb)
    band=img[max(0,847+dy):min(1080,1030+dy)]
    edges=[]
    for base in (363,1665):
        pos=base+dx
        strip=band[:,pos-9:pos+10]
        delta=cv2.absdiff(strip[:,1:],strip[:,:-1])
        change=np.mean(np.max(delta,axis=2)>24,axis=0)
        idx=int(np.argmax(change))
        if change[idx]<.50: return None
        edges.append(pos-8+idx)
    if abs(edges[1]-edges[0]-1302)>7: return None
    return tuple(edges)


def _money_from_prediction(rgb, prediction, button):
    """Check the two HUD baselines independently of the refresh button size."""
    h,w=rgb.shape[:2]
    l,t,r,b=prediction
    cx,cy=(l+r)/2,(t+b)/2
    anchors=[(1920-110*k,1080-259*k,k) for k in (1.,100/90)]
    if button:
        l,t,r,b=button
        k=100/90 if (r-l)*1920/w>205 else 1.
        x,y=(l+r)*960/w+9*k,(t+b)*540/h+94*k
        if all(abs(x-u)>2 or abs(y-v)>2 for u,v,_ in anchors):
            anchors.append((x,y,k))
    # The network sometimes stays on the previous baseline when only one HUD
    # element moves. Require a nearby prediction and actual glyphs in either case.
    if not any(abs(cx-x)<20 and abs(cy-y)<16 for x,y,_ in anchors):
        return None
    for x,y,k in sorted(anchors,key=lambda p:abs(cx-p[0])+abs(cy-p[1])):
        if abs(cx-x)<20 and abs(cy-y)<30:
            digits=money_region(rgb,k*w/1920,x*w/1920,y*h/1080)
            if digits:
                return digits


def _board_offset(guesses, button, w, h):
    """Retain a common translation only when two board detections corroborate it."""
    if not button:
        return 0,0
    l,t,r,b=button
    k=100/90 if (r-l)*1920/w>205 else 1.
    shift=(round((l+r)*960/w-(1920-119*k)),round((t+b)*540/h-(1080-353*k)))
    result=[0,0]
    for axis,delta in enumerate(shift):
        if abs(delta)<=2:
            continue
        votes=0
        for i in range(3):
            if i not in guesses:
                continue
            pred=guesses[i][0]
            offset=sum(pred[j]-REFERENCE[i][j] for j in (axis,axis+2))/2
            if abs(offset-delta)<min(14,abs(offset)):
                votes+=1
        if votes>=2:
            result[axis]=delta
    return tuple(result)


def _bench_from_slots(frame, model):
    """Recover board geometry from independent, well-spaced operator detections."""
    import bench_editor
    from reward_bench import DEFAULT_BOXES
    path=Path(model).with_name('bench_yolo.onnx')
    if not path.is_file():
        return None
    _,hits=bench_editor.detect(frame,path)
    offsets=[]
    for i,(cx,cy,score) in hits.items():
        if score>=.85:
            x,y,w,h=DEFAULT_BOXES[i]
            offsets.append((i,cx-(x+w/2),cy-(y+h/2)))
    # Do not infer a full row from adjacent detections or conflicting anchors.
    if len(offsets)<3:
        return None
    slots,dxs,dys=zip(*offsets)
    if (max(slots)-min(slots)<3 or max(dxs)-min(dxs)>12
            or max(dys)-min(dys)>12):
        return None
    dx,dy=round(float(np.median(dxs))),round(float(np.median(dys)))
    if abs(dx)>20 or abs(dy)>16:
        return None
    dx=0 if abs(dx)<=3 else dx
    dy=0 if abs(dy)<=3 else dy
    l,t,r,b=REFERENCE[1]
    return l+dx,t+dy,r+dx,b+dy


def _check_short_rows(frame, model, w, h, rects, scores, equipment_prediction, backup):
    """Cross-check only narrow rows and absent benches on an identified shop."""
    def short(i):
        l,t,r,b=rects[i]
        ratio=(r-l)*1920/(w*ANCHORS[i][0])
        return .9<ratio<.975

    bench_missing=rects[1] is None
    check_bench=bench_missing or short(1)
    check_gear=equipment_prediction is not None and short(2)
    if not check_bench and not check_gear:
        return
    bench=_bench_from_slots(frame,model)
    if not bench:
        return
    if check_bench:
        replacement=scale_rect(bench,w,h)
        if bench_missing or all(abs(a-b)<=limit for a,b,limit in zip(
                rects[1],replacement,(.04*w,.015*h,.04*w,.015*h))):
            rects[1]=replacement
            scores[1]=None  # corroborated slot geometry, no region score
    if not check_gear:
        return
    if backup is None:
        path=Path(model).with_name('regions_base.onnx')
        if not path.is_file():
            return
        backup=predict(frame,path)
    if 2 not in backup:
        return
    # Board offsets come from the slot detector, never the displaced refresh
    # button. Both equipment predictions must support the same five-slot area.
    shift=(bench[0]-REFERENCE[1][0],bench[1]-REFERENCE[1][1])
    expected=tuple(v+d for v,d in zip(REFERENCE[2],shift*2))
    primary=equipment_prediction[0]
    second,confidence=backup[2]
    if (all(abs(a-b)<23 for a,b in zip(second,expected)) and
            all(abs(a-b)<limit for a,b,limit in zip(primary,expected,(35,23,35,23)))):
        rects[2]=scale_rect(expected,w,h)
        scores[2]=confidence


def detect(rgb, model, evidence=None, *, diagnostic=None):
    frame=_reference_frame(rgb)
    guesses=predict(frame,model)
    if diagnostic is not None:
        # Save the primary candidate before the fallback fills in missing boxes.
        diagnostic.update(reference=frame,refresh=guesses.get(3))
    # 提示横幅覆盖商店上沿时，增强模型可能漏检。旧网络只补缺失的类别，
    # 两个模型都必须满足同样的几何和置信度要求，再交给下方的像素检查。
    fallback=Path(model).with_name("regions_base.onnx")
    primary_equipment=guesses.get(2)
    backup=None
    if len(guesses)<len(NAMES) and Path(model).name=="regions_yolo.onnx" and fallback.is_file():
        backup=predict(frame,fallback)
        for i,pair in backup.items():
            guesses.setdefault(i,pair)
    h,w=rgb.shape[:2]
    rects=[None]*5
    scores=[None]*5
    if 3 in guesses:
        rects[3]=locate_button(rgb,guesses[3][0])
    # The HUD can move independently of the board. In particular, never shift
    # equipment or bench coordinates just because the refresh control moved.
    dx,dy=_board_offset(guesses,rects[3],w,h)
    sides=card_edges(frame,dx,dy) if 0 in guesses else None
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
            rects[i]=_money_from_prediction(rgb,prediction,rects[3])
        if rects[i]: scores[i]=score
    if guesses:
        ev=evidence if evidence is not None else game_ui.detect(rgb)
        # 只有间距清晰且其他 HUD 区有模型证据时才补商店。没有模型分时保留 None。
        if ev.percent and (rects[0] or (rects[3] and rects[4])):
            if ev.percent==100 or not rects[0]:
                rects[0]=(max(0,ev.left),h-round(280*ev.pitch/218.6),
                          min(w,round(ev.left+6*ev.pitch)),h)
        if (ev.percent in (90,100) and all(rects[j] for j in (0,2,3,4))
                and Path(model).name=='regions_yolo.onnx'):
            _check_short_rows(frame,model,w,h,rects,scores,primary_equipment,backup)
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
    # Five-region calibration enables digit following. Its complete OCR crop
    # includes vertical padding and may expand a narrow box horizontally.
    x,y,w,h=money_capture_box((l,t,r-l,b-t),True)
    if x<0 or y<0 or x+w>width or y+h>height:
        raise ValueError("资金框加上数字识别留白后超出客户区，请向内移动。")
