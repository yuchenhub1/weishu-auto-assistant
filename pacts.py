"""Only acquisition bonuses from the chosen roster. Never infer stacks from purchases."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import stack_cards

NAMES=tuple(dict.fromkeys(n for gains in stack_cards.PACT_GAINS.values() for n in gains))
DATA=Path(__file__).parent/'assets'/'pacts.npz'

def glyph(mask):
    x,y,w,h=cv2.boundingRect(mask)
    if not w or not h:
        return np.zeros(24*16,np.float32)
    f=cv2.resize(mask[y:y+h,x:x+w].astype(np.float32),(16,24),interpolation=cv2.INTER_AREA)
    return ((f-f.mean())/(f.std()+1e-6)).ravel()

@lru_cache(maxsize=1)
def references():
    with np.load(DATA,allow_pickle=False) as z:
        return dict(z)

def _number(patch,threshold):
    if patch.shape!=(22,56,3):
        return None
    ref=references()
    binary=(patch.min(2)>threshold).astype(np.uint8)
    parts=sorted(tuple(map(int,r)) for r in cv2.connectedComponentsWithStats(binary)[2][1:] if r[4]>=8)
    if not 1<=len(parts)<=3:
        return None
    if abs(parts[0][0]+parts[-1][0]+parts[-1][2]-56)>7:
        return None
    out=''
    for x,y,w,h,a in parts:
        if not 12<=h<=18 or not 3<=w<=14 or abs(y+h/2-11)>3:
            return None
        z=glyph(binary[y:y+h,x:x+w])
        scores=(ref['digits']@z/z.size).reshape(10,-1).max(1)
        d=int(scores.argmax())
        if scores[d]<.68 or scores[d]-np.partition(scores,-2)[-2]<.06:
            return None
        if (d==1)!=(w/h<.48):
            return None
        out+=str(d)
    return int(out) if len(out)==1 or out[0]!='0' else None

def number(patch):
    values=[_number(patch,t) for t in (120,140,162)]
    known=[v for v in values if v is not None]
    return known[0] if len(known)>=2 and len(set(known))==1 else None

def _soft(a):
    return cv2.GaussianBlur(a.astype(np.float32),(5,5),1.05)

def read(strip):
    """Native client strip corresponding to y=70..190 in 1080p."""
    ref=references()
    rgb=cv2.resize(strip,(1920,120))
    mask=(rgb[78:114].min(2)>155).astype(np.uint8)
    soft=_soft(rgb[78:114].min(2)>135)
    detected=[]
    for name in NAMES:
        for key in (name,'font_'+name):
            if key not in ref:continue
            tpl=ref[key]
            if key==name:
                scores=cv2.matchTemplate(mask,tpl,cv2.TM_CCOEFF_NORMED)
            else:
                scores=cv2.matchTemplate(soft,_soft(tpl),cv2.TM_CCOEFF_NORMED)
            _,score,_,(l,t)=cv2.minMaxLoc(scores)
            if score<(.56 if key==name else .73):continue
            if key==name:score+=.35
            x=l+tpl.shape[1]//2
            y=t+78+tpl.shape[0]//2-22
            if not 48<=x<1872:continue
            # Verify the cyan pact disc above the text.
            disc=rgb[y-47:y-9,x-30:x+30]
            if np.mean((disc[:,:,0]<100)&(disc[:,:,1]>150)&(disc[:,:,2]>110))<.28:continue
            value=number(rgb[y-11:y+11,x-28:x+28])
            if value is not None:detected.append((score,x,name,value))
    result={}
    for score,x,name,value in sorted(detected,reverse=True):
        if any(abs(x-u)<65 and other!=name and sc>=score-.09 for sc,u,other,_ in detected):
            continue
        result.setdefault(name,value)
    return result

class Progress:
    def __init__(self,targets):
        self.targets=dict(targets)
        self.values={}
        self.pending={}
        self.missing=0

    def observe(self,readings):
        for name,goal in self.targets.items():
            value=readings.get(name)
            if value is not None and self.pending.get(name)==value:
                if value>=self.values.get(name,0):
                    self.values[name]=value
            self.pending[name]=value
        if any(self.values.get(k,-1)<goal and readings.get(k) is None for k,goal in self.targets.items()):
            self.missing+=1
        else:self.missing=0
        return all(self.values.get(k,-1)>=n for k,n in self.targets.items()) and bool(self.targets)

    def weight(self,name):
        if not self.targets:return 0
        return sum(k in self.targets and self.values.get(k,-1)<self.targets[k]
                   for k in stack_cards.PACT_GAINS.get(name,()))

def _fingerprint(strip):
    # Ignore changing stack counts, compare icon centres and labels.
    return cv2.resize(cv2.cvtColor(strip,cv2.COLOR_RGB2GRAY),(480,60))[10:30,145:333]

def scan(engine,cfg,layout,wanted):
    """Read a stationary pair at each stop, sweep both ways and retrace to the initial view."""
    import coin_probe,core
    result={}
    def guard():
        if not engine._reward_guard(cfg,layout): raise InterruptedError('盟约扫描已停止')
    def wait(t):
        if engine._stop_event.wait(t): raise InterruptedError('盟约扫描已停止')
    def take():
        guard()
        x,y=layout.point(0,70)
        _,b=layout.point(0,190)
        strip=engine.backend.grab((x,y,layout.size[0],b-y))
        guard()
        if strip.shape[:2]!=(b-y,layout.size[0]):
            raise RuntimeError('盟约条截图不完整，已停止扫描。')
        return cv2.resize(strip,(1920,120))
    def settled():
        a=take()
        for _ in range(6):
            wait(.09)
            b=take()
            if np.mean(cv2.absdiff(_fingerprint(a),_fingerprint(b))>28)<.06:
                previous=read(a)
                for name,val in read(b).items():
                    if previous.get(name)==val:
                        if name in result and result[name]!=val:
                            raise RuntimeError('盟约读数发生变化，请等待层数稳定。')
                        result[name]=val
                guard()
                return b
            a=b
        raise RuntimeError('盟约条仍在移动，暂停购买。')
    def same(a,b):
        return np.mean(cv2.absdiff(_fingerprint(a),_fingerprint(b))>32)<.08
    def drag(dx):
        guard()
        frame=engine.backend.grab((*layout.origin,*layout.size))
        guard()
        if frame.shape[:2]!=layout.size[::-1]:
            raise RuntimeError('盟约扫描时商店截图不完整，已停止拖动。')
        x,y,w,h=cfg.region_tuple()
        if (not coin_probe.shop_visible(frame) or coin_probe.detail_visible(frame)
                or core.reward_pending(frame[y:y+h,x:x+w])):
            raise RuntimeError('盟约扫描时商店状态变化，停止拖动。')
        bar=take()[20:60,610:1310]
        cyan=(bar[:,:,0]<100)&(bar[:,:,1]>150)&(bar[:,:,2]>110)
        if np.mean(cyan)<.10:
            raise RuntimeError('顶部未确认盟约条，未拖动。请检查画面或目标。')
        # Start over a verified cyan emblem, away from W and the top controls.
        xs=np.flatnonzero(cyan.sum(0)>=14)+610
        if not xs.size:raise RuntimeError('盟约条起点不明确，未拖动。')
        start=int(min(xs,key=lambda x:abs(x-(740 if dx>0 else 1180))))
        end=min(1300,max(620,start+dx))
        if abs(end-start)<60:raise RuntimeError('盟约条可拖动范围不足。')
        guard()
        engine.backend.drag(*layout.point(start,115),*layout.point(end,115),
                            hold_ms=90,steps=14,step_ms=14,settle_ms=65,release_hold_ms=70,
                            stop_event=engine._stop_event,target_window=cfg.target_window,
                            expected_client=(*layout.origin,*layout.size))
        guard()
        wait(.23)
        return settled()
    first=current=settled()
    if wanted<=result.keys():return result
    engine._log('扫描隐藏盟约，先向左拖动，再向右查找。')
    for direction in (-1,1):
        for _ in range(7):
            prev=current
            current=drag(direction*385)
            if same(prev,current) or wanted<=result.keys():break
        if wanted<=result.keys():break
    # Seek the original strip by correlating visible icons. Edge clamping may
    # shorten the final movement, so do not assume drag distance equals scroll.
    for _ in range(7):
        if same(current,first):break
        ref=_fingerprint(first)
        now=_fingerprint(current)
        _,score,_,(pos,_)=cv2.minMaxLoc(cv2.matchTemplate(now,ref[:,60:122],cv2.TM_CCOEFF_NORMED))
        dx=(60-pos)*4 if score>.82 else -direction*385
        if abs(dx)<60:break
        prev=current
        current=drag(max(-385,min(dx,385)))
        if same(prev,current):break
    if not same(current,first):
        engine._log('盟约层数已扫描，未能精确还原原来的滚动位置。')
    return result
