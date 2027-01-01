"""单击探测与原位退出。此模块从不拖动、不按 X、不点击销毁。"""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import coin_decision
import coin_feedback
import game_ui


@lru_cache(maxsize=1)
def _anchor():
    return cv2.imdecode(np.fromfile(str(Path(__file__).parent/'assets'/'coin_feedback'/'freeze.png'),np.uint8),0)


def freeze_match(rgb):
    h,w=rgb.shape[:2]
    if abs(w/max(h,1)-16/9)>.025 or h<360:
        return 0.,None
    def find(bounds,factor):
        l,t,r,b=bounds
        crop=rgb[round(t*h/1080):round(b*h/1080),round(l*w/1920):round(r*w/1920)]
        region=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(r-l,b-t))
        ref=_anchor()
        if factor!=1.:
            ref=cv2.resize(ref,None,fx=factor,fy=factor)
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(region,ref,cv2.TM_CCOEFF_NORMED))
        return score,(round((l+x)*w/1920),round((t+y)*h/1080),
                      round((l+x+ref.shape[1])*w/1920),round((t+y+ref.shape[0])*h/1080))
    original=find((1495,690,1708,764),1.)
    # During a 90 -> 100 transition, the last confirmed card spacing is still 90.
    # Check the independent freeze template before deciding the shop disappeared.
    if original[0]>=.78 or game_ui.active.get() is None:
        return original
    # This control may move without changing size. Check its own template,
    # independently of card spacing. Never accept a card row as proof of a shop.
    return max(original,find((1400,615,1740,780),1.),
               find((1400,615,1740,780),100/90),key=lambda hit:hit[0])


def shop_visible(rgb):
    return freeze_match(rgb)[0]>=.78


@lru_cache(maxsize=1)
def _skill():
    return cv2.imdecode(np.fromfile(str(Path(__file__).parent/'assets'/'coin_feedback'/'skill.png'),np.uint8),0)


def detail_visible(rgb):
    h,w=rgb.shape[:2]
    patch=rgb[round(520*h/1080):round(594*h/1080),round(60*w/1920):round(160*w/1920)]
    panel=cv2.resize(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),(100,74))
    return cv2.minMaxLoc(cv2.matchTemplate(panel,_skill(),cv2.TM_CCOEFF_NORMED))[1] >= .78


def _shop(rgb):
    h,w=rgb.shape[:2]
    return cv2.resize(rgb[round(.81*h):round(.96*h),round(.2*w):round(.84*w)],(220,36),
                      interpolation=cv2.INTER_AREA)


def unchanged(rgb,base):
    delta=cv2.absdiff(_shop(rgb),base)
    return shop_visible(rgb) and np.mean(delta>35)<.09


def _operator_detail(rgb):
    # A unit's attack range can fade in before either its skill or the
    # disappearance of the freeze button. Share the shop's existing marker.
    from shop_recovery import _range_label
    return detail_visible(rgb) or _range_label(rgb)


def _clear(rgb):
    return not any(coin_feedback.interaction(rgb)) and not _operator_detail(rgb)


def _exposed_floor(strip, slot):
    """Positive evidence for a silent click. Never infer empty from a timeout."""
    patch=coin_decision._patch(strip,slot)
    if patch is None:
        return None
    # Heads often cover the lower half and a badge covers the left side.
    # The upper middle still contains the coin's embossed rim if occupied.
    top=patch[3:20,18:43]
    gray=cv2.cvtColor(top,cv2.COLOR_RGB2GRAY)
    if (gray.min()<110 or gray.max()>=242
            or np.count_nonzero(patch[14:30,20:40,0]>230)>24):
        return None
    # A small vertical calibration error can put bare stone above a coin.
    # Require the centre below the rim to be clear of gold and sharp relief.
    hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
    mid=hsv[14:34,18:42]
    warm=cv2.inRange(mid,(8,85,96),(36,255,255))
    if cv2.countNonZero(warm)>.35*warm.size or mid[:,:,2].std()>18:
        return None
    # Also veto a solid gold patch further off centre. Ignore the padding
    # introduced by the box filter at the edges of the search area.
    gold=cv2.inRange(hsv[12:47,6:54],(8,95,96),(36,255,255))
    if cv2.blur(gold,(16,16))[8:-7,8:-7].max()>.80*255:
        return None
    # A fading coin can have the mean colour of the pale floor but retains
    # fine relief. Check local texture so a stone seam alone won't veto it.
    z=gray.astype(np.float32)
    flat=cv2.blur(z*z,(5,5))-cv2.blur(z,(5,5))**2 < 9
    r,g,b=cv2.split(top.astype(np.int16))
    neutral=(np.abs(r-g)<=3)&(np.abs(g-b)<=3)
    stone=(gray>144)&(gray<218)&((r-g>=6)|neutral)&(r-g<=23)&(g-b>=-3)&(g-b<=30)
    return top if np.mean(stone&flat)>=.30 else None


class Probe:
    def __init__(self,backend,cfg,stop,log,*,stop_at_corner=None):
        self.backend=backend
        self.title=cfg.target_window
        self.stop=stop
        self.stop_at_corner=stop_at_corner
        self.log=log
        self._tested=set()
        self.origin=backend.client_origin(self.title)
        self.size=backend.client_size(self.title)
        self.guard()
        x,y,w,h=cfg.coin_region_tuple()
        if cfg.relative_to_window:
            x+=self.origin[0]
            y+=self.origin[1]
        self.box=x,y,w,h
        sx,sy=self.size[0]/1920,self.size[1]/1080
        if (abs((x-self.origin[0]+w/2)/sx-1079)>34 or abs((y-self.origin[1]+h/2)/sy-607)>31
                or not 530<=w/sx<=635 or not 75<=h/sy<=185):
            raise RuntimeError("逐格检测需要完整五格装备区，请重新校准。")
        rgb=self.frame()
        if not shop_visible(rgb) or not _clear(rgb):
            raise RuntimeError("请先回到正常商店，确认冻结按钮可见。未单击装备。")
        self.base=_shop(rgb)

    def guard(self):
        if self.stop.is_set() or (self.stop_at_corner and self.stop_at_corner()):
            raise InterruptedError("已停止装备核验。")
        b=self.backend
        if not self.origin or not self.size or b.client_origin(self.title)!=self.origin or b.client_size(self.title)!=self.size or not b.is_foreground(self.title):
            raise RuntimeError("装备核验期间窗口变化或失焦，已取消。")

    def frame(self):
        self.guard()
        rgb=self.backend.grab((*self.origin,*self.size))
        self.guard()
        if (not isinstance(rgb,np.ndarray) or rgb.shape!=(*self.size[::-1],3)
                or rgb.dtype!=np.uint8):
            raise RuntimeError("装备核验截图不完整，已取消操作。")
        return rgb

    def wait(self,seconds):
        if self.stop.wait(seconds):
            raise InterruptedError("已停止装备核验。")

    def ready(self):
        n=0
        for i in range(16):
            rgb=self.frame()
            n=n+1 if unchanged(rgb,self.base) and _clear(rgb) else 0
            if n>=2:
                self.guard()
                return rgb
            if i<15:
                self.wait(.04 if n else .07)
        raise RuntimeError("未确认回到原商店，已停止后续装备与出售操作。")

    def test(self,slot,point=None):
        if slot not in range(5):
            raise ValueError('装备格索引无效')
        if slot in self._tested:
            raise RuntimeError(f'本轮已单击过第 {slot+1} 格，未重复核验。')
        x,y,w,h=self.box
        cx=round(x+w*(slot+.5)/5)
        cy=round(y+h/2-w*.015)
        if point is not None:
            px,py=point[:2]
            if abs(px-cx)<w*.055 and abs(py-cy)<h*.28:
                cx,cy=int(px),int(py)
        before=self.frame()
        if not unchanged(before,self.base) or not _clear(before):
            raise RuntimeError("装备点击前商店状态已变化。")
        self.guard()
        # If the backend raises after issuing the click, do not retry it.
        self._tested.add(slot)
        self.backend.click(cx,cy)
        confirmed=0
        panel=False
        saw_coin=False
        prior_floor=None
        clear_empty=False
        # Try two early frames, then keep the original 140–580 ms window
        # for slow animations. Never treat an early blank frame as an empty slot.
        delays=(.06,.04,.04)+(.055,)*8
        for index,delay in enumerate(delays):
            self.wait(delay)
            rgb=self.frame()
            trash,destroy,coin=coin_feedback.interaction(rgb)
            if trash:
                raise RuntimeError("单击后出现拖动界面，已取消操作。")
            if _operator_detail(rgb):
                raise RuntimeError("单击装备后出现干员详情，未确认该格，已停止。")
            panel=panel or destroy or coin
            saw_coin=saw_coin or coin
            confirmed=confirmed+1 if destroy and coin else 0
            if confirmed>=2 and not shop_visible(rgb):
                break
            if not panel and index>=len(delays)-2:
                # Use the last two existing full captures. An unresponsive
                # covered slot must not authorize the next click or a sale.
                left,top=x-self.origin[0],y-self.origin[1]
                floor=None
                if unchanged(rgb,self.base):
                    floor=_exposed_floor(rgb[top:top+h,left:left+w],slot)
                clear_empty=(floor is not None and prior_floor is not None
                             and cv2.absdiff(prior_floor,floor).mean()<4)
                prior_floor=floor
        if not unchanged(rgb,self.base):
            # The blank floor below the unit row, away from shop, sell and destroy controls.
            if shop_visible(rgb) or not (destroy or coin):
                raise RuntimeError("装备选择画面不明确，已停止。")
            self.guard()
            self.backend.click(self.origin[0]+round(self.size[0]*.79),
                               self.origin[1]+round(self.size[1]*.87))
            self.wait(.05)
            self.ready()
        elif panel:
            raise RuntimeError("装备界面与商店状态冲突，已停止。")
        elif not clear_empty:
            raise RuntimeError(f"第 {slot+1} 格单击无响应且未确认空格，已停止，未清仓。")
        if confirmed<2 and saw_coin:
            raise RuntimeError("未同时确认盟约之币名称与单击销毁标志，已停止。")
        self.guard()
        self.log(f"装备第 {slot+1} 格 · " + ("单击确认盟约之币" if confirmed>=2 else "未确认金币，跳过"))
        return (cx,cy,1.) if confirmed>=2 else None
