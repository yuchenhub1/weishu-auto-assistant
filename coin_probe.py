"""单击探测与原位退出。此模块从不拖动、不按 X、不点击销毁。"""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import coin_feedback


@lru_cache(maxsize=1)
def _anchor():
    return cv2.imdecode(np.fromfile(str(Path(__file__).parent/'assets'/'coin_feedback'/'freeze.png'),np.uint8),0)


def shop_visible(rgb):
    h,w=rgb.shape[:2]
    if abs(w/max(h,1)-16/9)>.025 or h<360:
        return False
    crop=rgb[round(690*h/1080):round(764*h/1080),round(1495*w/1920):round(1708*w/1920)]
    region=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(213,74))
    return cv2.minMaxLoc(cv2.matchTemplate(region,_anchor(),cv2.TM_CCOEFF_NORMED))[1] >= .78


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


class Probe:
    def __init__(self,backend,cfg,stop,log):
        self.backend=backend
        self.title=cfg.target_window
        self.stop=stop
        self.log=log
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
        if not shop_visible(rgb) or any(coin_feedback.check(rgb)) or coin_feedback.clicked(rgb)[0]:
            raise RuntimeError("请先回到正常商店，确认冻结按钮可见。未单击装备。")
        self.base=_shop(rgb)

    def guard(self):
        if self.stop.is_set():
            raise InterruptedError("已停止装备核验。")
        b=self.backend
        if not self.origin or not self.size or b.client_origin(self.title)!=self.origin or b.client_size(self.title)!=self.size or not b.is_foreground(self.title):
            raise RuntimeError("装备核验期间窗口变化或失焦，已取消。")

    def frame(self):
        self.guard()
        return self.backend.grab((*self.origin,*self.size))

    def wait(self,seconds):
        if self.stop.wait(seconds):
            raise InterruptedError("已停止装备核验。")

    def ready(self):
        n=0
        for i in range(16):
            rgb=self.frame()
            n=n+1 if unchanged(rgb,self.base) and not any(coin_feedback.check(rgb)) else 0
            if n>=2:
                return
            self.wait(.07)
        raise RuntimeError("未确认回到原商店，已停止后续装备与出售操作。")

    def test(self,slot,point=None):
        if slot not in range(5):
            raise ValueError('装备格索引无效')
        x,y,w,h=self.box
        cx=round(x+w*(slot+.5)/5)
        cy=round(y+h/2-w*.015)
        if point is not None:
            px,py=point[:2]
            if abs(px-cx)<w*.055 and abs(py-cy)<h*.28:
                cx,cy=int(px),int(py)
        before=self.frame()
        if not unchanged(before,self.base) or any(coin_feedback.check(before)) or coin_feedback.clicked(before)[0]:
            raise RuntimeError("装备点击前商店状态已变化。")
        self.guard()
        self.backend.click(cx,cy)
        self.wait(.14)
        confirmed=0
        panel=False
        saw_coin=False
        for _ in range(9):
            rgb=self.frame()
            trash,_=coin_feedback.check(rgb)
            if trash:
                raise RuntimeError("单击后出现拖动界面，已取消操作。")
            destroy,coin=coin_feedback.clicked(rgb)
            panel=panel or destroy or coin
            saw_coin=saw_coin or coin
            confirmed=confirmed+1 if destroy and coin else 0
            if confirmed>=2:
                break
            self.wait(.055)
        if not unchanged(rgb,self.base):
            # The blank floor below the unit row, away from shop, sell and destroy controls.
            if shop_visible(rgb) or not (destroy or coin or detail_visible(rgb)):
                raise RuntimeError("装备选择画面不明确，已停止。")
            self.guard()
            self.backend.click(self.origin[0]+round(self.size[0]*.79),
                               self.origin[1]+round(self.size[1]*.87))
            self.wait(.13)
            self.ready()
        elif panel:
            raise RuntimeError("装备界面与商店状态冲突，已停止。")
        if confirmed<2 and saw_coin:
            raise RuntimeError("未同时确认盟约之币名称与单击销毁标志，已停止。")
        self.log(f"装备第 {slot+1} 格 · " + ("单击确认盟约之币" if confirmed>=2 else "未确认金币，跳过"))
        return (cx,cy,1.) if confirmed>=2 else None
