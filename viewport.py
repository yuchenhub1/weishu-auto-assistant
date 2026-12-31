"""Map a calibrated 16:9 coordinate space to the physical game client."""
import cv2


def for_window(backend, title, reference, *, lock=True):
    if not reference or not title:
        return backend
    return Scaled(backend, title, tuple(reference), lock)


def shop_grab(backend, box):
    capture = getattr(backend, 'grab_shop', None)
    return capture(box) if capture is not None else backend.grab(box)


class Frame:
    """One read-only observation. Never use for click verification or retries."""
    def __init__(self,backend,layout):
        self.prior=None
        self.origin=layout.origin
        self.rgb=shop_grab(backend,(*layout.origin,*layout.size))
        if self.rgb.shape[:2]!=layout.size[::-1]:
            raise RuntimeError('未获取完整游戏画面，停止操作。')

    def grab(self,box):
        x,y,w,h=box
        x-=self.origin[0]
        y-=self.origin[1]
        if x<0 or y<0 or x+w>self.rgb.shape[1] or y+h>self.rgb.shape[0]:
            raise ValueError('截图超出当前窗口。')
        return self.rgb[y:y+h,x:x+w]


class Scaled:
    def __init__(self, backend, title, reference, lock=True):
        self.raw, self.title, self.reference = backend, title, reference
        self.actual = backend.client_size(title)
        self.origin = backend.client_origin(title)
        self.lock = lock
        if not self.origin or not self.actual:
            raise ValueError("游戏窗口不可用，请恢复窗口。")
        for size in (reference, self.actual):
            if len(size)!=2 or min(size)<=0 or abs(size[0]/size[1]-16/9)>.025:
                raise ValueError("布局比例已变化，请使用 16:9 游戏客户区，避免坐标错位。")
        self.sx, self.sy = (a / b for a,b in zip(self.actual,reference))

    def check(self):
        if self.raw.client_size(self.title)!=self.actual:
            raise RuntimeError("运行时游戏尺寸变化，请停止后重新开始，坐标将自动换算。")
        origin = self.raw.client_origin(self.title)
        if not origin or (self.lock and origin!=self.origin):
            raise RuntimeError("运行时游戏窗口移动，请在新位置重新开始。")
        return origin

    def client_size(self, title):
        self.check()
        return self.reference

    def client_origin(self, title):
        return self.check()

    def is_foreground(self, title):
        return self.raw.is_foreground(title)

    def cursor_pos(self):
        return self.raw.cursor_pos()

    def logical(self, x,y):
        a,b=self.check()
        return a+round((x-a)/self.sx),b+round((y-b)/self.sy)

    def physical(self, x,y):
        a,b=self.check()
        return a+round((x-a)*self.sx),b+round((y-b)*self.sy)

    def grab(self, bbox):
        return self._mapped_capture(bbox, self.raw.grab)

    def grab_shop(self, bbox):
        return self._mapped_capture(bbox, lambda box: shop_grab(self.raw,box))

    def _mapped_capture(self, bbox, capture):
        x,y,w,h=bbox
        a,b=self.check()
        l,t=round((x-a)*self.sx),round((y-b)*self.sy)
        r,d=round((x+w-a)*self.sx),round((y+h-b)*self.sy)
        if l<0 or t<0 or r>self.actual[0] or d>self.actual[1] or r<=l or d<=t:
            raise ValueError("截图超出目标窗口，请重新标定。")
        frame=capture((a+l,b+t,r-l,d-t))
        if self.check()!=(a,b):
            raise RuntimeError("截图期间窗口移动。")
        if (r-l,d-t)==(w,h):
            return frame
        return cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA if self.sx>1 else cv2.INTER_CUBIC)

    def _target(self,x,y):
        px,py=self.physical(x,y)
        a,b=self.check()
        if not (a<=px<a+self.actual[0] and b<=py<b+self.actual[1]):
            raise RuntimeError("点击点超出游戏窗口，已中止操作。")
        return px,py

    def move_cursor(self,x,y):
        self.raw.move_cursor(*self._target(x,y))

    def click(self,x,y):
        self.raw.click(*self._target(x,y))

    def drag(self,x,y,tx,ty,**options):
        adjust=options.get("adjust_target")
        if adjust:
            def adjusted():
                point=adjust()
                return self._target(*point) if point is not None else None
            options["adjust_target"]=adjusted
        self.raw.drag(*self._target(x,y),*self._target(tx,ty),**options)

    def key_tap(self,vk):
        self.check()
        self.raw.key_tap(vk)
