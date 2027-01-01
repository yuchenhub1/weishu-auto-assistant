"""Map a calibrated 16:9 coordinate space to the physical game client."""
import cv2
from contextvars import ContextVar

# The optional observer is local to this engine thread. Previews and
# offline analyses never inherit its game frames or record themselves.
observer = ContextVar('game_frame_observer', default=None)


def for_window(backend, title, reference, *, lock=True):
    if not reference or not title:
        return backend
    return Scaled(backend, title, tuple(reference), lock)


def shop_grab(backend, box):
    capture = getattr(backend, 'grab_shop', None)
    return capture(box) if capture is not None else backend.grab(box)


def map_pixel(x, y, source, target):
    """Map a point inside a client. Rectangle edges may equal the size, points may not."""
    w,h = source
    tw,th = target
    if not (0 <= x < w and 0 <= y < h):
        raise RuntimeError("点击点超出游戏窗口，已中止操作。")
    # Rounding the last source pixel on a 4K -> 1080p downscale can produce
    # the exclusive right or bottom edge. Only valid points get this correction.
    return min(tw-1,round(x*(tw/w))), min(th-1,round(y*(th/h)))


class Frame:
    """One read-only observation. Never use for click verification or retries."""
    def __init__(self,backend,layout,*,clock=None):
        self.prior=None
        self.origin=layout.origin
        self.rgb=shop_grab(backend,(*layout.origin,*layout.size))
        self.captured_at=clock() if clock is not None else None
        if self.rgb.shape[:2]!=layout.size[::-1]:
            raise RuntimeError('未获取完整游戏画面，停止操作。')
        record=observer.get()
        if record is not None:
            record(self.rgb)

    def grab(self,box):
        x,y,w,h=box
        x-=self.origin[0]
        y-=self.origin[1]
        if x<0 or y<0 or x+w>self.rgb.shape[1] or y+h>self.rgb.shape[0]:
            raise ValueError('截图超出当前窗口。')
        return self.rgb[y:y+h,x:x+w]


class _PurchaseFrame(Frame):
    """Raw pixels for an independent shop+bench verification."""

    def __init__(self,backend,layout,region):
        x,y,w,h=region
        bx,by,bw,bh=layout.bounds()
        a,b=layout.origin
        left,top=min(x,bx)-a,min(y,by)-b
        right,bottom=max(x+w,bx+bw)-a,max(y+h,by+bh)-b
        if not (0<=left<right<=layout.size[0] and 0<=top<bottom<=layout.size[1]):
            raise ValueError('购买复核区域超出窗口。')
        self.scaled=backend if isinstance(backend,Scaled) else None
        if self.scaled:
            if self.scaled.check()!=layout.origin:
                raise RuntimeError('购买复核前窗口位置变化。')
            # Map physical edges before capturing. Each crop is subsequently
            # resized by the same code as an individual request.
            left,right=round(left*backend.sx),round(right*backend.sx)
            top,bottom=round(top*backend.sy),round(bottom*backend.sy)
            backend=backend.raw
        self.origin=(a+left,b+top)
        size=(right-left,bottom-top)
        self.rgb=shop_grab(backend,(*self.origin,*size))
        if self.rgb.shape[:2]!=size[::-1]:
            raise RuntimeError('购买复核画面不完整。')
        if self.scaled and self.scaled.check()!=layout.origin:
            raise RuntimeError('购买复核时窗口位置变化。')

    def grab(self,box):
        if self.scaled:
            return self.scaled._mapped_capture(box,super().grab)
        return super().grab(box)


def purchase_frame(backend,layout,region):
    """Never reuse discovery pixels for a later purchase."""
    return _PurchaseFrame(backend,layout,region)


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

    def grab_native(self, bbox):
        """Capture both mapped edges of a logical crop without resampling."""
        return self._mapped_capture(bbox, self.raw.grab, native=True)

    def _mapped_capture(self, bbox, capture, *, native=False):
        x,y,w,h=bbox
        a,b=self.check()
        # Rounding can conceal one out-of-bounds pixel on a smaller client.
        if not (a<=x<x+w<=a+self.reference[0] and b<=y<y+h<=b+self.reference[1]):
            raise ValueError("截图超出标定范围，请重新标定。")
        l,t=round((x-a)*self.sx),round((y-b)*self.sy)
        r,d=round((x+w-a)*self.sx),round((y+h-b)*self.sy)
        if l<0 or t<0 or r>self.actual[0] or d>self.actual[1] or r<=l or d<=t:
            raise ValueError("截图超出目标窗口，请重新标定。")
        frame=capture((a+l,b+t,r-l,d-t))
        if self.check()!=(a,b):
            raise RuntimeError("截图期间窗口移动。")
        if frame is None or frame.shape[:2]!=(d-t,r-l):
            raise RuntimeError("未获取完整原始像素，停止识别。")
        if native or (r-l,d-t)==(w,h):
            return frame
        return cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA if self.sx>1 else cv2.INTER_CUBIC)

    def _target(self,x,y):
        a,b=self.check()
        px,py=map_pixel(x-a,y-b,self.reference,self.actual)
        return a+px,b+py

    def move_cursor(self,x,y):
        self.raw.move_cursor(*self._target(x,y))

    def click(self,x,y):
        self.raw.click(*self._target(x,y))

    def drag(self,x,y,tx,ty,**options):
        # 识别时的宽高使用标定坐标，输入后端需要对比实际客户区像素。
        if options.get("expected_client") is not None:
            origin = self.check()
            if options["expected_client"] != (*origin,*self.reference):
                raise RuntimeError("识别后窗口位置或尺寸已变化，已取消拖动。")
            options["expected_client"] = (*origin,*self.actual)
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
