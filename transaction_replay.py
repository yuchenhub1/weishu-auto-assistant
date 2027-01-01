"""交易异常的本地回放。由引擎线程喂入客户区画面，不启动采集线程或发送输入。"""
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
import base64
import json
import re
import time

import cv2
import numpy as np
import viewport


BEFORE, AFTER, PERIOD = 4.0, 2.0, .20
MAX_FRAMES, MAX_ACTIONS = 32, 96
MAX_RECORDS, MAX_BYTES = 20, 128 * 1024 * 1024
_HEADER = b'<!doctype html>\n<!-- transaction-replay-v1 -->\n'
_NAME = re.compile(r'replay-[0-9]{20}\.html')


def _text(value, limit=240):
    try:
        return str(value).strip()[:limit]
    except Exception:
        return ''


def _publish(root, page):
    """只轮换本模块自己写出的回放。不覆盖同名文件或清理用户文档。"""
    if len(page) > MAX_BYTES or MAX_RECORDS < 1:
        raise OSError('单份回放超过磁盘限额')
    folder = Path(root) / '交易回放'
    folder.mkdir(exist_ok=True, parents=True)
    if folder.is_symlink() or getattr(folder, 'is_junction', lambda: False)():
        raise OSError('回放目录不能是链接')
    prior = []
    for path in sorted(folder.glob('replay-*.html')):
        if not _NAME.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        with path.open('rb') as source:
            if source.read(len(_HEADER)) == _HEADER:
                prior.append((path, path.stat().st_size))
    stamp = datetime.now()
    while True:
        path = folder / ('replay-' + stamp.strftime('%Y%m%d%H%M%S%f') + '.html')
        try:
            handle = path.open('xb')
            break
        except FileExistsError:
            stamp += timedelta(microseconds=1)
    try:
        with handle:
            handle.write(page)
        count = len(prior) + 1
        size = len(page) + sum(length for _, length in prior)
        for old, length in prior:
            if count <= MAX_RECORDS and size <= MAX_BYTES:
                break
            if old.is_symlink():
                continue
            old.unlink(missing_ok=True)
            count -= 1
            size -= length
        if count > MAX_RECORDS or size > MAX_BYTES:
            raise OSError('无法清理旧回放')
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path


class Recorder:
    """单次运行使用一个实例。时间以异常为零点，只有 save/finish 会写磁盘。"""
    def __init__(self, root, cfg, backend, *, clock=None):
        self.root, self.cfg, self.backend = root, cfg, backend
        self.title = cfg.target_window
        self.clock = clock or time.monotonic
        self.frames = deque(maxlen=MAX_FRAMES)
        self.actions = deque(maxlen=MAX_ACTIONS)
        self.warning = ''
        self._layout = None
        self.clear()
        # viewport.Frame 的观察器在截图之后才收到图像，须提前锁定首帧的窗口位置。
        self._guard()

    def clear(self):
        self.frames.clear()
        self.actions.clear()
        self._blocked = False
        self._at = None
        self._reason = ''
        self._stamp = ''

    def _invalidate(self):
        # 禁止报错后的补拍自行把新窗口当成原窗口。引擎重新进入前台流程时才会 clear。
        self.clear()
        self._blocked = True
        return False

    def _allowed(self):
        if self._blocked:
            return False
        try:
            if (self.root and self.title and self.title.strip()
                    and self.cfg.target_window == self.title and self.cfg.relative_to_window
                    and getattr(self.cfg, 'foreground_only', True)
                    and self.cfg.strategy.get('samples', True) is True
                    and self.cfg.strategy.get('replay', True) is True
                    and self.backend.is_foreground(self.title)):
                return True
        except Exception:
            pass
        return self._invalidate()

    def _guard(self):
        if not self._allowed():
            return False
        try:
            if isinstance(self.backend, viewport.Scaled):
                # check 一次同时验证真实位置和尺寸，避免重复枚举窗口。
                origin, size = self.backend.check(), self.backend.reference
            else:
                origin = self.backend.client_origin(self.title)
                size = self.backend.client_size(self.title)
            if origin and size and len(origin) == len(size) == 2 and min(size) > 0:
                current = (*origin, *size)
                if self._layout is None or self._layout == current:
                    self._layout = current
                    # 在枚举窗口期间也可能切到后台。入环和导出前再查一次前台。
                    return self._allowed()
        except Exception:
            pass
        return self._invalidate()

    def _trim(self, now):
        lower = (now if self._at is None else self._at) - BEFORE
        for entries in (self.frames, self.actions):
            while entries and entries[0][0] < lower:
                entries.popleft()

    def action(self, text):
        """记录日志时间点。此处不调用截图或编码。"""
        if not self._allowed():
            return False
        now = self.clock()
        if self._at is not None and now > self._at + AFTER:
            return False
        self._trim(now)
        return self._action(now, text)

    def _action(self, now, text):
        label = _text(text)
        if not label or (self.actions and self.actions[-1][1] == label
                         and now - self.actions[-1][0] < PERIOD):
            return False
        self.actions.append((now, label))
        return True

    def frame(self, rgb, action='', force=False):
        """接收刚在前台取得的完整 RGB 客户区。关键帧可替换同一采样周期的图像。"""
        return self._append(rgb, action, force, capture=False)

    def capture(self, action='', force=False):
        """只在到达采样间隔时补拍。截取前后均验证目标窗口。"""
        return self._append(None, action, force, capture=True)

    def _append(self, rgb, action, force, capture):
        if not self._allowed():
            return False
        now = self.clock()
        if self._at is not None and now > self._at + AFTER:
            return False
        self._trim(now)
        if action:
            self._action(now, action)
        # 同一时间片只保留一帧，避免频繁的关键动作挤掉报错前的画面。
        replace = (bool(self.frames) and int(now / PERIOD + 1e-6) == int(self.frames[-1][0] / PERIOD + 1e-6)
                   and (self._at is None or self.frames[-1][0] >= self._at))
        if replace and not force:
            return False
        # 既有截图不再重复查询位置，保留入环前最后一次完整核验。
        if (capture or self._layout is None) and not self._guard():
            return False
        try:
            _, _, width, height = self._layout
            if capture:
                rgb = viewport.shop_grab(self.backend, self._layout)
            if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                    or rgb.shape != (height, width, 3)):
                if capture:
                    self.warning = '画面尺寸或格式异常'
                self._guard()
                return False
            scale = min(768 / width, 432 / height, 1.)
            dims = (max(1, round(width * scale)), max(1, round(height * scale)))
            # 独立小图，避免保留原帧的整块内存。正常运行不压缩也不写文件。
            image = rgb.copy() if dims == (width, height) else cv2.resize(
                rgb, dims, interpolation=cv2.INTER_LINEAR)
            if not self._guard():
                return False
            if replace and self.frames:
                self.frames.pop()
            self.frames.append((now, image))
            return True
        except Exception as exc:
            self.warning = '未取得回放画面，' + _text(exc)
            self._guard()
            return False

    def error(self, reason):
        """固定第一条异常的时间，后续片段不会推走异常之前的记录。"""
        if not self._guard():
            return False
        if self._at is None:
            try:
                self._at = self.clock()
                self._reason = _text(reason, 600) or '交易异常'
                self._stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                self._trim(self._at)
            except Exception as exc:
                # error 在主循环的异常处理里调用，绝不能盖掉最先发生的交易错误。
                self.warning = '回放时间记录失败，' + _text(exc)
                return self._invalidate()
        return True

    def finish(self, reason, stop_event=None):
        """停止输入后调用。最多补拍两秒，停止请求会立即结束等待。"""
        if not self.error(reason):
            return None
        start = self._at
        self.warning = ''
        for index in range(round(AFTER / PERIOD) + 1):
            if stop_event is not None and stop_event.is_set():
                break
            remaining = start + index*PERIOD - self.clock()
            if remaining <= -PERIOD:
                # 延迟的样本不能靠同一时刻的多次补拍补齐。
                continue
            if remaining > 0:
                if stop_event is None:
                    time.sleep(remaining)
                elif stop_event.wait(remaining):
                    break
            if not self.capture(force=True):
                break
        # 正常停止、超过补拍时限均不算采集失败。已有画面仍可保存。
        warning = self.warning
        path = self.save()
        if path and warning:
            self.warning = '异常后补拍失败，回放不完整。' + warning
        return path

    def save(self):
        """只导出已标记异常的有效记录，成功或失败都释放本轮画面。"""
        if self._at is None or not self._guard():
            return None
        try:
            if not self.frames:
                return None
            page = _render(self.frames, self.actions, self._at, self._reason, self._stamp)
            if not self._guard():
                return None
            result = _publish(self.root, page)
            self.warning = ''
            return result
        except Exception as exc:
            self.warning = '未能保存本机回放，' + _text(exc)
            return None
        finally:
            self.clear()


def _render(frames, actions, at, reason, stamp):
    def ms(t):
        return round((t - at) * 1000)
    snapshots = []
    for t, rgb in frames:
        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError('图片压缩失败')
        snapshots.append([ms(t), base64.b64encode(jpg).decode('ascii')])
    data = dict(frames=snapshots, actions=[[ms(t), label] for t, label in actions],
                reason=reason, stamp=stamp)
    # JSON 只能当数据读取。转义尖括号，防止异常文本闭合 script 标签。
    payload = json.dumps(data, ensure_ascii=True, separators=(',', ':')).replace('<', '\\u003c')
    return _HEADER + _PAGE.replace('__PAYLOAD__', payload).encode('utf-8')

_PAGE = r'''<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>交易回放 · 卫戍自动倒转助手</title>
<style>
:root{color-scheme:dark;--fg:#f4f8fa;--sub:#b3c5d3;--line:#35495b;--a:#6de5d9;--warn:#ffb48b}
*{box-sizing:border-box}
body{margin:0;background:#0c1721;color:var(--fg);font:15px/1.55 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:clamp(14px,3vw,44px)}
header,.meta,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.meta{justify-content:space-between}h1,h2,p{margin:0}
h1{font-size:25px;font-weight:650}h2{font-size:17px}
.meta,footer,time{font-size:14px;color:var(--sub);font-variant-numeric:tabular-nums}
#reason{margin:18px 0 24px;border-left:4px solid var(--warn);background:#2c282a;padding:12px 16px;overflow-wrap:anywhere;white-space:pre-wrap;color:#ffdac6}
.grid{display:grid;grid-template-columns:minmax(0,2.45fr) minmax(265px,1fr);gap:24px;align-items:start}
.viewer,aside{min-width:0}
.screen{display:grid;place-items:center;aspect-ratio:16/9;background:#050b10;overflow:hidden;border:1px solid var(--line)}
img{width:100%;height:100%;object-fit:contain;min-height:0}
.meta{margin:10px 0}
#time{color:var(--a);font-weight:650}
.scrubber{position:relative;margin:3px 8px 10px}
#mark{position:absolute;top:0;bottom:0;width:2px;background:var(--warn);pointer-events:none;z-index:1}
input{width:calc(100% + 16px);accent-color:var(--a);height:24px;display:block;margin:0 -8px;cursor:pointer}
button,select{font:inherit;color:var(--fg);background:#182b3a;border:1px solid var(--line);padding:8px 13px;border-radius:5px;cursor:pointer}
button:hover,select:hover{background:#254155}button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:2px solid var(--a);outline-offset:2px}
#play{color:#062624;background:var(--a);font-weight:700;min-width:75px}
#jump{border-color:#996c54;color:var(--warn)}
aside{padding-left:20px;border-left:1px solid var(--line)}
#events{margin-top:12px;max-height:min(64vh,680px);overflow-y:auto;scrollbar-gutter:stable}
.event{display:grid;grid-template-columns:70px 1fr;text-align:left;width:100%;padding:11px 9px;gap:8px;border:0;border-bottom:1px solid var(--line);background:none;border-radius:0;overflow-wrap:anywhere}
.event.error,.event.error time{color:var(--warn)}
.event[aria-current="true"]{background:#223e4e;box-shadow:inset 3px 0 var(--a)}
.event[aria-current="true"].error{background:#352e2e;box-shadow:inset 3px 0 var(--warn)}
footer{margin-top:22px;border-top:1px solid var(--line);padding-top:13px}
@media(max-width:860px){.grid{grid-template-columns:1fr}aside{padding:0;border:none}#events{max-height:43vh}.row{gap:8px}button,select{padding:8px 10px}}
</style></head><body><main>
<header><h1>交易回放</h1><time id="stamp"></time></header>
<p id="reason"></p>
<div class="grid">
<section class="viewer" aria-label="画面回放">
<div class="screen"><img id="shot" alt="游戏客户区关键帧"></div>
<div class="meta"><span id="time"></span><span id="counter"></span></div>
<div class="scrubber"><span id="mark"></span><input id="seek" type="range" step="1" aria-label="拖动查看异常前后的画面"></div>
<div class="row"><button id="play">播放</button><button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="jump">跳到异常</button><select id="speed" aria-label="播放速度">
<option value=".5">0.5 倍速</option><option value="1" selected>1 倍速</option><option value="2">2 倍速</option>
</select></div></section>
<aside><h2>操作时间轴</h2><div id="events"></div></aside>
</div>
<footer>橙色刻度代表异常时刻。选择操作可定位到当时的画面。左右方向键逐帧查看，空格键播放或暂停。<br>
仅保留本机采样的关键帧，帧间可能有间隔。查看回放不会向游戏发送操作。</footer>
<noscript>请在支持 JavaScript 的本机浏览器中打开此文件以查看回放。</noscript>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
const frames=data.frames, actions=data.actions.slice();
actions.push([0,"发生异常",true]);
actions.sort((a,b)=>a[0]-b[0]);
const lo=Math.min(0,frames[0][0],actions[0][0]);
const hi=Math.max(0,frames[frames.length-1][0],actions[actions.length-1][0]);
const stamp=t=>(t<0?"−":t>0?"+":"")+(Math.abs(t)/1000).toFixed(3)+" 秒";
const seek=$("seek");
seek.min=lo;seek.max=hi;seek.disabled=lo===hi;
$("mark").style.left=(hi>lo?100*(-lo)/(hi-lo):0)+"%";
$("stamp").textContent=data.stamp+"  ·  本机记录";
$("reason").textContent=data.reason;
$("play").disabled=lo===hi;
let position=lo, index=-1, active=-1, playing=false, request=0, last=0;
const entries=actions.map(([at,label,error])=>{
 const item=document.createElement("button");
 item.className=error?"event error":"event";
 const time=document.createElement("time"),text=document.createElement("span");
 time.textContent=stamp(at);text.textContent=label;
 item.append(time,text);
 item.onclick=()=>jump(at);
 $("events").append(item);
 return item;
});
function show(t){
 position=Math.max(lo,Math.min(hi,t));
 const current=Math.round(position);
 seek.value=current;
 $("time").textContent="相对异常  "+stamp(current);
 let ix=0;
 while(ix+1<frames.length&&frames[ix+1][0]<=current)ix++;
 if(index!==ix){
  index=ix;
  $("shot").src="data:image/jpeg;base64,"+frames[index][1];
  $("counter").textContent="第 "+(ix+1)+" / "+frames.length+" 帧  ·  采样 "+stamp(frames[ix][0]);
  $("prev").disabled=ix===0;
  $("next").disabled=ix===frames.length-1;
 }
 let event=-1;
 while(event+1<actions.length&&actions[event+1][0]<=current)event++;
 if(event!==active){
  if(active>=0)entries[active].removeAttribute("aria-current");
  active=event;
  if(active>=0){
   const selected=entries[active], list=$("events");
   selected.setAttribute("aria-current","true");
   if(playing){
    const delta=selected.getBoundingClientRect().top-list.getBoundingClientRect().top;
    if(delta<0||delta+selected.offsetHeight>list.clientHeight)list.scrollTop+=delta;
   }
  }
 }
}
function pause(){
 playing=false;
 cancelAnimationFrame(request);
 $("play").textContent="播放";
}
function jump(t){pause();show(t)}
function step(dir){jump(frames[Math.max(0,Math.min(index+dir,frames.length-1))][0])}
function tick(now){
 if(!playing)return;
 show(position+(now-last)*Number($("speed").value));
 last=now;
 if(position>=hi)pause();
 else request=requestAnimationFrame(tick);
}
function toggle(){
 if(playing)return pause();
 if(hi===lo)return;
 if(position>=hi)show(lo);
 playing=true;
 $("play").textContent="暂停";
 last=performance.now();
 request=requestAnimationFrame(tick);
}
$("play").onclick=toggle;
$("jump").onclick=()=>jump(0);
$("prev").onclick=()=>step(-1);
$("next").onclick=()=>step(1);
seek.oninput=()=>jump(Number(seek.value));
document.addEventListener("keydown",e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==="SELECT")return;
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
  e.preventDefault();step(e.key==="ArrowLeft"?-1:1);
 }else if(e.code==="Space"&&e.target.tagName!=="BUTTON"){
  e.preventDefault();toggle();
 }
});
show(lo);
</script></body></html>'''
