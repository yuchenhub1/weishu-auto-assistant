"""Read-only diagnostics. No window handles, screen access, or input functions."""
from dataclasses import dataclass,field
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from functools import lru_cache
import os
import cv2
import numpy as np
import shop_cursor
from PIL import Image,ImageDraw,ImageFont

import bench_editor,coin_decision,coin_feedback,coin_probe,core,front_library
import fund_cycle,game_ui,live_preview,regions,reward_bench,shop_names,shop_recovery,shop_yolo,viewport

ASSETS = Path(__file__).parent/'assets'
TEAL='#57f6cb'
BLUE='#66cfff'
AMBER='#ffcb67'
INK='#0b1c2b'
SHOP_OPENING='疑似商店展开中，请等六张卡和按钮停稳后重新截图。'
CARDS_RISING='疑似正在换牌，请等六张卡停稳后重新截图。'
SHOP_SLIDING='商店正在横向收放，请等六张卡和按钮停稳后重新截图。'
GROUPS=(('资金与按钮',('above','below','top')),('商店六格',('card',)),
        ('备战十格',('bench',)),('装备五格',('coin',)))

# Only the panel supplies a cache, scoped to a single frozen source. Independent
# callers of analyze() may reuse a mutable frame and always get fresh results.
bench_cache=ContextVar('shot_bench_cache',default=None)
_video=ContextVar('local_video_scan',default=None)


@contextmanager
def video_scan():
    """Limit the offline optimizations to one local recording job."""
    token=_video.set({})
    try:
        yield
    finally:
        _video.reset(token)


@dataclass
class Mark:
    box:tuple
    text:str
    color:str
    lane:str='top'


@dataclass
class Result:
    evidence:game_ui.Evidence
    mode:str
    used:int|None
    state:str='仅商店裁图'
    marks:list=field(default_factory=list)
    notes:list=field(default_factory=list)
    warnings:list=field(default_factory=list)
    origin:str=''
    refresh_point:tuple|None=None
    shop_conflict:bool=False
    refresh_conflict:bool=False

    @property
    def wrong_mode(self):
        return bool(self.mode in ('90','100') and self.evidence.percent
                    and self.evidence.percent!=self.used)

    @property
    def review_blocked(self):
        return self.state=='普通商店' and (self.wrong_mode or self.shop_conflict or self.refresh_conflict)

    def add(self,box,text,color=TEAL,lane='top'):
        self.marks.append(Mark(tuple(map(int,box)),text,color,lane))

    def headline(self):
        pct = self.evidence.percent
        detected = f'{pct}%' if pct else '未确认'
        actual = f'{self.used}%' if self.used else '原始尺寸'
        return f'检测 {detected}    ·    采用 {actual}    ·    {self.state}'

    def groups(self):
        for title,lanes in GROUPS:
            marks=[m for m in self.marks if m.lane in lanes]
            if marks:
                yield title,marks

    def report(self,size):
        w,h=size
        lines=[f'{self.origin}   {w} × {h}',self.headline(),game_ui.MODES[self.mode],
               '卡间距拟合  '+'    '.join(f'{p}%  {score:.3f}' for p,score in self.evidence.scores.items())]
        lines.extend(self.warnings)
        for title,marks in self.groups():
            lines.extend(('',title))
            for mark in marks:
                note='  [待核对]' if mark.color==AMBER else ''
                lines.append(mark.text.replace('\n','   ')+note+'    '+str(mark.box))
        lines.extend(('', '分数说明', '框按原图左、上、右、下边界记录，右和下不含边界像素。匹为模板相似度，检为检测置信度。',*self.notes))
        return '\n'.join(lines)+'\n'


class _FrozenClient(live_preview.Frame):
    """Supply the engine's resolution adapter with pixels from this image only."""
    def client_origin(self,title):
        return (0,0)

    def client_size(self,title):
        return self.rgb.shape[1::-1]


def _source_region(rgb,cfg,box,configured):
    """Leave detected boxes in native pixels. Reproduce saved-region resampling."""
    l,t,r,b=box
    native=_FrozenClient(rgb)
    if configured and cfg.relative_to_window and cfg.calibration_size:
        reference=tuple(cfg.calibration_size)
        if reference!=native.client_size(None):
            x,y,w,h=configured
            sw,sh=reference
            if 0<=x<x+w<=sw and 0<=y<y+h<=sh:
                view=viewport.Scaled(native,'screenshot',reference)
                if (*view.physical(x,y),*view.physical(x+w,y+h))==box:
                    return view,configured
    return native,(l,t,r-l,b-t)


def _shop_matches(rgb,cfg,box,ev,bound):
    if not box:
        return False
    # On a scaled client the startup check fits the complete reference frame
    # before cropping. A rounded native edge can cross the tolerance by one pixel.
    if bound and cfg.game_ui_mode!='off' and cfg.calibration_size and cfg.region_tuple():
        source,configured=_source_region(rgb,cfg,box,cfg.region_tuple())
        if isinstance(source,viewport.Scaled):
            reference=game_ui.detect(source.grab((0,0,*source.reference)))
            if reference.percent==ev.percent:
                return reference.matches(configured)
    l,t,r,b=box
    return ev.matches((l,t,r-l,b-t))


def _boxes(cfg,w,h):
    # Without a reference resolution the engine uses client pixels directly.
    sw,sh=cfg.calibration_size or (w,h)
    # Keep the same multiplication order as viewport.Scaled.physical. At a
    # half-pixel tie, a one-pixel discrepancy disables saved-region resampling.
    sx,sy=w/sw,h/sh
    def convert(b):
        if b and cfg.relative_to_window:
            x,y,bw,bh=b
            if not (0<=x<x+bw<=sw and 0<=y<y+bh<=sh):
                return None
            rect=round(x*sx),round(y*sy),round((x+bw)*sx),round((y+bh)*sy)
            l,t,r,d=rect
            if 0<=l<r<=w and 0<=t<d<=h:
                return rect
    return [convert(b) for b in (cfg.region_tuple(),cfg.bench_region_tuple(),
                                  cfg.coin_region_tuple(),None,cfg.money_region_tuple())]


def _calibration(rgb,cfg,found,res):
    h,w=rgb.shape[:2]
    manual=_boxes(cfg,w,h)
    if not cfg.relative_to_window:
        res.notes.append('绝对屏幕坐标无法从客户区图片还原，以下使用自动检测结果。')
        return found.copy()
    if cfg.calibration_size and tuple(cfg.calibration_size)!=(w,h):
        sw,sh=cfg.calibration_size
        res.notes.append(f'将 {sw} × {sh} 标定换算到原图。')
    sources=[]
    for i,box in enumerate((cfg.region_tuple(),cfg.bench_region_tuple(),cfg.coin_region_tuple(),None,cfg.money_region_tuple())):
        if i==3:continue
        if box and not manual[i]:
            if i==0:res.shop_conflict=True
            res.warnings.append(regions.NAMES[i]+'标定超出截图或太小，请重新校正')
        source='已标定' if manual[i] else '自动检测' if found[i] else '缺失'
        if i==1 and (manual[i] or found[i]):
            source+=' '+str(manual[i] or found[i])
        sources.append(regions.NAMES[i]+' '+source)
    res.notes.append('区域来源  '+'    '.join(sources))
    if manual[1]:
        l,t,r,b=manual[1]
        layout=reward_bench.Layout((0,0),(w,h),tuple(map(tuple,cfg.reward_boxes)))
        if not layout.fits((l,t,r-l,b-t)):
            res.warnings.append('十格中心超出已标定的备战区，请检查五区和十格')
    if None not in (cfg.click_x,cfg.click_y):
        sw,sh=cfg.calibration_size or (w,h)
        if not (0<=cfg.click_x<sw and 0<=cfg.click_y<sh):
            res.refresh_conflict=True
            res.warnings.append('刷新标定点超出截图，请重新校正')
        else:
            x,y=viewport.map_pixel(cfg.click_x,cfg.click_y,(sw,sh),(w,h))
            res.refresh_point=(x,y)
            res.notes.append(f'刷新标定点  ({x}, {y})    十字表示当前配置的点击位置。')
            if found[3]:
                l,t,r,b=found[3]
                if not (l<=x<r and t<=y<b):
                    res.refresh_conflict=True
                    res.warnings.append('刷新标定点在按钮外，请校正五区')
            elif game_ui.refresh_outside_search(rgb,(x,y)):
                res.refresh_conflict=True
                res.warnings.append('刷新按钮被遮挡或未检出，标定点偏离刷新区，请校正五区')
    return [a or b for a,b in zip(manual,found)]


def _load_template(path):
    # Cache only small PNG inputs to this scan, never names, matches or frames.
    # Re-read the bytes even if the path, timestamp and length are unchanged.
    cache=_video.get()
    if cache is None or path.suffix.lower()!='.png':
        return core.load_template(path)
    limit=512*1024
    with path.open('rb') as fh:
        data=fh.read(limit+1)
    if len(data)>limit or not data.startswith(b'\x89PNG\r\n\x1a\n'):
        return core.load_template(path)
    entry=cache.get(path)
    if entry is not None and entry[0]==data:
        return entry[1]
    tpl=core.load_template(path)
    if tpl.rgb.nbytes<=limit and (entry is not None or len(cache)<16):
        # Avoid retaining a new image under an old key during a replacement.
        try:
            with path.open('rb') as fh:
                if fh.read(limit+1)==data:
                    cache[path]=(data,tpl)
        except OSError:
            pass
    return tpl


def _custom(cfg,result):
    templates=[]
    enabled=set()
    for i in cfg.enabled_template_indices():
        p=Path(cfg.templates[i])
        try:
            tpl=_load_template(p)
            if cfg.template_kind_at(i)=='operator':
                tpl=core.purchase_template(tpl,fund_cycle.role(cfg,i)==fund_cycle.ECON)
            if tpl.shop_text:
                enabled.add(tpl.shop_text)
            else:
                name=(cfg.template_names[i].strip() if i<len(cfg.template_names) else '') or p.stem
                templates.append((name,tpl))
        except (ValueError,OSError):
            result.warnings.append('模板未载入 '+p.name)
    return templates,enabled


def _cards(rgb,box,cfg,res):
    l,t,r,b=box
    source,region=_source_region(rgb,cfg,box,cfg.region_tuple() if res.state!='仅商店裁图' else None)
    shop=source.grab(region)
    if shop.shape[1]<240 or shop.shape[0]<60:
        res.warnings.append('商店范围过小')
        return
    if isinstance(source,viewport.Scaled) and res.used:
        token=game_ui.active.set((res.used,source.reference[0]))
        try:
            prepared=shop_names.prepare(shop)
        finally:
            game_ui.active.reset(token)
    else:
        prepared=shop_names.prepare(shop)
    keys=[k for k in shop_names.load() if not k.startswith('原版_')]
    custom,enabled=_custom(cfg,res)
    objects=shop_yolo.detect(shop)
    obscured=shop_cursor.covered_slot(shop,keys,ratio=prepared.ratio)
    for i,obj in enumerate(objects):
        x1,x2=[round((r-l)*j/6) for j in (i,i+1)]
        scores={k:shop_names.search(prepared,k,i)[0] for k in keys}
        best,name=max((score,k.split('_',1)[1]) for k,score in scores.items())
        hits={k.split('_',1)[1] for k in enabled if scores.get(k,0)>=cfg.threshold}
        left,right=[round(shop.shape[1]*j/6) for j in (i,i+1)]
        for label,tpl in custom:
            hit=core.match_one(shop[:,left:right],tpl)
            if hit.score>=cfg.threshold:
                hits.add(label)
            if hit.score > best:
                best,name=hit.score,label
        slot=(l+x1,t,l+x2,b)
        if best>=cfg.threshold:
            marker='★' if name in hits else ''
            res.add(slot,f'{i+1} {marker}{name}  匹 {best:.3f}',TEAL,'card')
        elif i==obscured:
            res.add(slot,f'{i+1} 指针遮挡  匹 {best:.3f}',AMBER,'card')
            res.notes.append(f'第 {i+1} 格文字被游戏指针遮挡，移开后重新截图复核。')
        elif obj>=shop_yolo.THRESHOLD:
            res.add(slot,f'{i+1} 干员？  检 {obj:.2f}',AMBER,'card')
        else:
            res.add(slot,f'{i+1} 未知  检 {obj:.2f}',AMBER,'card')
    res.notes.append(f'商店  模板门槛 {cfg.threshold:.2f}，★ 表示已启用的同名模板也达到门槛。实际购买还要复核。干员？表示仅检出人像。')


def _bench_label(snap, index, score):
    """A detector box is a location hint. It cannot confirm occupancy on its own."""
    match=snap.hits.get(index)
    if match:
        return match.label.partition(' · ')[0]
    if index in snap.occupied:
        return '有干员'
    if index in snap.empty and score is None:
        return '空'
    return '待核'


def _bench(rgb,cfg,res,reference=None):
    h,w=rgb.shape[:2]
    _,hits=bench_editor.detect(rgb if reference is None else reference,ASSETS/'bench_yolo.onnx')
    configured=tuple(map(tuple,cfg.reward_boxes))
    boxes=configured or reward_bench.DEFAULT_BOXES
    reward_bench.validate_boxes(boxes)
    layout=reward_bench.Layout((0,0),(w,h),configured)
    cache=bench_cache.get()
    import materials
    library=materials.library(front_library.load(),cfg)
    if (cache is not None and cache.get('frame') is rgb and cache.get('layout')==layout
            and cache.get('library') is library):
        snap=cache['snapshot']
    else:
        snap=layout.capture(live_preview.Frame(rgb)).recognize(library)
        if cache is not None:
            cache.update(frame=rgb,layout=layout,library=library,snapshot=snap)
    for i,(x,y,bw,bh) in enumerate(boxes):
        m=snap.hits.get(i)
        hit=hits.get(i)
        score=hit[2] if hit and abs(hit[0]-x-bw*.5)<=.45*bw and y<=hit[1]<y+bh else None
        label=_bench_label(snap,i,score)
        info=[]
        if score is not None:
            info.append(f'检 {score:.2f}')
        if m:
            info.append(f'{m.votes} 点')
        color=TEAL if m else BLUE if label=='空' else AMBER
        res.add((*layout.point(x,y),*layout.point(x+bw,y+bh)),
                f'{i+1} {label}'+(('\n'+'  '.join(info)) if info else ''),color,'bench')
    res.notes.append(('备战  使用已标定十格。' if configured else '备战  使用运行时默认十格。')+
                     '检为位置检测分，点为正面图库匹配特征数。只有检测框、未确认占位时显示待核。')


def _equipment(rgb,box,cfg,res):
    l,t,r,b=box
    source,region=_source_region(rgb,cfg,box,cfg.coin_region_tuple())
    slots=coin_decision.inspect(source.grab(region),live_preview._coins(tuple(cfg.coin_templates)),cfg.coin_match_threshold)
    for i,(_,hit,reason) in enumerate(slots):
        left,right=[l+round((r-l)*j/5) for j in (i,i+1)]
        name=('疑币' if reason else '金币') if hit else '待核' if reason else '空'
        text=f'{i+1} {name}' + (f' 匹 {hit[2]:.2f}' if hit else '')
        res.add((left,t,right,b),text,AMBER if reason else TEAL if hit else BLUE,'coin')
    reasons=[f'{i+1} {reason}' for i,(_,_,reason) in enumerate(slots) if reason]
    if reasons:
        res.notes.append('装备  '+'   /   '.join(reasons))


def _reward_box(rgb,box,ev):
    # The shop and refresh models can both abstain on a reward screen. Their
    # absence must not prevent the reward check in a fresh, uncalibrated setup.
    h,w=rgb.shape[:2]
    if ev.percent:
        measured=(max(0,ev.left),h-round(280*ev.pitch/218.6),min(w,round(ev.left+6*ev.pitch)),h)
    else:
        measured=regions.scale_rect(regions.REFERENCE[0],w,h)
    for candidate in dict.fromkeys((box,measured)):
        if not candidate:continue
        l,t,r,b=candidate
        shop=rgb[t:b,l:r]
        if core.reward_pending(shop):
            return candidate
        if not (.55*w<=r-l<=.82*w and .18*h<=b-t<=.35*h):
            continue
        # The component thresholds in core are defined in 1080p pixels.
        if (r-l,b-t)==(1312,279):continue
        ref=cv2.resize(shop,(1312,279),interpolation=cv2.INTER_AREA if r-l>1312 else cv2.INTER_LINEAR)
        if core.reward_pending(ref):
            return candidate


def _shop_opening(ev,freeze,score,height):
    """The 90% card row slides left while the freeze button rises in place."""
    if ev.percent!=90 or score<.78 or not freeze:
        return False
    # Use measured pixels only. A saved manual offset or an unverified refresh
    # button alone must never disable the screenshot editors.
    x,top,right,_=freeze
    sx=1920/ev.width
    if abs(x*sx-1508)>2 or abs((right-x)*sx-187)>3:
        return False
    dx=ev.left*sx-363
    dy=round(top*1080/height)-704
    return 3<=dy<=20 and dx>=5 and abs(dx-1.5*dy)<=4


def analyze(rgb,cfg):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('请使用 RGB 截图。')
    h,w=rgb.shape[:2]
    strip=3.9<=w/max(h,1)<=6.4 and 200<=h<=355 and 1120<=w<=1600
    if not strip and (h<360 or abs(w/h-16/9)>.025):
        raise ValueError('请选择完整 16:9 游戏客户区截图，或 1080p 画面中完整六格的商店裁图。')
    ev=game_ui.detect(rgb,strip=strip)
    setting=game_ui.profile(cfg.game_ui_mode,ev)
    if strip and setting:
        setting=setting[0],1920
    res=Result(ev,cfg.game_ui_mode,setting[0] if setting else None)
    if not ev.percent:
        res.warnings.append('卡间距不明确，无法判断 UI')
    elif setting and ev.percent!=setting[0]:
        res.warnings.append('检测比例与固定值不同，请改用自动检测或匹配的固定比例')
    token=game_ui.active.set(setting)
    try:
        if strip:
            res.notes.append('裁图按 1080p 参考尺寸估算 UI。缺少完整客户区，无法检查冻结、刷新、资金、装备和备战。')
            _cards(rgb,(0,0,w,h),cfg,res)
            return res
        sf,freeze=coin_probe.freeze_match(rgb)
        drag,item=coin_feedback.check(rgb)
        detail=item or coin_probe.detail_visible(rgb) or shop_recovery._range_label(rgb)
        diagnostic={} if _video.get() is not None else None
        if diagnostic is None:
            kind=shop_recovery.state(rgb)
        else:
            kind='unknown' if drag else shop_recovery._panel_state(rgb,sf>=.78,detail)
        res.state={'normal':'普通商店','collapsed':'商店收起','detail':'详情面板','unknown':'商店未确认'}[kind]
        if sf>=.78:
            res.add(freeze,f'冻结  匹 {sf:.3f}',BLUE,'above')
        else:
            res.warnings.append(f'冻结未通过 {sf:.3f} < 0.78')
        if drag or detail:
            res.warnings.append('检测到拖动界面' if drag else '检测到详情面板')
        model=ASSETS/'regions_yolo.onnx'
        if diagnostic is None:
            found,scores=regions.detect(rgb,model,evidence=ev)
        else:
            found,scores=regions.detect(rgb,model,evidence=ev,diagnostic=diagnostic)
        boxes=_calibration(rgb,cfg,found,res)
        bound=bool(cfg.relative_to_window and cfg.target_window and cfg.foreground_only and
                   (cfg.bench_region_tuple() or cfg.reward_boxes))
        if setting and not bound:
            res.notes.append('当前比例仅用于截图测试。运行时需绑定前台窗口、启用相对坐标并配置备战区，才会适配 UI。')
        res.notes.append('自动检测分  '+'    '.join(f'{n} {s:.2f}' if s is not None else
                         n+(' 卡间距拟合' if i==0 and found[0] else ' —')
                         for i,(n,s) in enumerate(zip(regions.NAMES,scores))))
        if found[3]:
            label=f'刷新  检 {scores[3]:.2f}' if scores[3] is not None else '刷新'
            res.add(found[3],label,BLUE,'above')
        elif (raw:=regions.predict(rgb,model).get(3) if diagnostic is None else diagnostic['refresh']):
            res.add(regions.scale_rect(raw[0],w,h),f'刷新候选  检 {raw[1]:.2f}',AMBER,'above')
            res.notes.append('刷新  检测到候选位置，按钮边缘复核未通过。')
        elif res.refresh_point:
            x,y=res.refresh_point
            res.add((max(0,x-9),max(0,y-9),min(w,x+10),min(h,y+10)),'刷新标定点 · 未检出',AMBER,'above')
        if not any(m.text.startswith('刷新') for m in res.marks):
            res.warnings.append('刷新按钮未检出')
        if boxes[4]:
            try:
                source,region=_source_region(rgb,cfg,boxes[4],cfg.money_region_tuple())
                reference = (cfg.calibration_size if isinstance(source, viewport.Scaled)
                             else (rgb.shape[1], rgb.shape[0]))
                regions.validate_money_width(region, cfg.follow_money_digits, reference)
                got=core.read_funds(source,region,cfg.follow_money_digits,
                                    live_preview._money(tuple(cfg.money_templates)),cfg.money_digit_threshold)
                res.add(boxes[4],f'资金 {got[0]}  匹 {got[1]:.3f}' if got else '资金未确认',TEAL if got else AMBER,'below')
            except (OSError,ValueError,cv2.error) as exc:
                res.add(boxes[4],'资金未确认',AMBER,'below')
                res.warnings.append('资金 '+str(exc))
        else:
            res.warnings.append('缺少资金框')
        if boxes[2]:
            try:
                _equipment(rgb,boxes[2],cfg,res)
            except (OSError,ValueError,cv2.error) as exc:
                res.warnings.append('装备 '+str(exc))
        else:
            res.warnings.append('缺少装备框')
        try:
            if diagnostic is None:
                _bench(rgb,cfg,res)
            else:
                _bench(rgb,cfg,res,diagnostic['reference'])
        except (OSError,ValueError,cv2.error) as exc:
            res.warnings.append('备战 '+str(exc))
        reward=_reward_box(rgb,boxes[0],ev)
        if reward:
            res.state='晋升奖励界面'
            res.add(reward,'晋升奖励 · 跳过普通选牌',BLUE)
            return res
        rising=kind=='normal' and game_ui.cards_rising(rgb,ev.percent)
        sliding=kind=='normal' and not rising and game_ui.cards_sliding(rgb,ev,(sf,freeze),alias_only=True)
        if rising or sliding:
            res.state='商店未确认'
            res.warnings.append(SHOP_SLIDING if sliding else CARDS_RISING)
            if (manual:=_boxes(cfg,w,h)[0]):
                res.notes.append('保留原商店标定框  '+str(manual))
                if sliding:
                    # The moving fit is unusable. Still flag a saved crop that
                    # could not contain the ordinary 90% row even at rest.
                    l,t,r,b=manual
                    resting=game_ui.Evidence(90,{},round(363*w/1920),ev.pitch,w)
                    if not resting.matches((l,t,r-l,b-t)):
                        res.shop_conflict=bound
                        res.warnings.append('已保存的商店框超出常规六格位置，请等商店停稳后核对标定。')
            return res
        if ev.percent and not _shop_matches(rgb,cfg,boxes[0],ev,bound):
            manual=_boxes(cfg,w,h)[0]
            if manual and cfg.game_ui_mode=='off':
                # With adaptation off, the engine reads the saved crop as-is.
                res.warnings.append('商店标定与卡间距不符，已关闭适配，图示使用原标定框，请核对。')
            elif manual:
                if kind!='normal' and ev.percent==90:
                    res.notes.append('商店位置尚未确认，图示按检测位置预览，请在六张卡停稳后核对。')
                else:
                    res.warnings.append('商店标定与卡间距不符，图示按检测位置预览。请等六张卡停稳后再截图，仍不符再重新标定。')
                    res.shop_conflict=bound
                res.notes.append('原商店标定框  '+str(manual))
            else:
                res.notes.append('商店使用六卡间距拟合位置，尚未写入标定。')
            if not manual or cfg.game_ui_mode!='off':
                boxes[0]=(max(0,ev.left),h-round(280*ev.pitch/218.6),min(w,round(ev.left+6*ev.pitch)),h)
        if boxes[0] and (ev.percent or kind=='normal'):
            _cards(rgb,boxes[0],cfg,res)
        else:
            res.warnings.append('未找到可分析的六格商店')
        if kind=='normal' and (not ev.percent or sum(m.lane=='card' for m in res.marks)!=6):
            res.state='商店未确认'
        elif kind=='normal' and _shop_opening(ev,freeze,sf,h):
            res.state='商店未确认'
            res.warnings.append(SHOP_OPENING)
        return res
    finally:
        game_ui.active.reset(token)


def render(rgb,res):
    """Keep the source aspect and original pixels. Position labels outside names."""
    h,w=rgb.shape[:2]
    width=max(w,1440)
    scale=width/w
    height=round(scale*h)
    unit=width/1920
    def px(n):return max(1,round(unit*n))
    @lru_cache(maxsize=16)
    def font(n,bold=False):
        folder=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
        return ImageFont.truetype(str(folder/('msyhbd.ttc' if bold else 'msyh.ttc')),px(n))
    title,normal=font(29,True),font(20)
    head=px(101)
    rows=[(AMBER,line) for line in res.warnings]+[('#c7d8e7',line) for line in res.notes]
    labels,rects=[],[]
    for m in res.marks:
        l,t,r,b=[round(v*scale) for v in m.box]
        r,b=max(l,r-1),max(t,b-1)
        t+=head
        b+=head
        rects.append(((l,t,r,b),m.color))
        chunks=m.text.split('\n')
        limit=max(px(50),r-l-px(8)) if m.lane in ('bench','coin','card') else px(235)
        fonts=[]
        for j,line in enumerate(chunks):
            size=15 if j else 19
            while size>12 and font(size).getlength(line)>limit:
                size-=1
            ff=font(size)
            if ff.getlength(line)>limit:
                line=line[:80]
                while line and ff.getlength(line+'…')>limit:
                    line=line[:-1]
                chunks[j]=line+'…'
            fonts.append(ff)
        if '\n'.join(chunks)!=m.text:
            group=next((title for title,lanes in GROUPS if m.lane in lanes),'标注')
            rows.append((m.color,group+'    '+m.text.replace('\n','   ')))
        tw=round(max(ff.getlength(line) for ff,line in zip(fonts,chunks)))+px(10)
        th=px(29 if len(chunks)==1 else 49)
        x=max(0,min(width-tw,(l+r-tw)//2))
        y={'bench':b-th,'coin':t-th-px(2),'above':t-th-px(4),
           'below':b+px(3),'card':t+px(51)}.get(m.lane,t)
        y=max(head,min(head+height-th,y))
        labels.append((x,y,tw,th,chunks,fonts,m.color))
    lines=[]
    for color,text in rows:
        for line in text.splitlines():
            while line:
                n=min(len(line),104)
                while n>1 and normal.getlength(line[:n])>width-px(70):
                    n-=1
                lines.append((color,line[:n]))
                line=line[n:]
    canvas=Image.new('RGB',(width,head+height+px(35)*len(lines)+px(38)),INK)
    photo=Image.fromarray(rgb)
    canvas.paste(photo if width==w else photo.resize((width,height),Image.Resampling.LANCZOS),(0,head))
    draw=ImageDraw.Draw(canvas)
    draw.text((px(30),px(12)),(res.origin or '截图测试')+'     /     '+res.headline(),font=title,fill='#ffffff')
    draw.text((width-px(30),px(18)),f'{w} × {h}    |    {game_ui.MODES[res.mode]}    |    只读',font=normal,anchor='ra',fill=TEAL)
    a,b=res.evidence.scores.values()
    draw.text((px(30),px(59)),f'卡间距拟合    90%  {a:.3f}     /     100%  {b:.3f}           匹  模板相似度      检  YOLO 置信度      黄框  待核对      分数不等于识别准确率',font=normal,fill='#c4d6e8')
    for rect,color in rects:
        draw.rectangle(rect,outline=INK,width=px(4))
        draw.rectangle(rect,outline=color,width=px(2))
    if res.refresh_point:
        x,y=(round(v*scale) for v in res.refresh_point)
        y+=head
        d=px(10)
        for color,thickness in ((INK,px(5)),(AMBER,px(2))):
            draw.line((x-d,y,x+d,y),fill=color,width=thickness)
            draw.line((x,y-d,x,y+d),fill=color,width=thickness)
    for x,y,tw,th,chunks,fonts,color in labels:
        draw.rounded_rectangle((x,y,x+tw,y+th),radius=px(4),fill=INK,outline=color,width=px(1))
        for j,(line,ff) in enumerate(zip(chunks,fonts)):
            draw.text((x+tw//2,y+px(14+21*j)),line,font=ff,anchor='mm',fill=color)
    for j,(color,line) in enumerate(lines):
        y=head+height+px(16)+j*px(35)
        draw.text((px(30),y),line,font=normal,fill=color)
    return canvas

