"""Read-only single-frame diagnostics. No game backend or input functions."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

import game_ui
import avatar_match
import coin_decision
import coin_probe
import core
import front_library
import fund_cycle
import purchase_plan
import reward_bench
import shop_prices
import shop_yolo

ASSETS = Path(__file__).parent / 'assets'


class Frame:
    def __init__(self, rgb):
        self.rgb = rgb

    def grab(self, box):
        x,y,w,h=box
        if x<0 or y<0 or w<1 or h<1 or x+w>self.rgb.shape[1] or y+h>self.rgb.shape[0]:
            raise ValueError("区域超出截图，请检查标定")
        return self.rgb[y:y+h,x:x+w]


@lru_cache(maxsize=3)
def _coins(paths):
    return core.load_templates(paths or sorted((ASSETS/'coin_templates').glob('*.png')))


@lru_cache(maxsize=3)
def _money(paths):
    return core.load_money_digit_templates(paths or sorted((ASSETS/'money_digits').glob('*.png')))


def _slots(values):
    return '  '.join(f'{i+1}·{value}' for i,value in enumerate(values))


def _shop(shot):
    items=[]
    for i,score in enumerate(shop_yolo.detect(shot)):
        x1,x2=(round(j*shot.shape[1]/6) for j in (i,i+1))
        price=shop_prices.price(shot,(x1+x2)//2)
        if score>=shop_yolo.THRESHOLD:
            name,_,ok=avatar_match.predict(shot[:,x1:x2],elite=True,skin=True)
            name=name if ok else '待核对'
        else:
            name='物品？' if price is not None else '空或未知'
        items.append(name+(f'({price})' if price is not None else ''))
    return _slots(items)


def _bench(frame,cfg):
    h,w=frame.rgb.shape[:2]
    layout=reward_bench.Layout((0,0),(w,h),tuple(map(tuple,cfg.reward_boxes)))
    import materials
    snap=layout.capture(frame).recognize(materials.library(front_library.load(),cfg))
    known={i:m.label.partition(' · ')[0] for i,m in snap.hits.items()}
    text=_slots([known.get(i,'空' if i in snap.empty else '有干员' if i in snap.occupied
                           else '待核对') for i in range(10)])
    return text,Counter(known.values()),snap


def _next(cfg,shot,amount,names,snap):
    if cfg.fund_cycle and amount is None:
        return "等待读数恢复，暂停购买和刷新"
    if len(snap.occupied)==10:
        return "备战已满，需结合购买记录核实能否三合一"
    if not snap.empty:
        return "未确认空位，请先复核备战区"
    enabled=cfg.enabled_template_indices()
    if not enabled:
        return "尚未启用购买模板"
    mode=fund_cycle.phase(None,amount,cfg.fund_low,cfg.fund_high) if cfg.fund_cycle else None
    prefix=f'按启动时的{fund_cycle.ROLES[mode]}组估算，' if mode else ''
    allowed=[]
    names_by_index={}
    counts={}
    ops=[]
    for i in enabled:
        minimum=cfg.template_min_funds[i] if i<len(cfg.template_min_funds) else 0
        if minimum and (amount is None or amount<minimum):
            continue
        if cfg.template_kind_at(i)=='operator':
            if mode and fund_cycle.role(cfg,i)!=mode:
                continue
            ops.append(i)
        label=cfg.template_names[i] if i<len(cfg.template_names) else ''
        names_by_index[i]=label or Path(cfg.templates[i]).stem
        counts[i]=names[names_by_index[i]]
        allowed.append(i)
    templates={i:core.load_template(cfg.templates[i]) for i in allowed}
    for i in ops:
        if i in templates:
            templates[i]=core.purchase_template(templates[i],fund_cycle.role(cfg,i)==fund_cycle.ECON)
    result=purchase_plan.Planner(ops).choose(shot,templates,allowed,counts,False,cfg.threshold)
    if result.score<cfg.threshold or result.template_index<0:
        return prefix+"未命中合格目标，刷新前需核对资金和购买限制"
    x,y=result.center
    price=shop_prices.price(shot,x)
    if amount is not None and price is not None and amount<price:
        return prefix+"命中目标但余额不足，暂缓购买"
    return (prefix+f"候选 {names_by_index[result.template_index]}，复核卡位与资金后再购买"
            f"（{cfg.region_left+x+cfg.offset_x}, {cfg.region_top+y+cfg.offset_y}）")


def inspect(rgb,cfg):
    """Report hints only. Screen history and live buying decisions stay in Engine."""
    if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("预览需要 RGB 游戏截图")
    mode=cfg.game_ui_mode
    setting=game_ui.profile(mode,game_ui.detect(rgb)) if mode!='off' else None
    token=game_ui.active.set(setting)
    try:
        return _inspect(rgb,cfg)
    finally:
        game_ui.active.reset(token)


def _inspect(rgb,cfg):
    frame=Frame(rgb)
    report=dict(shop="未标定",bench="未标定",coins="未标定",money="未标定",next="请检查商店区域")
    amount=snap=shot=None
    names=Counter()
    if cfg.money_region_tuple():
        try:
            got=core.read_funds(frame,cfg.money_region_tuple(),cfg.follow_money_digits,
                                _money(tuple(cfg.money_templates)),cfg.money_digit_threshold)
            amount=got[0] if got else None
            report['money']=f'{amount}（最低匹配分 {got[1]:.3f}）' if got else '未确认'
        except (OSError,ValueError) as exc:
            report['money']=str(exc)
    if cfg.coin_region_tuple():
        try:
            strip=frame.grab(cfg.coin_region_tuple())
            checks=coin_decision.inspect(strip,_coins(tuple(cfg.coin_templates)),cfg.coin_match_threshold)
            report['coins']=_slots(['待核验' if reason else '金币' if hit else '空'
                                    for _,hit,reason in checks])
        except (OSError,ValueError) as exc:
            report['coins']=str(exc)
    if cfg.bench_region_tuple() or cfg.reward_boxes:
        try:
            report['bench'],names,snap=_bench(frame,cfg)
        except (OSError,ValueError) as exc:
            report['bench']=str(exc)
    if cfg.region_tuple():
        try:
            shot=frame.grab(cfg.region_tuple())
            if core.reward_pending(shot):
                report.update(shop='晋升奖励界面',next='先核对晋升奖励与合成结果')
            elif not coin_probe.shop_visible(rgb):
                report.update(shop='未确认普通商店',next='等待商店画面恢复')
            else:
                report['shop']=_shop(shot)
                report['next']=(_next(cfg,shot,amount,names,snap) if snap is not None
                                else '先确认备战区标定及空位')
        except (OSError,ValueError) as exc:
            report['next']=str(exc)
    return report
