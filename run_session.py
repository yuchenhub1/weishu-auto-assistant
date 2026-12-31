"""State for a single run. Never trust stale quantities across F8 restarts."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import time
import html,base64
import re
import numpy as np
import cv2
import reward_bench as bench
import reward_flow as flow
import sale_identity
import pacts
import prts_catalog
import fund_cycle
import purchase_plan
import shop_prices

def validate(cfg):
    opt=cfg.strategy
    if not isinstance(opt,dict):
        raise ValueError('策略设置格式无效')
    targets=opt.get('targets',{})
    if not isinstance(targets,dict) or any(k not in pacts.NAMES or type(v)!=int or not 1<=v<=999 for k,v in targets.items()):
        raise ValueError('请选择有效的盟约并设置 1 到 999 的目标。')
    for key in ('reserve','limit'):
        n=opt.get(key,0)
        if type(n)!=int or not 0<=n<=99999:raise ValueError('资金保留和刷新上限必须是非负整数。')
    for key in ('recovery','samples','initial','last_chance'):
        if key in opt and type(opt[key])!=bool:raise ValueError('策略开关必须是布尔值。')
    if targets or opt.get('reserve') or opt.get('last_chance'):
        if not cfg.relative_to_window or not cfg.foreground_only or not cfg.target_window:
            raise ValueError('盟约和经济策略需要绑定游戏窗口、使用窗口相对坐标并开启前台限制。')
    if opt.get('reserve',0) and cfg.fund_cycle and opt['reserve']>=cfg.fund_low:
        raise ValueError('保留资金须低于经济组切换下限，否则无法进入攒钱阶段。')

def label(snap,i):
    hit=snap.hits.get(i)
    return sale_identity.canonical(hit.label) if hit and hit.votes>=8 else ''

def sample(root,reason,tiles,metadata):
    folder=Path(root)/'困难样本'
    folder.mkdir(exist_ok=True,parents=True)
    paths=sorted(folder.glob('case-*.html'))
    for old in paths[:-49]:
        if re.fullmatch(r'case-\d{20}\.html',old.name) and not old.is_symlink():
            old.unlink()
    path=folder/('case-'+datetime.now().strftime('%Y%m%d%H%M%S%f')+'.html')
    page=['<!doctype html><meta charset="utf-8"><title>识别异常</title>',
          '<style>body{background:#132333;color:#eff8ff;font:16px Microsoft YaHei;margin:32px}img{max-width:100%}h2{color:#8cdbde}</style>',
          '<h2>'+html.escape(reason)+'</h2>']
    page.extend('<p>'+html.escape(str(value))+'</p>' for value in metadata.values())
    for key,rgb in tiles.items():
        name={'bench':'备战区','money':'资金','shop':'商店','coins':'装备','name':'详情','pacts':'盟约'}.get(key,key)
        raw=cv2.imencode('.png',rgb[:,:,::-1])[1]
        page.append('<h3>'+html.escape(name)+'</h3><img src="data:image/png;base64,'+base64.b64encode(raw).decode()+'">')
    path.write_text(''.join(page),encoding='utf8')


class Session:
    def __init__(self,e,cfg,active,operators,labels,bodies):
        self.e=e
        self.cfg=cfg
        self.opt=cfg.strategy
        self.ops=set(operators)
        self.planner=purchase_plan.Planner(operators)
        self.names=list(labels)
        self.roles=[fund_cycle.role(cfg,j) for j in active]
        for j,body in bodies.items():
            if body.model_index is not None:
                self.names[j]=prts_catalog.entries()[body.model_index]['name']
        self.names=list(map(sale_identity.canonical,self.names))
        self.rank=[n.strip() for n in re.split('[,，、]',str(self.opt.get('priority',''))) if n.strip()]
        self.progress=pacts.Progress(self.opt.get('targets',{}))
        self.stats=Counter()
        self.mode='常规'
        self.action='等待商店'
        self.holdings='等待识别'
        self.reserve=self.opt.get('reserve',0)
        self.limit=self.opt.get('limit',0)
        self.refreshes=0
        self.last_attempt=False
        self.need_scan=True
        self.last_scan=0
        self.bad_money=0
        self.row=None
        self.selling=None
        self.slots={}
        self.ordinary=set()
        self.elites=set()
        self.pending=None
        self.merge_candidate=None
        self.new_slot=None
        self.promotion=None
        self.last_sample={}
        self.bound=bool(cfg.target_window and cfg.foreground_only and cfg.relative_to_window and
                        (cfg.bench_region_tuple() or cfg.reward_boxes))
        if self.progress.targets:
            covered={p for j in self.ops if not cfg.fund_cycle or self.roles[j]=='stack'
                     for p in pacts.stack_cards.PACT_GAINS.get(self.names[j],())}
            missing=set(self.progress.targets)-covered
            if not self.bound or missing:
                raise ValueError('请先标定备战区并启用能叠加目标的干员。未覆盖：'+'、'.join(sorted(missing)))
        if self.bound:
            import shop_recovery
            self.recovery=shop_recovery.Recovery()
        else:self.recovery=None

    def log_error(self,reason,kind='异常',panel=None):
        if not self.opt.get('samples',True) or not self.e.diagnostic_root or not self.bound:return
        if time.monotonic()-self.last_sample.get(kind,-1e6)<8:return
        try:
            e,cfg=self.e,self.cfg
            if e._stop_event.is_set() or not e.backend.is_foreground(cfg.target_window):return
            layout=e._reward_layout(cfg)
            tiles={}
            if panel is not None:
                h,w=panel.shape[:2]
                tiles['name']=panel[round(.24*h):round(.37*h),:round(.30*w)].copy()
            else:
                for key,box in [('shop',cfg.region_tuple()),('money',cfg.money_region_tuple()),
                                ('bench',cfg.bench_region_tuple()),('coins',cfg.coin_region_tuple())]:
                    if not box or not e._reward_guard(cfg,layout):continue
                    x,y,w,h=box
                    if 0<=x<x+w<=layout.size[0] and 0<=y<y+h<=layout.size[1]:
                        tiles[key]=e.backend.grab((x+layout.origin[0],y+layout.origin[1],w,h))
                if '盟约' in reason:
                    tiles['pacts']=e.backend.grab((*layout.point(0,70),layout.size[0],round(layout.size[1]/9)))
            if tiles and e._reward_guard(cfg,layout):
                sample(e.diagnostic_root,reason,tiles,{'action':self.action,'held':self.holdings,'mode':self.mode})
                self.last_sample[kind]=time.monotonic()
                e._log('已保存本机困难样本：'+kind)
        except Exception as exc:self.e._log('记录困难样本失败：'+str(exc))

    def scan(self,layout):
        if not self.progress.targets or not (self.need_scan or time.monotonic()-self.last_scan>15):
            return False
        self.action='核对盟约层数'
        todo={k for k,v in self.progress.targets.items() if self.progress.values.get(k,-1)<v}
        actual=pacts.scan(self.e,self.cfg,layout,todo)
        missing=todo-actual.keys()
        if missing or any(actual[k]<self.progress.values.get(k,0) for k in todo):
            raise RuntimeError('盟约层数未确认或回退，暂停购买。请检查顶部显示：'+'、'.join(sorted(missing or todo)))
        # scan() already checked two independent captures at each position.
        self.progress.values.update({k:actual[k] for k in todo})
        self.e._log('盟约进度 '+ '、'.join(f'{k} {self.progress.values[k]}/{v}' for k,v in self.progress.targets.items()))
        if all(self.progress.values[k]>=v for k,v in self.progress.targets.items()):
            self.e.request_stop('所有指定盟约已达标')
        self.last_scan=time.monotonic()
        self.need_scan=False
        return True

    def filter(self,allowed):
        if not self.progress.targets:return list(allowed)
        return [i for i in allowed if i not in self.ops or self.roles[i]=='economy' or self.progress.weight(self.names[i])]

    def priority(self,i):
        name=self.names[i]
        if self.roles[i]=='economy':
            return 10+len(self.rank)-self.rank.index(name) if name in self.rank else 0
        return self.progress.weight(name)

    def count(self):
        held=Counter(self.slots[i] for i in self.ordinary if i in self.slots)
        return {i:held[self.names[i]] for i in self.ops}

    def status(self):
        self.holdings='、'.join(f'{n}×{v}' for n,v in Counter(self.slots.values()).items()) or '空'
        if self.elites:self.holdings+='（含精锐 '+str(len(self.elites))+'）'
        if self.slots.keys()-self.ordinary-self.elites:
            self.holdings+='  保护 '+str(len(self.slots.keys()-self.ordinary-self.elites))+' 格'

    def record(self,row):
        self.row=row
        self.slots={i:label(row,i) or self.slots.get(i,'未知') for i in row.occupied}
        self.ordinary.intersection_update(row.occupied)
        self.elites.intersection_update(row.occupied)
        self.status()

    def stable(self,layout,observed=None):
        e=self.e
        prev=self.row
        for _ in range(5):
            if not e._reward_guard(self.cfg,layout):raise InterruptedError('停止核对备战区')
            if observed is not None:
                snap=observed.recognize(e.front_library,prev,e._stop_event.is_set)
                observed=None
            else:
                snap=e._recognize_bench(layout,prev)
            if (prev is not None and prev.occupied==snap.occupied and prev.empty==snap.empty
                    and np.std(snap.gray)>10 and bench.same_units(prev,snap)):
                return snap
            prev=snap
            if e._stop_event.wait(.09):raise InterruptedError('停止核对备战区')
        raise RuntimeError('备战区格位不稳定，已停止。')

    def reconcile(self,layout,frame=None):
        if not self.bound or not self.ops:return
        # Refreshes cannot change inventory. Reuse the observed crop for the first full match.
        quick=None
        if self.row is not None:
            quick=layout.capture(frame if frame is not None else self.e.backend)
            if quick.occupied==self.row.occupied and quick.empty==self.row.empty and bench.same_units(self.row,quick):
                return
        snap=self.stable(layout,quick)
        if self.row is None:
            self.record(snap)
            if self.opt.get('initial',False):
                self.ordinary={i for i in snap.occupied if label(snap,i)}
            self.status()
            self.e._log('起始备战区：'+self.holdings)
            return
        if self.row.occupied!=snap.occupied or not bench.same_units(self.row,snap):
            raise RuntimeError('备战区与购买和出售记录不符，可能发生手动调整，暂停清仓和购买。')
        self.record(snap)

    def prepare_purchase(self,j,history):
        """Bind a possible automatic merge to this click, never to cleanup rights."""
        self.merge_candidate=None
        if self.row is None or j not in self.ops:return
        name=self.names[j]
        pair=frozenset(i for i,n in self.slots.items() if n==name)
        if len(pair)<2 or pair<=self.ordinary:return
        if (len(pair)!=2 or pair & self.elites or not history
                or self.row.occupied|self.row.empty != flow.ALL
                or any(label(self.row,i)!=name or self.row.hits[i].votes<9 for i in pair)
                or len({self.row.hits[i].id for i in pair})!=1):
            raise RuntimeError(f'无法核对已有的同名干员「{name}」，未点击购买。')
        self.merge_candidate=(j,pair,history)
        positions='、'.join(str(i+1) for i in sorted(pair))
        self.e._log(f'购买前核对「{name}」第 {positions} 格，仅跟踪本次合成，保留原牌清仓保护。')

    def buy(self,j,layout,region):
        """Require visible inventory evidence before resuming the refresh loop."""
        if j not in self.ops:
            # An equipment purchase can also change the shop. Do not infer an operator.
            return
        self.need_scan=bool(self.progress.weight(self.names[j]))
        if not self.bound:return
        e=self.e
        start=self.row
        self.pending=j
        self.promotion=None
        import core
        prev=None
        for _ in range(14):
            if e._stop_event.wait(.095) or not e._reward_guard(self.cfg,layout):return
            if core.find_reward_option_centers(e.backend.grab(region)):
                if not self.cfg.reward_enabled:raise RuntimeError('出现晋升奖励，请启用奖励处理。')
                return
            snap=e._recognize_bench(layout,start)
            k=bench.added(start,snap)
            if self.count().get(j,0)>=2 or self.merge_candidate is not None:
                # Never treat a transient third unit as a settled purchase.
                continue
            if k is not None and prev is not None and k==bench.added(start,prev) and bench.same_units(prev,snap):
                name=label(snap,k)
                if name and name!=self.names[j]:
                    raise RuntimeError('新干员与购买目标姓名不一致，已停止。请核对卡片名称。')
                self.slots[k]=name or self.names[j]
                self.ordinary.add(k)
                self.new_slot=k
                self.record(snap)
                self.refreshes=0
                self.stats['购买']+=1
                self.pending=None
                self.merge_candidate=None
                self.planner.confirmed()
                self.e._log('已确认购买 '+self.names[j]+'，备战区 '+self.holdings)
                return
            prev=snap
        raise RuntimeError('未确认购入或晋升，已停止，避免重复点击。')

    def root_merge(self,after,history=None):
        if self.pending is None or self.row is None:return
        signal=flow.promoted(self.row,after)
        if not signal or label(after,signal[0])!=self.names[self.pending]:
            raise RuntimeError('本次合成与购买记录不一致，已暂停，未出售。')
        if signal[1]-self.ordinary:
            # Both the tracked row and the independent capture immediately before
            # the click must identify the exact same pair and promoted slot.
            candidate=self.merge_candidate
            if (not candidate or candidate[:2]!=(self.pending,signal[1])
                    or history is not candidate[2] or signal[1] & self.elites
                    or flow.promoted(history.initial,after)!=signal):
                raise RuntimeError('启动前同名干员与本次购买、合成记录不符，暂停处理，未出售。')
            self.e._log(f'已确认本次购买触发「{self.names[self.pending]}」合成，精锐在第 {signal[0]+1} 格。')
        self.merge(after,*signal)
        self.merge_candidate=None
        self.refreshes=0
        self.promotion=(self.pending,signal[0])
        self.pending=None
        self.stats['购买']+=1
        self.planner.confirmed()

    def merge(self,after,slot,pair):
        self.ordinary.difference_update(pair)
        self.elites.difference_update(pair)
        self.elites.add(slot)
        self.ordinary.discard(slot)
        self.stats['合成']+=1
        self.record(after)

    def reward(self,before,after,slot,merged):
        if merged:
            pair=flow.promoted(before,after)[1]
            if pair-self.ordinary:
                raise RuntimeError('奖励合成涉及未确认的旧格，暂停出售。')
            self.merge(after,slot,pair)
        else:
            self.ordinary.add(slot)
            self.record(after)
        self.stats['奖励']+=1
        self.refreshes=0
        self.need_scan=True

    def sold(self,index,after,reward=False):
        self.stats['出售']+=1
        if reward:self.stats['奖励出售']+=1
        self.e._fund_guard.sale()
        self.slots.pop(index,None)
        self.ordinary.discard(index)
        self.elites.discard(index)
        if after is not None:self.record(after)
        self.status()

    def verify(self,layout,name):
        e=self.e
        if not name or name=='未知' or not layout:raise RuntimeError('无法确定预期姓名，未出售。')
        expected=sale_identity.canonical(name)
        self.action='核对左侧详情姓名 '+expected
        streak=0
        for _ in range(6):
            if not e._reward_guard(self.cfg,layout):raise InterruptedError('停止出售')
            full=e.backend.grab((*layout.origin,*layout.size))
            info=sale_identity.inspect(full)
            if info.name and info.name!=expected:break
            streak=streak+1 if info.name==expected else 0
            if streak>=2:
                if not e._reward_guard(self.cfg,layout):raise InterruptedError('停止出售')
                e._log('左侧姓名已连续确认：'+expected)
                return
            if e._stop_event.wait(.075):raise InterruptedError('停止出售')
        why=f'左侧姓名核验未通过，预计 {expected}，看到 {info.name or "未识别"}，未出售。'
        self.log_error(why,'姓名',full)
        raise RuntimeError(why)

    def choose(self,shot,templates,indices,counts,full,funds,last=False):
        import core
        eligible=list(indices)
        rank={i:self.priority(i) for i in eligible}
        while eligible:
            match=self.planner.choose(shot,templates,eligible,counts,full,self.cfg.threshold,rank)
            if match.score<self.cfg.threshold or match.template_index<0:
                break
            cost=shop_prices.price(shot,match.center[0])
            if self.reserve or last:
                if cost is None or funds is None or funds-cost<self.reserve:
                    eligible.remove(match.template_index)
                    continue
            elif funds is not None and cost is not None and cost>funds:
                eligible.remove(match.template_index)
                continue
            return match,cost
        return core.MatchResult(),None
