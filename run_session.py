"""State for a single run. Never trust stale quantities across F8 restarts."""
from collections import Counter
from pathlib import Path
from datetime import datetime,timedelta
from threading import Lock
import time
import html,base64
import re
import numpy as np
import cv2
import bench_status
import reward_bench as bench
import reward_flow as flow
import sale_identity
import sale_wait
import pacts
import prts_catalog
import fund_cycle
import purchase_plan
import shop_prices
import slot_protection

def validate(cfg):
    opt=cfg.strategy
    if not isinstance(opt,dict):
        raise ValueError('策略设置格式无效')
    slot_protection.numbers(opt)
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

_SAMPLE_COUNT = 50
_SAMPLE_BYTES = 128 * 1024**2
_SAMPLE_LOCK = Lock()
_SAMPLE_HEADER = '<!doctype html><!-- local-difficult-sample-v1 -->'
_LEGACY_HEADER = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width,initial-scale=1">'
                  '<title>识别异常 · ').encode('utf8')


def _owned_sample(path):
    if (not re.fullmatch(r'case-[0-9]{20}\.html', path.name)
            or path.is_symlink() or not path.is_file()):
        return False
    with path.open('rb') as f:
        prefix = f.read(512)
    # 旧版没有专用标记，只有同时具备固定标题和样式的旧报告才参与轮换。
    return (prefix.startswith(_SAMPLE_HEADER.encode('ascii'))
            or (prefix.startswith(_LEGACY_HEADER)
                and b'</title><style>' in prefix and b'body{background:#102131;color:#eff8ff' in prefix))


def _store_sample(root, stamp, data):
    if len(data) > _SAMPLE_BYTES or _SAMPLE_COUNT < 1:
        raise OSError('异常样本超过本机容量上限')
    folder=Path(root)/'困难样本'
    if folder.is_symlink() or folder.is_junction():
        raise OSError('异常样本目录不能是链接')
    folder.mkdir(exist_ok=True,parents=True)
    if folder.is_symlink() or folder.is_junction():
        raise OSError('异常样本目录不能是链接')
    # Several reports can share a Windows clock tick. Keep the sortable format.
    paths=sorted(f for f in folder.glob('case-*.html') if _owned_sample(f))
    if paths:
        try:
            last=datetime.strptime(paths[-1].stem[5:],'%Y%m%d%H%M%S%f')
            if timedelta(0)<=last-stamp<timedelta(seconds=1):
                stamp=last+timedelta(microseconds=1)
        except ValueError:
            pass
    count = len(paths) + 1
    size = sum(old.stat().st_size for old in paths) + len(data)
    while True:
        path=folder/('case-'+stamp.strftime('%Y%m%d%H%M%S%f')+'.html')
        try:
            handle = path.open('xb')
            break
        except FileExistsError:
            stamp+=timedelta(microseconds=1)
    try:
        # 先完成本次写入，磁盘或编码错误不会提前删除历史记录。
        with handle:
            handle.write(data)
        for old in paths:
            if count <= _SAMPLE_COUNT and size <= _SAMPLE_BYTES:
                break
            if not _owned_sample(old):
                continue
            length = old.stat().st_size
            old.unlink()
            count -= 1
            size -= length
        if count > _SAMPLE_COUNT or size > _SAMPLE_BYTES:
            raise OSError('无法清理旧异常样本')
    except OSError:
        path.unlink(missing_ok=True)
        raise


def sample(root,reason,tiles,metadata):
    stamp=datetime.now()
    # 仅按报错内容归类，沿用已有局部截图，首图优先展示相关区域。
    groups=[
        ('姓名核对','name',('姓名','详情姓名')),
        ('盟约目标','pacts',('盟约',)),
        ('装备与金币','coins',('金币','投币','装备槽','拖币')),
        ('资金读数','money',('资金','金额','余额','读数')),
        ('晋升与奖励','bench',('精锐','领奖','奖励','合成','晋升')),
        ('出售核对','bench',('出售','卖出','清仓')),
        ('备战区','bench',('备战','格位','满员')),
        ('商店与刷新','shop',('商店','刷新','购买','卡面','卡牌'))]
    category,first=next(((name,key) for name,key,words in groups
                         if (key=='name' and key in tiles) or any(w in reason for w in words)),
                        ('其他异常',''))
    page=[_SAMPLE_HEADER, '<html lang="zh-CN"><meta charset="utf-8">',
          '<meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>识别异常 · '+category+'</title>',
          '''<style>
          body{background:#102131;color:#eff8ff;font:16px/1.55 "Microsoft YaHei",sans-serif;
          max-width:1480px;margin:28px auto;padding:0 4vw;overflow-wrap:anywhere}
          h2{font-size:22px;margin:8px 0 16px;white-space:pre-wrap}strong{color:#8cdbde}
          time,small,dt{color:#b4cbdc}time{margin-left:20px}small{font-weight:400;margin-left:14px}
          dl{display:flex;flex-wrap:wrap;gap:8px 28px}dd{margin:0}article{margin:24px 0}
          h3{font-size:17px;margin-bottom:8px}figure{overflow:auto;margin:0;background:#091726}
          img{display:block;image-rendering:pixelated}
          </style><body>''',
          '<strong>'+category+'</strong><time>'+stamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]+'</time>',
          '<h2>'+html.escape(reason)+'</h2><dl>']
    labels={'action':'当时操作','held':'备战区记录','mode':'运行模式'}
    for key,value in metadata.items():
        page.append('<div><dt>'+html.escape(str(labels.get(key,key)))+'</dt><dd>'+
                    html.escape(str(value))+'</dd></div>')
    page.append('</dl>')
    names={'bench':'备战区','money':'资金','shop':'商店','coins':'装备栏','name':'详情姓名','pacts':'盟约'}
    for key in sorted(tiles,key=lambda k:k!=first):
        rgb=tiles[key]
        name=html.escape(str(names.get(key,key)))
        h,w=rgb.shape[:2]
        scale=4 if w<=120 else 2 if w<=480 else 1
        ok, raw = cv2.imencode('.png',rgb[:,:,::-1])
        if not ok:
            raise OSError('异常样本图片编码失败')
        caption=f'{w} × {h} 像素 · '+('原图大小' if scale==1 else f'放大 {scale} 倍')
        page.append(f'<article><h3>{name}<small>{caption}</small></h3><figure>'
                    f'<img alt="{name}" width="{w*scale}" src="data:image/png;base64,'+
                    base64.b64encode(raw).decode()+'"></figure></article>')
    page.append('</body></html>')
    data = ''.join(page).encode('utf8')
    with _SAMPLE_LOCK:
        _store_sample(root, stamp, data)


class Session:
    def __init__(self,e,cfg,active,operators,labels,bodies):
        self.e=e
        self.cfg=cfg
        self.opt=cfg.strategy
        self.ops=set(operators)
        self.planner=purchase_plan.Planner(operators)
        self.names=list(labels)
        # Retain saved assignments in the config, but a disabled cycle cannot
        # bypass pact targets or give an old economic card a higher priority.
        self.roles=[fund_cycle.role(cfg,j) if cfg.fund_cycle else 'none' for j in active]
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
        # Ordinary/elite describes inventory, not permission to sell. A card in
        # a protected position can still contribute to a confirmed promotion.
        self._fixed_protection=slot_protection.indices(cfg)
        self.protected=set(self._fixed_protection)
        self.kept_rewards=set()
        self.purchased_slots=set()
        self._models={}
        self._prepared_purchase=None
        self.ordinary=set()
        self.elites=set()
        self.pending=None
        self.merge_candidate=None
        self.new_slot=None
        self.promotion=None
        self.last_sample={}
        self.bound=bool(cfg.target_window and cfg.foreground_only and cfg.relative_to_window and
                        (cfg.bench_region_tuple() or cfg.reward_boxes))
        self._sample_window=None
        if self.bound and self.opt.get('samples',True):
            # Never adopt a moved window as the new baseline after an error.
            # If F8 starts in the background, wait for a normal guarded frame.
            try:
                if e.backend.is_foreground(cfg.target_window):
                    self._sample_window=(e.backend,cfg.target_window,e._reward_layout(cfg))
            except (RuntimeError,ValueError,OSError,AttributeError):
                pass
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
        if self.protected:
            positions='、'.join(str(i+1) for i in sorted(self.protected))
            self.e._log(f'备战区第 {positions} 格已保护，跳过自动出售和投币。')

    def log_error(self,reason,kind='异常',panel=None,*,source_layout=None):
        if not self.opt.get('samples',True) or not self.e.diagnostic_root or not self._sample_window:return
        if time.monotonic()-self.last_sample.get(kind,-1e6)<8:return
        try:
            e,cfg=self.e,self.cfg
            backend,title,layout=self._sample_window
            def current():
                return (not e._stop_event.is_set() and e.backend is backend and cfg.target_window==title
                        and backend.is_foreground(title) and backend.client_origin(title)==layout.origin
                        and backend.client_size(title)==layout.size and e._reward_guard(cfg,layout))
            if not current():return
            tiles={}
            if panel is not None:
                w,h=layout.size
                if source_layout!=layout or panel.shape!=(h,w,3) or panel.dtype!=np.uint8:return
                tiles['name']=panel[round(.24*h):round(.37*h),:round(.30*w)].copy()
            else:
                boxes=[('shop',cfg.region_tuple()),('money',cfg.money_region_tuple()),
                       ('bench',cfg.bench_region_tuple()),('coins',cfg.coin_region_tuple())]
                if '盟约' in reason:
                    width,height=layout.size
                    boxes.append(('pacts',(0,round(70*height/1080),width,round(height/9))))
                for key,box in boxes:
                    if not box:continue
                    x,y,w,h=box
                    if 0<=x<x+w<=layout.size[0] and 0<=y<y+h<=layout.size[1]:
                        if not current():return
                        image=backend.grab((x+layout.origin[0],y+layout.origin[1],w,h))
                        if not current() or image.shape!=(h,w,3) or image.dtype!=np.uint8:return
                        tiles[key]=image.copy()
            if tiles and current():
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
        kept=(self.slots.keys()-self.ordinary-self.elites) | (self.protected & self.slots.keys())
        if kept:self.holdings+='  保护 '+str(len(kept))+' 格'
        self.e.bench_status=bench_status.snapshot(self)

    def _changed_slots(self,row):
        """Preserve the last model across a weak frame, never across a replacement."""
        if self.row is None:return set()
        changed=set()
        for i in self.row.occupied & row.occupied:
            hit=row.hits.get(i)
            old=self.slots.get(i)
            if hit and i in self._models and hit.id!=self._models[i]:
                changed.add(i)
            elif hit and old not in (None,'未知','') and label(row,i) not in ('',old):
                changed.add(i)
            elif ((not hit or i not in self.row.hits)
                  and not bench.appearance(self.row,row,i) and not bench.partial_match(self.row,row,i)):
                changed.add(i)
        return changed

    def check_inventory(self,row):
        """Require continuity with the ledger, even if two new captures agree."""
        if self.row is not None and (self.row.occupied!=row.occupied or self._changed_slots(row)):
            raise RuntimeError('备战区与购买和出售记录不符，可能发生手动调整，暂停清仓和购买。')

    def record(self,row):
        changed=self._changed_slots(row)
        retained=row.occupied-changed
        self.slots={i:label(row,i) or (self.slots.get(i,'未知') if i in retained else '未知')
                    for i in row.occupied}
        self._models={i:row.hits[i].id if i in row.hits else self._models[i] for i in row.occupied
                      if i in row.hits or (i in retained and i in self._models)}
        self.row=row
        self.ordinary.intersection_update(retained)
        self.elites.intersection_update(retained)
        self.purchased_slots.intersection_update(retained)
        # Fixed slots survive even when vacant. Other protections expire with
        # the corresponding verified elite or unmerged reward.
        self.kept_rewards.intersection_update(self.ordinary)
        self.protected.intersection_update(self.elites | self.kept_rewards | self._fixed_protection)
        self.protected.update(self._fixed_protection)
        if self.new_slot not in self.ordinary:self.new_slot=None
        if self.promotion and self.promotion[1] not in self.elites:self.promotion=None
        self.status()

    def record_initial(self,row):
        """Startup permission covers enabled targets only, including at a reward screen."""
        first=self.row is None
        self.record(row)
        if first and self.opt.get('initial') is True:
            targets={self.names[j] for j in self.ops if self.names[j] not in ('','未知')
                     and (not self.cfg.fund_cycle or self.roles[j] in (fund_cycle.ECON,fund_cycle.STACK))}
            self.ordinary={i for i in row.occupied if label(row,i) in targets}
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
        if (self._sample_window is None and self.bound and self.opt.get('samples',True)
                and layout is not None and self.e._reward_guard(self.cfg,layout)):
            self._sample_window=(self.e.backend,self.cfg.target_window,layout)
        if not self.bound or not self.ops:return
        # Refreshes cannot change inventory. Reuse the observed crop for the first full match.
        quick=None
        if self.row is not None:
            quick=layout.capture(frame if frame is not None else self.e.backend)
            if quick.occupied==self.row.occupied and quick.empty==self.row.empty and bench.same_units(self.row,quick):
                # Return only a fresh, unclassified observation. Never expose the
                # session's mutable identity ledger as a pre-purchase snapshot.
                return quick
        snap=self.stable(layout,quick)
        if self.row is None:
            self.record_initial(snap)
            self.e._log('起始备战区：'+self.holdings)
            return
        self.check_inventory(snap)
        self.record(snap)

    def prepare_purchase(self,j,history):
        """Bind a possible automatic merge to this click, never to cleanup rights."""
        self.merge_candidate=None
        self._prepared_purchase=None
        if self.row is None or j not in self.ops:return
        name=self.names[j]
        pair=frozenset(i for i,n in self.slots.items() if n==name)
        if len(pair)<2:
            if history is not None:
                self._prepared_purchase=(j,history,len(history.frames))
            return
        if pair<=self.ordinary:
            # Permission to clear ordinary cards is not evidence of a unique
            # merge. Do not buy into a triple or two conflicting appearances.
            models={self._models[i] for i in pair if i in self._models}
            if len(pair)!=2 or len(models)>1:
                raise RuntimeError(f'同名干员「{name}」数量或外观有冲突，未点击购买。')
            return
        if (len(pair)!=2 or pair & self.elites or not history
                or self.row.occupied|self.row.empty != flow.ALL
                or any(label(self.row,i)!=name or self.row.hits[i].votes<9 for i in pair)
                or len({self.row.hits[i].id for i in pair})!=1):
            raise RuntimeError(f'无法核对已有的同名干员「{name}」，未点击购买。')
        self.merge_candidate=(j,pair,history)
        positions='、'.join(str(i+1) for i in sorted(pair))
        self.e._log(f'购买前核对「{name}」第 {positions} 格，仅跟踪本次合成，保留原牌清仓保护。')

    def _early_added(self,prepared,j,layout,live,slot):
        """Use one post-click frame only alongside an independent live confirmation."""
        if (not prepared or prepared[0]!=j or self.names[j] in ('','未知')
                or label(live,slot)!=self.names[j]):return None
        _,history,prior_count=prepared
        if (history is not self.e._purchase or not history.valid(layout)
                or len(history.frames)<=prior_count or not flow.stable_pair(self.row,history.initial)
                or self.row.occupied|self.row.empty!=flow.ALL):
            return None
        raw=history.frames[-1]
        if (raw is live or np.shares_memory(raw.gray,live.gray) or slot not in raw.occupied
                or raw.occupied!=live.occupied or raw.empty!=live.empty
                or raw.occupied|raw.empty!=flow.ALL):
            return None
        # The original observations remain available unchanged to the merge handler.
        from dataclasses import replace
        early=replace(raw,hits=dict(raw.hits)).recognize(
            self.e.front_library,self.row,self.e._stop_event.is_set)
        if label(early,slot)==self.names[j] and flow.stable_pair(early,live):
            return early
        return None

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
        self.new_slot=None
        self.promotion=None
        prepared,self._prepared_purchase=self._prepared_purchase,None
        merging=self.count().get(j,0)>=2 or self.merge_candidate is not None
        import core
        prev=None
        for attempt, delay in enumerate(sale_wait.feedback_delays(14,.095)):
            if e._stop_event.wait(delay) or not e._reward_guard(self.cfg,layout):return
            if core.reward_pending(e.backend.grab(region)):
                if not e._reward_guard(self.cfg,layout):return
                if not self.cfg.reward_enabled:raise RuntimeError('出现晋升奖励，请启用奖励处理。')
                return
            snap=e._recognize_bench(layout,start)
            k=bench.added(start,snap)
            if merging:
                # Never treat a transient third unit as a settled purchase.
                continue
            if attempt==0 and k is not None:
                prev=self._early_added(prepared,j,layout,snap,k)
            if k is not None and prev is not None and k==bench.added(start,prev) and bench.same_units(prev,snap):
                name=label(snap,k)
                if any(n and n!=self.names[j] for n in (name,label(prev,k))):
                    raise RuntimeError('新干员与购买目标姓名不一致，已停止。请核对卡片名称。')
                if attempt>=14 and (not name or name=='未知' or label(prev,k)!=name):
                    # A late unrelated change must not give us cleanup rights.
                    prev=snap
                    continue
                if self._changed_slots(snap):
                    raise RuntimeError('购买前后备战区原有干员发生变化，未确认购入。')
                if e._stop_event.is_set() or not e._reward_guard(self.cfg,layout):return
                self.slots[k]=name or self.names[j]
                self.ordinary.add(k)
                self.purchased_slots.add(k)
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
        if not signal or label(after,signal[0])!=self.names[self.pending] or self._changed_slots(after):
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
        self.merge(after,*signal,purchased=True)
        self.merge_candidate=None
        self.refreshes=0
        self.promotion=(self.pending,signal[0])
        self.pending=None
        self.stats['购买']+=1
        self.planner.confirmed()

    def merge(self,after,slot,pair,*,purchased=False):
        # Retaining an unmerged reward is independent of the target card's
        # elite-sale policy. Only explicit slot locks pass to a new elite.
        self.protected.difference_update((pair & self.kept_rewards) - self._fixed_protection)
        self.kept_rewards.difference_update(pair)
        if any(slot_protection.is_protected(self.cfg,i,self) for i in pair):
            self.protected.add(slot)
            self.e._log(f'合成涉及保护格，本轮继续保护第 {slot+1} 格的精锐，不出售或投币。')
        self.purchased_slots.difference_update(pair)
        if purchased:self.purchased_slots.add(slot)
        self.ordinary.difference_update(pair)
        self.elites.difference_update(pair)
        self.elites.add(slot)
        self.ordinary.discard(slot)
        self.stats['合成']+=1
        self.record(after)

    def reward(self,before,after,slot,merged):
        # An old card temporarily hidden by a reward animation must not become
        # a newly acquired, saleable card when it reappears.
        self.check_inventory(before)
        if flow.candidate(before,after)!=(slot,merged) or self._changed_slots(after):
            raise RuntimeError('奖励格位与备战区变化不符，未出售。')
        if merged:
            pair=flow.promoted(before,after)[1]
            if pair-self.ordinary:
                raise RuntimeError('奖励合成涉及未确认的旧格，暂停出售。')
            self.merge(after,slot,pair)
        else:
            self.ordinary.add(slot)
            if not self.cfg.reward_auto_sell:
                self.kept_rewards.add(slot)
                self.protected.add(slot)
            self.record(after)
        self.stats['奖励']+=1
        self.refreshes=0
        self.need_scan=True

    def sold(self,index,after,reward=False):
        slot_protection.require_unprotected(self.cfg,index,'出售',self)
        self.stats['出售']+=1
        if reward:self.stats['奖励出售']+=1
        self.e._fund_guard.sale()
        self.slots.pop(index,None)
        self.purchased_slots.discard(index)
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
            if not e._reward_guard(self.cfg,layout):raise InterruptedError('停止出售')
            info=sale_identity.inspect(full)
            if info.name and info.name!=expected:break
            streak=streak+1 if info.name==expected else 0
            if streak>=2:
                if not e._reward_guard(self.cfg,layout):raise InterruptedError('停止出售')
                e._log('左侧姓名已连续确认：'+expected)
                return
            if e._stop_event.wait(.075):raise InterruptedError('停止出售')
        why=f'左侧姓名核验未通过，预计 {expected}，看到 {info.name or "未识别"}，未出售。'
        self.log_error(why,'姓名',full,source_layout=layout)
        raise RuntimeError(why)

    def choose(self,shot,templates,indices,counts,full,funds,last=False):
        import core
        import shop_slots
        eligible=list(indices)
        rank={i:self.priority(i) for i in eligible}
        prepared={}
        replacements={}
        costs={}
        require_price=bool(self.reserve or last)
        while eligible:
            match=self.planner.choose(shot,templates,eligible,counts,full,self.cfg.threshold,
                                      rank,prepared,replacements)
            if match.score<self.cfg.threshold or match.template_index<0:
                break
            i=match.template_index
            if i in replacements:
                return match,costs[i]
            cost=shop_prices.price(shot,match.center[0])
            if funds is None:
                if require_price:
                    break
                return match,cost
            if cost is not None and funds-cost>=self.reserve:
                return match,cost

            # Reject only this slot. A discounted or unobscured copy can still
            # qualify, but it must beat the other candidates at its own score.
            if isinstance(shot,np.ndarray) and i<len(templates):
                for other in shop_slots.alternatives(shot,templates[i],match,prepared,self.cfg.threshold):
                    price=shop_prices.price(shot,other.center[0])
                    if price is not None and funds-price>=self.reserve:
                        replacements[i]=other
                        costs[i]=price
                        break
            if i not in replacements:
                if cost is None and not require_price:
                    return match,None
                eligible.remove(i)
        return core.MatchResult(),None
