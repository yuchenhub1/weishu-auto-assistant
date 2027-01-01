"""Two-threshold purchase strategy. Operates only on active, explicitly grouped cards."""
from collections import Counter
from pathlib import Path
import time
import numpy as np
import reward_bench as bench
import reward_flow
import coin_credit
import coin_feedback
import sale_wait
import coin_probe
import coin_vision
import prts_catalog
import slot_protection
import viewport

ECON='economy'
STACK='stack'
ROLES={'none':'不参与', ECON:'经济', STACK:'叠层'}


def role(cfg,index):
    return cfg.template_roles[index] if index<len(cfg.template_roles) else 'none'


def phase(current,funds,low,high):
    if funds is None:
        return None
    if funds < low:
        return ECON
    if funds > high:
        return STACK
    return current or STACK


def validate(cfg):
    if not cfg.fund_cycle:
        return
    if not (type(cfg.fund_low) is int and type(cfg.fund_high) is int
            and 0<cfg.fund_low<cfg.fund_high<=9999):
        raise ValueError('资金切换要求 0 < 下限 X < 上限 Y ≤ 9999。')
    if not cfg.target_window.strip() or not cfg.foreground_only or not cfg.relative_to_window:
        raise ValueError('资金切换请设置游戏窗口，勾选前台限制和窗口相对坐标。')
    if not cfg.reward_enabled or cfg.hit_clicks!=2:
        raise ValueError('资金切换需要开启晋升奖励处理，命中后点两次以完成购买。')
    seen=set()
    assigned={}
    for i in cfg.enabled_template_indices():
        r=role(cfg,i)
        if cfg.template_kind_at(i)!='operator' or r not in (ECON,STACK):
            continue
        seen.add(r)
        body=cfg.template_bodies[i] if i<len(cfg.template_bodies) else ''
        if not body:
            raise ValueError('资金切换需要为两组的每张干员卡绑定本体。')
        key=Path(body).resolve()
        if key in assigned and assigned[key]!=r:
            raise ValueError('同一个干员本体不能同时分到经济组和叠层组。')
        assigned[key]=r
    if seen!={ECON,STACK}:
        raise ValueError('请先启用至少一名经济干员和一名叠层干员，并在「资金切换」中确认分组。')


class Cycle:
    def __init__(self,engine,cfg,active,templates,labels,digits,bodies,coin_templates=()):
        import core
        self.e,self.cfg,self.digits=engine,cfg,digits
        self.mode=None
        self.roles=[role(cfg,i) if cfg.template_kind_at(i)=='operator' else 'equipment' for i in active]
        self.templates=templates
        self.coin_templates=coin_templates
        flags=set(cfg.use_coins_template_indices())
        self.coin_users={j for j,i in enumerate(active) if i in flags and self.roles[j]==ECON}
        self.coins_settled=False
        self._protected_skips=set()
        self.labels=labels
        self.bodies={}
        self.names={}
        self.misses=0
        for j,r in enumerate(self.roles):
            if r not in (ECON,STACK):
                continue
            body=bodies.get(j) or core.load_body_template(cfg.template_bodies[active[j]])
            self.bodies[j]=body
            if body.model_index is not None:
                name=prts_catalog.entries()[body.model_index]['name']
            else:
                name=cfg.template_names[active[j]].strip() if active[j]<len(cfg.template_names) else ''
            if name:
                if name in self.names and self.roles[self.names[name]]!=r:
                    raise ValueError(f'干员 {name} 同时出现在两组中。')
                self.names[name]=j

    def desired(self,value):
        return phase(self.mode,value,self.cfg.fund_low,self.cfg.fund_high)

    def allowed(self,mode=None):
        return [i for i,r in enumerate(self.roles) if r in ((mode or self.mode),'equipment')]

    def read(self,frame=None):
        got=(self.e._read_money(self.cfg,self.digits,frame) if frame is not None
             else self.e._read_money(self.cfg,self.digits))
        value=got[0] if got is not None else None
        self.e._set(funds=value)
        if value is None:
            self.misses+=1
            if self.misses==1:self.e._log("未读到资金，暂停购买和刷新，等待读数恢复。")
            if self.misses>=25:raise RuntimeError("连续无法读取资金，已停止。请检查资金数字区域。")
        else:
            self.misses=0
        return value

    def update(self,value):
        """True if the roster is ready and the current shop screenshot can still be used."""
        if value is None:return False
        desired=self.desired(value)
        if desired==self.mode:
            # A successful final purchase can bring funds back inside the band.
            # A later crossing is a fresh opportunity, not a retry of this one.
            if self.e.session:self.e.session.last_attempt=False
            self.coins_settled=False
            return True
        if self.e._stop_event.wait(.09):return False
        second=self.read()
        if second!=value:return False
        outgoing=STACK if desired==ECON else ECON
        cleanup=self.mode is not None or value<self.cfg.fund_low or value>self.cfg.fund_high
        if cleanup:
            self.e._log(f'资金 {value}，准备切换到{ROLES[desired]}组，检查{ROLES[outgoing]}组余牌。')
            if not self.clear(outgoing):return False
        if self.e.session:
            self.e.session.mode=ROLES[desired]
            if self.mode is not None:self.e.session.stats['切换']+=1
            self.e.session.last_attempt=False
        self.mode=desired
        self.coins_settled=False
        self.e._log(f'资金 {value}，当前为{ROLES[desired]}组。下限 {self.cfg.fund_low}，上限 {self.cfg.fund_high}。')
        return False

    def guard(self,layout):
        if not self.e._reward_guard(self.cfg,layout):
            raise InterruptedError('停止资金切换。')

    def normal(self,layout):
        import core
        self.guard(layout)
        rgb=self.e.backend.grab((*layout.origin,*layout.size))
        x,y,w,h=self.cfg.region_tuple()
        if core.reward_pending(rgb[y:y+h,x:x+w]):
            return False
        if not coin_probe.shop_visible(rgb) or any(coin_feedback.interaction(rgb)):
            raise RuntimeError('资金切换时未确认普通商店画面，未继续出售。')
        return True

    def identify(self,frame,group):
        import core
        found={}
        for i in sorted(frame.occupied):
            label=frame.hits[i].label.split(' · ')[0] if i in frame.hits else ''
            named=self.names.get(label)
            candidates=set()
            if named is not None:
                candidates.add(named)
            x=bench.DEFAULT_BOXES[i][0]-bench.LEFT
            crop=frame.rgb[:,x:x+121]
            # A manually captured body may have no name. Verify that body's own feature geometry.
            for j,body in self.bodies.items():
                if self.roles[j]!=group or (body.model_index is not None and label):
                    continue
                m=core.find_body_match(crop,body,max(8,self.cfg.sell_min_inliers))
                if m.inliers>=max(8,self.cfg.sell_min_inliers) and 16<=m.x<108 and 36<=m.y<166:
                    candidates.add(j)
            if len(candidates)>1:
                raise RuntimeError(f'第 {i+1} 格匹配多个干员，已取消清理。')
            if candidates:
                j=next(iter(candidates))
                if self.roles[j]==group:
                    # An arbitrary display alias alone cannot authorize a sale.
                    if self.bodies[j].model_index is None and named==j:
                        m=core.find_body_match(crop,self.bodies[j],max(8,self.cfg.sell_min_inliers))
                        if m.inliers<max(8,self.cfg.sell_min_inliers) or not (16<=m.x<108 and 36<=m.y<166):
                            raise RuntimeError(f'第 {i+1} 格本体未通过复核，已停止。')
                    found[i]=j
        return found

    def snapshot(self,layout,group):
        self.guard(layout)
        snap=self.e._recognize_bench(layout)
        if snap.rgb is None or np.std(snap.gray)<12:
            raise RuntimeError("备战区画面不清晰，已停止切换。")
        matches=self.identify(snap,group)
        # Protection controls permission to sell. It cannot hide an in-progress
        # three-way merge from the inventory consistency check.
        if any(n>=3 for n in Counter(matches.values()).values()):
            raise RuntimeError('发现三张及以上同名牌，可能正在合成，未清理。')
        matches=self._unprotected(matches)
        if self.e.session:
            if hasattr(self.e.session,'check_inventory'):self.e.session.check_inventory(snap)
            safe={}
            for i,j in matches.items():
                if i in self.e.session.ordinary and self.e.session.slots.get(i)==self.e.session.names[j]:
                    safe[i]=j
                else:
                    self.e._log(f'第 {i+1} 格未确认为普通余牌，保留。')
            matches=safe
        return snap,matches

    def _unprotected(self,matches):
        """Protection applies to positions, never to every copy of the same name."""
        safe={}
        for slot,j in matches.items():
            if not slot_protection.is_protected(self.cfg,slot,self.e.session):
                safe[slot]=j
            elif slot not in self._protected_skips:
                self._protected_skips.add(slot)
                self.e._log(f'备战区第 {slot+1} 格受保护，保留干员，跳过投币和出售。')
        return safe

    def after_purchase(self,layout,j):
        """An unmerged economic purchase can generate coins before the third card."""
        e=self.e
        s=e.session
        if self.mode!=ECON or j not in self.coin_users or not s or s.pending is not None:
            return True
        self.coins_settled=False
        slot=s.new_slot
        if slot_protection.is_protected(self.cfg,slot,s):
            e._log(f'新购经济干员位于第 {slot+1} 格，受保护，跳过投币。')
            return True
        if slot is None or slot not in s.ordinary or s.slots.get(slot)!=s.names[j]:
            raise RuntimeError("未确认新购经济干员的格位，已暂停投币。")
        if e._stop_event.wait(max(.12,self.cfg.sell_after_buy_ms/1000)):return False
        if not self.normal(layout):
            raise RuntimeError("出现待处理的奖励，暂停装备操作。")
        snap,found=self.snapshot(layout,ECON)
        if found.get(slot)!=j or snap.occupied!=s.row.occupied:
            raise RuntimeError("新购经济干员未通过复核，已暂停投币。")
        s.action=f'经济组检查装备格，目标第 {slot+1} 格'
        slot_protection.require_unprotected(self.cfg,slot,'投币',s)
        return e._use_equipment_coins(self.cfg,self.coin_templates,*layout.target(slot),
                                      self.bodies[j],economy=True)

    def before_sale(self,layout,j,slot):
        """Settle on the final authorized economic sale if the threshold was crossed."""
        e,s=self.e,self.e.session
        slot_protection.require_unprotected(self.cfg,slot,'清币和出售',s)
        if (self.mode!=ECON or not self.coin_templates or self.coins_settled or not s
                or j not in self.bodies or self.roles[j]!=ECON):
            return True
        # Ordinary leftovers remain available to clear() after this sale.
        economic={s.names[i] for i,r in enumerate(self.roles) if r==ECON and s.names[i] not in ('','未知')}
        if any(s.slots.get(i) in economic and not slot_protection.is_protected(self.cfg,i,s)
               for i in s.ordinary-{slot}):
            return True
        if e._stop_event.is_set():
            return False
        self.guard(layout)
        funds=self.read()
        if funds is None:
            raise RuntimeError('最后一名经济干员出售前未读到资金，已暂停。')
        if funds<=self.cfg.fund_high:
            return True
        # Never estimate the proceeds of a future sale. The actual balance
        # must already call for an economy -> stack transition.
        is_new=s.promotion is None and s.new_slot==slot and slot in s.ordinary
        promoted=s.promotion==(j,slot) and slot in s.elites
        if (s.pending is not None or s.selling!=j or s.names[j] not in economic
                or s.slots.get(slot)!=s.names[j]
                or not (is_new or promoted) or s.row is None):
            raise RuntimeError('最后一名待售经济干员与本次购买或合成记录不符，未清币或出售。')
        previous=s.row
        for attempt in range(2):
            if attempt and e._stop_event.wait(.09):
                return False
            if not self.normal(layout):
                raise RuntimeError('切组前出现待处理的奖励，未清币或出售。')
            current=e._recognize_bench(layout)
            if (current.rgb is None or np.std(current.gray)<12 or slot not in current.occupied
                    or current.occupied!=previous.occupied or current.empty!=previous.empty
                    or not bench.same_units(previous,current)
                    or self.identify(current,ECON).get(slot)!=j):
                raise RuntimeError('最后一名待售经济干员未通过格位和本体复核，未清币或出售。')
            if hasattr(s,'check_inventory'):
                s.check_inventory(current)
            previous=current
        self.guard(layout)
        if self.read()!=funds:
            raise RuntimeError('切组前资金读数不一致，已暂停清币和出售。')
        if not self.normal(layout):
            raise RuntimeError('切组前商店已变化，未清币或出售。')
        e._log(f'资金 {funds} 已超过上限，在出售第 {slot+1} 格最后一名经济干员前清币。')
        slot_protection.require_unprotected(self.cfg,slot,'清币',s)
        if not self.settle_coins(layout,{slot:j}):
            return False
        self.coins_settled=True
        if not self.normal(layout):
            raise RuntimeError('切组清币后未回到普通商店，未出售。')
        return True

    def confirm_credit(self,count,probe,*,slot):
        """Verify each balance step through the last obscured coin in this batch."""
        import core
        cfg=self.cfg
        region=cfg.money_region_tuple()
        if self._credit_balance is None or not region:
            raise RuntimeError('缺少切组前的资金读数，无法确认余币到账，未出售。')
        if slot not in range(5) or slot in self._credit_slots or count!=len(self._credit_slots)+1:
            raise RuntimeError('切组金币格位与投放记录不符，未出售。')
        x,y,w,h=region
        box=(probe.origin[0]+x,probe.origin[1]+y,w,h)
        credit=coin_credit.Credit(self._credit_balance)
        for delay in credit.waits():
            if delay:
                probe.wait(delay)
            probe.guard()
            frame=viewport.Frame(self.e.backend,probe)
            probe.guard()
            # Read the balance and the cleared slot on the same capture. A
            # changing shop or a reappearing coin cannot authenticate a credit.
            if (not coin_probe.unchanged(frame.rgb,probe.base)
                    or any(coin_feedback.interaction(frame.rgb)) or coin_probe.detail_visible(frame.rgb)):
                credit.reset()
                continue
            strip=frame.grab(probe.box)
            hits=coin_vision.locate(strip,self.coin_templates,cfg.coin_match_threshold)
            # The batch is processed right to left. All higher indices have
            # already been cleared or were empty on the initial inspection.
            if any(int(px*5//strip.shape[1])>=slot for px,_,_ in hits):
                raise RuntimeError('已清理的装备格再次出现金币，未确认到账，未出售。')
            raw=core.read_funds(frame,box,cfg.follow_money_digits,self.digits,cfg.money_digit_threshold)
            probe.guard()
            if credit.observe(raw[0] if raw else None):
                self._credit_balance=int(raw[0])
                self._credit_slots.add(slot)
                return
        raise RuntimeError('遮挡格的金币未确认到账，已暂停切组，未出售。')

    def settle_coins(self,layout,found):
        """Transfer all remaining coins to the first authorized outgoing sale."""
        e=self.e
        eligible=self._unprotected(found)
        if found and not eligible:
            e._log('待售经济干员均受保护，保留余币。')
            return True
        self._credit_balance=e._fund_guard.balance
        self._credit_slots=set()
        e._log('经济转叠层，统一核对本轮剩余盟约之币。')
        if e.session:e.session.action='切组前处理余币'
        slot=max(eligible,default=None)
        target=layout.target(slot) if slot is not None else (None,None)
        body=self.bodies[eligible[slot]] if slot is not None else None
        if slot is not None:slot_protection.require_unprotected(self.cfg,slot,'投币',e.session)
        return e._use_equipment_coins(self.cfg,self.coin_templates,*target,body,economy=True,settlement=self)

    def clear(self,outgoing):
        """A transition is atomic with respect to buying. Each sale reacquires the current bench."""
        import core
        cfg,e=self.cfg,self.e
        self._protected_skips.clear()
        layout=e._reward_layout(cfg)
        if e.session:
            e.session.action=f'切换前核对{ROLES[outgoing]}组余牌'
        region=cfg.bench_screen_region(layout.origin)
        if not layout.fits(region):
            raise RuntimeError(f"资金切换需要覆盖全部十格的备战区标定。窗口原点 {layout.origin}，"
                               f"备战框 {region}，首末格中心 {layout.target(0)}、{layout.target(9)}。")
        if e._stop_event.wait(.18) or not self.normal(layout):return False
        first,found=self.snapshot(layout,outgoing)
        if e._stop_event.wait(.10):return False
        check,confirm=self.snapshot(layout,outgoing)
        if not self.normal(layout):return False
        # Two copies collapsing into one immediately after a purchase may precede the reward.
        # Leave that target to the promotion handler, never count the elite as a leftover.
        history=e._purchase
        if history and history.valid(layout) and len(history.initial.occupied)>len(check.occupied):
            prior=history.initial.recognize(e.front_library,stopped=e._stop_event.is_set)
            if reward_flow.promoted(prior,check) or len(prior.occupied)>len(check.occupied):
                self.e._log('备战区正在合成，先等待晋升奖励。')
                if e._stop_event.wait(.32) or not self.normal(layout):
                    return False
                raise RuntimeError('购入后备战区人数减少，尚未确认晋升奖励，未清理余牌。')
        if (found!=confirm or first.occupied!=check.occupied or first.empty!=check.empty
                or not bench.same_units(first,check)):
            raise RuntimeError('余牌识别不一致，已停止，未出售。')
        initial_count=len(found)
        if not found and self._protected_skips:
            e._log(f'{ROLES[outgoing]}组没有未受保护的可售余牌，跳过清仓和投币。')
            return True
        if (self.mode==ECON and outgoing==ECON and self.coin_templates
                and not self.coins_settled):
            funds=self.read()
            if funds is None or funds<=cfg.fund_high:return False
            self.guard(layout)
            if not self.normal(layout):return False
            if not self.settle_coins(layout,found):return False
            self.coins_settled=True
            if not self.normal(layout):return False
        if not found:
            e._log(f'未发现可确认的{ROLES[outgoing]}组余牌。')
            return True
        # Only remove the previously confirmed set, never sell newly appearing units.
        while found:
            if not self.normal(layout):return False
            before,current=self.snapshot(layout,outgoing)
            if (found!=current or before.occupied!=check.occupied or before.empty!=check.empty
                    or not bench.same_units(check,before)):
                raise RuntimeError('出售前备战区已变化，停止清理。')
            slot=max(found)
            j=found[slot]
            self.guard(layout)
            if not self.normal(layout):return False
            if len(found)==initial_count:
                funds=self.read()
                if funds is None or (outgoing==STACK and funds>=cfg.fund_low) or (outgoing==ECON and funds<=cfg.fund_high):
                    return False
            self.guard(layout)
            slot_protection.require_unprotected(cfg,slot,'选中余牌',e.session)
            started=time.monotonic()
            transaction=getattr(e,'_transaction',None)
            if callable(transaction):
                transaction(f'清理第 {slot+1} 格余牌')
                self.guard(layout)
                slot_protection.require_unprotected(cfg,slot,'选中余牌',e.session)
            e.backend.click(*layout.target(slot))
            if not sale_wait.after_selection(e,cfg,layout,before,e.session.names[j] if e.session else ''):
                return False
            self.guard(layout)
            full=e.backend.grab((*layout.origin,*layout.size))
            x,y,w,h=cfg.region_tuple()
            if (any(coin_feedback.clicked(full)) or any(coin_feedback.check(full))
                or core.reward_pending(full[y:y+h,x:x+w])
                or not bench.selection_changed(before,layout.capture(e.backend))):
                raise RuntimeError('未确认选中余牌或选中了装备，未发送出售键。')
            self.guard(layout)
            if e.session:
                e.session.verify(layout,e.session.names[j])
            self.guard(layout)
            slot_protection.require_unprotected(cfg,slot,'出售',e.session)
            e.backend.key_tap(ord(cfg.sell_key.strip().upper()))
            if e._stop_event.wait(cfg.sell_after_key_ms/1000):return False
            e._clear_sale_cursor(cfg,layout)
            expected=reward_flow.without(before,{slot})
            stable=0
            for delay in sale_wait.feedback_delays(14):
                if e._stop_event.wait(delay):return False
                self.guard(layout)
                after=layout.capture(e.backend).recognize(e.front_library,before,e._stop_event.is_set)
                self.guard(layout)
                stable=stable+1 if (np.std(after.gray)>12 and expected.empty<=after.empty
                                     and bench.restored(expected,after,slot)) else 0
                if stable>=2:break
            else:
                raise RuntimeError('未确认余牌售出或其他格位变化，已停止，不重复按键。')
            timing=getattr(getattr(e,'metrics',None),'timing',None)
            if callable(timing):timing('出售',time.monotonic()-started)
            e._log(f'已清理{ROLES[outgoing]}组第 {slot+1} 格「{self.labels[j]}」。')
            if e.session:e.session.sold(slot,after)
            # A confirmed sale explains the smaller row. A retry after a reward
            # flash must not compare it to an already settled pre-buy image.
            if (history is not None and e._purchase is history
                    and getattr(e.session,'pending',None) is None):
                e._purchase=None
            check=after
            del found[slot]
        return True
