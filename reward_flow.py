"""A bounded history for one purchase, one reward and, if necessary, its follow-up."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional
import numpy as np
import cv2
import reward_bench as bench
from sale_identity import canonical


@dataclass
class Purchase:
    layout: bench.Layout
    initial: bench.Snapshot
    started: float = field(default_factory=time.monotonic)
    frames: list = field(default_factory=list)

    def valid(self, layout):
        return self.layout == layout and time.monotonic()-self.started < 6.

    def observe(self, image):
        self.frames.append(image)
        del self.frames[:-5]


@dataclass
class Episode:
    options: tuple
    parent: Optional[Episode] = None
    early: Optional[bench.Snapshot] = None
    before: Optional[bench.Snapshot] = None
    after: Optional[bench.Snapshot] = None
    added: Optional[int] = None
    elites: set = field(default_factory=set)
    done: bool = False
    sold: bool = False
    reason: str = ""
    depth: int = 0
    nested_removed: set = field(default_factory=set)
    kept: bool = False
    retained_descendant: bool = False


ALL = frozenset(range(10))


def without(frame, indices):
    from dataclasses import replace
    return replace(frame, occupied=frame.occupied - indices, empty=frame.empty | indices,
                   hits={k:v for k,v in frame.hits.items() if k not in indices},
                   reused=frame.reused - indices, _recovered=frame._recovered - indices)


def promoted(before, after):
    """Only a complete, unique same-identity pair collapsing into one bench unit.

    Ignore pairs with an existing third instance, a moving unrelated unit or a
    lost view of a slot. Deployment changes cannot be inferred from this strip.
    """
    if len(before.occupied)-len(after.occupied)!=1:
        return None
    if before.occupied|before.empty != ALL or after.occupied|after.empty != ALL:
        return None
    groups=defaultdict(set)
    for pos,hit in before.hits.items():
        if pos in before.occupied:
            groups[hit.id].add(pos)
    candidates=[]
    for model, pair in groups.items():
        if len(pair)!=2 or min(before.hits[i].votes for i in pair)<9:
            continue
        left=before.occupied-pair
        result=after.occupied-left
        if not left<=after.occupied or len(result)!=1:
            continue
        i=next(iter(result))
        hit=after.hits.get(i)
        if not hit or hit.id!=model or hit.votes<9:
            continue
        # A model ID identifies an appearance. Another skin of the same
        # operator can veto a merge, but cannot supply one of the two votes.
        name=canonical(hit.label)
        if not name or any(canonical(before.hits[j].label)!=name for j in pair):
            continue
        if any(j not in pair and canonical(h.label)==name for j,h in before.hits.items()):
            continue
        if any(j!=i and (h.id==model or canonical(h.label)==name) for j,h in after.hits.items()):
            continue
        if not bench.same_units(without(before,pair),after):
            continue
        if not (pair-{i})<=after.empty:
            continue
        candidates.append((i,frozenset(pair)))
    return candidates[0] if len(candidates)==1 else None


def usable(frame):
    return (len(frame.occupied|frame.empty)>=9 and np.std(frame.gray)>12 and
            np.percentile(frame.gray,90)>80)


def stable_pair(first, second):
    return (usable(first) and usable(second) and
            first.occupied==second.occupied and first.empty==second.empty and
            bench.unresolved_static(first,second) and bench.same_units(first,second))


def baseline(episode, first, second, history, library, stopped):
    """Never use pre-purchase geometry directly as the reward baseline."""
    episode.before=second
    episode.early=history.initial if history else None
    live=stable_pair(first,second)
    if history:
        prior=history.initial.recognize(library,stopped=stopped)
        # The shop can hide an entire row or a few slots. Only a confirmed
        # post-purchase promotion can recover the hidden part of the baseline.
        confirmed=[]
        for frame in (reversed(history.frames) if not live or prior.occupied==second.occupied else ()):
            if stopped():
                return None
            if len(prior.occupied)-1 > len(frame.occupied|frame.textured):
                continue
            if len(frame.occupied)>len(prior.occupied)-1:
                continue
            frame.recognize(library,stopped=stopped)
            if not usable(frame):
                continue
            signal=promoted(prior,frame)
            if signal:
                confirmed.append((frame,signal))
            if len(confirmed)>=2:
                break
        if live:
            merged=promoted(prior,second)
            if merged:
                episode.elites.add(merged[0])
            elif len(confirmed)>=2 and stable_pair(confirmed[0][0],confirmed[1][0]):
                if not stable_pair(confirmed[0][0],second):
                    episode.reason="合成后的两帧与弹窗画面冲突，无法确认备战区。"
                    return None
        elif len(confirmed)>=2:
            a, b = confirmed[:2]
            if a[1]==b[1] and stable_pair(a[0],b[0]):
                recovered=a[0]
                for candidate in (first,second):
                    if candidate.occupied - recovered.occupied:
                        return None
                    if any(hit.id!=recovered.hits[i].id for i,hit in candidate.hits.items()
                           if i in recovered.hits):
                        return None
                episode.elites.add(a[1][0])
                episode.before=recovered
                return recovered
    if live and (bench.recognisable_baseline(first,second) or len(second.occupied)==10):
        return second
    episode.reason="领奖前十格未稳定、存在遮挡或没有可用空位。"
    return None


def candidate(before, after):
    new=bench.added(before, after)
    if new is not None:
        return new,False
    pair=promoted(before,after)
    if pair and pair[0] not in after.reused:
        return pair[0],True
    return None


def recheck(before, current, check, change, *, require_name):
    """Compare an independent capture to the stable reward candidate.

    A weak name can justify another observation, never a selection. A changed
    target, identity, or inventory instead terminates this attempt immediately.
    """
    # 不能把增量跟踪帧用作点击前的整排独立复核。三帧候选的目标本身也必须新识别。
    if (change is None or check.reused or check.incomplete or change[0] in current.reused
            or candidate(before, check) != change
            or not bench.same_units(current, check)):
        return "conflict"
    index, _ = change
    expected = current.hits.get(index)
    actual = check.hits.get(index)
    if expected and actual and actual.id != expected.id:
        return "conflict"
    if require_name:
        from run_session import label
        name = label(current, index)
        if not name:
            return "conflict"
        confirmed = label(check, index)
        if not confirmed:
            return "retry"
        if confirmed != name:
            return "conflict"
    elif expected and not actual:
        return "conflict"
    return "ok"


def recheck_retained(current, settled, check, index):
    """Verify a promotion after an explicitly protected descendant remains.

    Replaying the original two-to-one diff is invalid when a protected reward
    has filled one of the vacated slots. Check the entire latest ledger and
    require the original promoted identity again on a new independent frame.
    """
    if (current.incomplete or index in current.reused or check.reused
            or np.shares_memory(check.gray,settled.gray) or np.shares_memory(check.gray,current.gray)
            or index not in settled.occupied or index not in current.occupied
            or check.occupied | check.empty != ALL or not stable_pair(settled,check)):
        return "conflict"
    original=current.hits.get(index)
    if not original or original.votes<9 or not canonical(original.label):
        return "conflict"
    for frame in (settled,check):
        hit=frame.hits.get(index)
        if hit and (hit.id!=original.id or canonical(hit.label)!=canonical(original.label)):
            return "conflict"
    fresh=check.hits.get(index)
    return "ok" if fresh and fresh.votes>=9 else "retry"


def explain(before, after):
    if after is None or np.std(after.gray)<12:
        return "领奖后画面被遮挡或缺少细节"
    diff=after.occupied-before.occupied
    lost=before.occupied-after.occupied
    unknown=ALL-after.occupied-after.empty
    slots=lambda seq: '、'.join(str(i+1) for i in sorted(seq))
    if lost:
        return f"原第 {slots(lost)} 格消失或被挡，未证实同名合成"
    if len(diff)>1:
        return f"第 {slots(diff)} 格同时新增，无法确定唯一目标"
    if unknown:
        return f"第 {slots(unknown)} 格被特效遮挡或识别不稳定"
    if not bench.same_units(before,after):
        return "旧格身份变化或干员换位"
    if not diff:
        return "未看到新增格位，可能已在场上合成或没有落入备战区"
    return "新增格身份、外观或位置未连续稳定"


def options_changed(a,b):
    if a.shape!=b.shape:
        return True
    def shrink(x):
        return cv2.cvtColor(cv2.resize(x,(160,40),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    return float(np.mean(cv2.absdiff(shrink(a),shrink(b))>38))>.18
