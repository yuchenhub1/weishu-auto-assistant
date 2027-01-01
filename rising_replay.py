"""Same input A/B for final-refresh and purchase checks. All I/O is in memory."""
import argparse, csv, statistics, time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import cv2
cv2.setNumThreads(1)
import core, game_ui, shop_recovery
from bench_short_purchase import BOX, TPL, Trial, scenes

@lru_cache(maxsize=1)
def frames():
    d={k:v.copy() for k,v in scenes().items()}
    for name,rgb in d.items():
        for i in range(6):
            x=363+round(i*218.6)
            rgb[800:1079,x+208:x+219]=0 if name=='old' else 84
    d['old'][900:1020,420:1640:40]=220
    for name in ['blank','hit']:
        for top in (64,94,120):
            rgb=d[name].copy()
            rgb[800:800+top,361:1674]=119
            d[name+str(top)]=rgb
            row=rgb[800:1079,361:1674]
            assert game_ui.cards_rising(row,90) and not core.reward_pending(row)
            assert not shop_recovery._changed(shop_recovery._signature(row),shop_recovery._signature(d[name][800:1079,361:1674]))
            assert (core.best_match(row,[TPL]).score>.90)==(name=='hit')
    return d

class Rising(Trial):
    def __init__(self,case,cost=1,*,top=94,onset=0,duration=20,reserve=False,mode='auto',fault='',limit=12):
        super().__init__('memory',onset,duration,reserve=reserve)
        self.case,self.cost,self.top=case,cost,top
        self.engine.config.game_ui_mode=mode
        self.engine.config.corner_stop=True
        self.mode=mode
        self.reserve=reserve
        self.limit=limit
        self.corner=False
        self.waited=[]
        self.why=fault
        self.final=[]
        self.verified=[]
        self.refresh=[]
        self.captures=0
        self.changed=False

    def cursor_pos(self):
        return (0,0) if self.corner else (120,190)

    def wait(self,delay):
        if self.verified and not self.selected:
            self.waited.append(round(delay*1000,3))
            if self.why=='wait':
                self.engine.request_stop('stop during backoff')
        return super().wait(delay)

    def image(self):
        if self.start is None or self.now-self.start<60:return 'old'
        if self.sold:return 'sold'
        if self.selected:return 'hit'
        t=self.now-self.start
        if self.case in ('verify','timed'):return 'hit'
        if self.case=='gone':return 'blank' if self.changed else 'hit'
        if self.case=='control':return 'blank'
        if self.case=='late':
            if t<self.onset:return 'blank'
            if t<self.end:return 'blank'+str(self.top)
            return 'hit'
        if self.case=='normal': return 'hit' if self.onset<=t<self.end else 'blank'
        raise AssertionError(self.case)

    def _capture(self,rect,native):
        x,y,w,h=rect
        assert 0<=x<x+w<=1920 and 0<=y<y+h<=1080
        self.now+=self.cost
        self.captures+=1
        if self.captures>100:
            self.engine.request_stop('capture limit')
        name=self.image()
        if self.start is not None:
            t=round(self.now-self.start,4)
            at_final=rect==BOX and self.case in ('control','late') and not self.selected
            at_verify=(rect==BOX if self.reserve else rect==(280,579,1394,500)) and self.case in ('verify','timed','gone') and not self.selected
            if at_final:self.final.append(t)
            if at_verify:
                self.verified.append(t)
                if self.case=='gone':
                    self.changed=True
                    name='blank'
                elif ((self.case=='timed' and t-self.verified[0]<self.end-self.onset)
                      or (self.case=='verify' and len(self.verified)<=self.limit)):
                    name='hit'+str(self.top)
            if (at_final and name.startswith('blank') and name!='blank') or (at_verify and len(self.verified)==3):
                if self.why=='stop':self.engine.request_stop('stop at capture')
                if self.why=='corner':self.corner=True
            self.observations.append((t,name,rect))
        return frames()[name][y:y+h,x:x+w].copy()

    def click(self,x,y):
        if y<800:self.refresh.append(self.now)
        assert not self.corner and not self.engine._stop_event.is_set()
        if self.start is not None and y>=800 and not self.selected:
            assert self.observations[-1][1]=='hit',self.observations
        super().click(x,y)

    def run(self):
        with patch('game_ui.monotonic',self.clock):
            result=self.play()
        if len(self.refresh)>1:
            assert self.refresh[1]-self.refresh[0]>=140.-1e-6
        assert not self.bad
        assert not self.keys
        return dict(case=self.case,mode=self.mode,reserve=int(self.reserve),cost_ms=self.cost,
            top=self.top,onset_ms=self.onset,duration_ms=self.end-self.onset,fault=self.why,
            result=result,captures=self.captures,first_ms=self.events[0][0] if self.events else '',
            refresh_count=len(self.refresh),next_refresh_ms=round(self.refresh[1]-self.refresh[0],3) if len(self.refresh)>1 else '',
            first_final_ms=self.final[0] if self.final else '',veto_waits=len(self.waited),wait_ms=round(sum(self.waited),3),
            verification_attempts=len(self.verified),veto_span_ms=round(self.verified[-1]-self.verified[0],3) if self.verified else '',
            purchase_clicks=len(self.events))


class Sequence(Rising):
    def __init__(self,cost,speed):
        super().__init__('control',cost)
        self.engine.config.strategy['speed_mode']=speed

    def image(self):
        n=len(self.refresh)-int(bool(self.refresh and self.now-self.refresh[-1]<110))
        return 'old' if n%2==0 else 'blank'

    def click(self,x,y):
        assert (x,y)==(1797,725) and not self.engine._stop_event.is_set()
        if not self.refresh:self.start=self.now
        self.refresh.append(self.now)
        if len(self.refresh)==13:
            self.engine.request_stop('done')
        self.now+=16

    def measure(self):
        start=time.process_time()
        self.run()
        elapsed=time.process_time()-start
        assert len(self.refresh)==13 and len(self.final)==12
        gaps=[round(b-a,3) for a,b in zip(self.refresh,self.refresh[1:])]
        assert min(gaps)>=140.
        assert all(abs((end-self.start)-last)<.0001 for end,last in zip(self.refresh[1:],self.final))
        return dict(cost_ms=self.cost,speed=self.engine.config.strategy['speed_mode'],intervals=len(gaps),
            min_ms=min(gaps),median_ms=statistics.median(gaps),max_ms=max(gaps),captures=self.captures,
            refreshes_per_second=round(1000./statistics.mean(gaps),4),process_ms=round(1000*elapsed,2))

def cases():
    for cost in (1,8,25):
        onset={1:155,8:160,25:177}[cost]
        for reserve in (False,True):
            for top in (64,94,120):
                for duration in (6,40):
                    yield Rising('late',cost,top=top,onset=onset,duration=duration,reserve=reserve)
            for duration in (20,50,120):
                yield Rising('normal',cost,onset=onset,duration=duration,reserve=reserve)
            yield Rising('gone',cost,reserve=reserve)
    for mode in ('90','off'):
        yield Rising('late',1,onset=155,mode=mode)
    for cost in (0,1,8):
        yield Rising('verify',cost)
    for cost in (1,4,8):
        yield Rising('timed',cost,duration=48)
    for fault in ('stop','corner'):
        for case in ('late','verify'):
            yield Rising(case,1,onset=155,fault=fault)

def save(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    from collections import Counter
    import sys
    tag=sys.argv[1]
    frames()
    results=[]
    for trial in cases():
        result=trial.run()
        results.append(result)
        if trial.why: assert len(trial.refresh)==1 and not trial.events
    print(Counter((r['case'],r['mode'],r['fault'],r['result']) for r in results),flush=True)
    save('runtime_tmp/'+tag+'-cases.csv',results)
    runs=[Sequence(cost,mode).measure() for mode in ('manual','auto') for cost in (1,8,25)]
    print(runs,flush=True)
    save('runtime_tmp/'+tag+'-rate.csv',runs)
if __name__=='__main__':
    main()
