"""Confirmed purchases on a synthetic, clocked client. No native inputs."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import core
import shop_names
import shop_recovery
from test_v212 import Shop, settings
from test_reward import scene


KEY='经济_诗怀雅'
TPL=core.TemplateImage('test',shop_names.load()[KEY],shop_text=KEY)
BOX=(361,800,1313,279)


@lru_cache(maxsize=1)
def scenes():
    base=Shop()
    x,y,w,h=BOX
    l,t,bw,bh=base.layout.bounds()
    base.frame[t:t+bh,l:l+bw]=scene({9})
    old=base.frame.copy()
    old[y:y+h,x:x+w]=35
    blank=base.frame.copy()
    price=np.load(Path(__file__).parent/'assets/shop_prices.npz')['rgb'][2]
    blank[y+7:y+47,x+519:x+569]=price
    hit=blank.copy()
    p=TPL.rgb
    hit[y+148:y+148+len(p),x+445:x+445+p.shape[1]]=p
    blank[y+148:y+148+len(p),x+445:x+445+p.shape[1]]=cv2.GaussianBlur(p,(25,25),7.)
    sold=blank.copy()
    sold[t:t+bh,l:l+bw]=scene({1,9})
    swap=blank.copy()
    swap[y+148:y+148+len(p),x+664:x+664+p.shape[1]]=p
    reward=hit.copy()
    for a in (760,979,1198):
        cv2.circle(reward, (x+a,y+32), 12,(0,240,100),4)
    row=lambda f:f[y:y+h,x:x+w]
    assert core.best_match(row(hit),[TPL]).score>.90
    assert core.best_match(row(blank),[TPL]).score<.85
    assert not shop_recovery._changed(shop_recovery._signature(row(blank)),shop_recovery._signature(row(hit)))
    assert core.shop_prices.price(row(hit),548)==2
    assert core.reward_pending(row(reward))
    return dict(old=old,blank=blank,hit=hit,sold=sold,swap=swap,reward=reward)


class Trial(Shop):
    def __init__(self, model, onset, width, fault=None, reserve=False):
        super().__init__()
        self.onset,self.end=onset,onset+width
        self.model,self.fault=model,fault
        self.now=10000.
        self.start=None
        self.selected=self.sold=False
        self.bad=None
        self.events=[]
        self.observations=[]
        self.funds_reads=0
        cfg=settings()
        cfg.templates=['test']
        cfg.template_kind=['operator']
        cfg.template_names=['诗怀雅']
        cfg.template_roles=['none']
        cfg.fund_cycle=False
        cfg.strategy={'samples':False, 'speed_mode':'auto'}
        if not reserve and fault!='funds':
            cfg.money_templates=[]
        else:
            cfg.strategy['reserve']=8
        cfg.verify_delay_ms=0
        cfg.click_interval_ms=140
        cfg.detect_interval_ms=80
        self.engine=core.Engine(cfg,self)
        self.engine._stop_event.wait=self.wait
        def read(*args):
            self.funds_reads+=1
            # A price of two and reserve of eight. Drop after an independent
            # verification image is captured, before the purchase.
            reduced=self.fault=='funds' and sum(s=='hit' for _,s,_ in self.observations)>=2
            return (9 if reduced else 13,.99)
        self.engine._read_money=read

    def clock(self):
        return self.now/1000

    def wait(self,delay):
        self.now+=max(0.,delay*1000)
        if self.now>20000:
            self.engine.request_stop('time limit')
        return self.engine._stop_event.is_set()

    def image(self):
        if self.start is None or self.now-self.start<60:
            return 'old'
        if self.sold:
            return 'sold'
        if self.selected:
            return 'hit'
        if self.onset<=self.now-self.start<self.end:
            if self.observations and any(s=='hit' for _,s,_ in self.observations):
                if self.fault in ('swap','reward'):
                    return self.fault
            return 'hit'
        return 'blank'

    def _capture(self,rect,native):
        x,y,w,h=rect
        assert 0<=x<x+w<=1920 and 0<=y<y+h<=1080
        # Generic grab crops a full desktop copy. Area scaling is a separate
        # sensitivity model for the fast rectangular capture path only.
        cost=25. if self.model=='fixed' or not native else 4.+21.*w*h/(1920*1080)
        self.now+=cost
        frame=self.image()
        if self.start is not None:
            self.observations.append((round(self.now-self.start,2),frame,rect))
            if len(self.observations)>80:
                self.engine.request_stop('capture limit')
            if sum(s=='hit' for _,s,_ in self.observations)>=2:
                if self.fault=='focus':self.active=False
                if self.fault=='stop':self.engine.request_stop()
            if frame in ('swap','reward') and sum(s==frame for _,s,_ in self.observations)>1:
                self.engine.request_stop('fault observed')
        return scenes()[frame][y:y+h,x:x+w].copy()

    def grab(self,rect):
        return self._capture(rect,False)

    def grab_shop(self,rect):
        return self._capture(rect,True)

    def click(self,x,y):
        assert self.active and not self.engine._stop_event.is_set()
        if y<800:
            if self.start is None:
                self.start=self.now
            else:
                self.engine.request_stop('second refresh')
        else:
            self.events.append((round(self.now-self.start,2),x,y))
            if self.fault or self.image()!='hit' or not 799<=x<1018:
                self.bad='stale' if self.image()!='hit' else 'wrong'
                self.engine.request_stop('veto failed')
            elif not self.selected:
                assert sum(s=='hit' and r[1]<=800 and r[1]+r[3]>=1079
                           for _,s,r in self.observations)>=2
                self.selected=True
            else:
                assert len(self.events)==2 and self.events[1][0]-self.events[0][0]>=140.
                self.sold=True
        self.now+=16.

    def play(self):
        with patch('time.perf_counter',self.clock),patch('shop_recovery.monotonic',self.clock), \
             patch('core.front_library.load',return_value=None),patch('core.load_templates',return_value=[TPL]):
            self.engine.run()
        if self.engine.state.last_error and self.fault!='focus':
            raise AssertionError(self.engine.state.last_error)
        if self.engine.state.stop_reason in ('time limit','capture limit'):
            raise AssertionError((self.engine.state.stop_reason,self.observations))
        confirmed=self.engine.session.stats['购买']
        assert confirmed==int(self.sold)
        if confirmed:
            assert self.engine.session.row.occupied=={1,9} and len(self.events)==2
        return self.bad or ('confirmed' if confirmed else 'miss')


def run():
    rows=[]
    for model in ('fixed','area'):
        for width in (20,40,80,120):
            for onset in range(80,176,4):
                trial=Trial(model,onset,width)
                result=trial.play()
                rows.append([model,onset,width,result,
                             round(trial.events[0][0]-onset,2) if trial.events else None])
        for fault in ('focus','funds','stop','swap','reward'):
            trial=Trial(model,140,200,fault)
            assert trial.play()=='miss' and not trial.events, (model,fault,trial.events)
        trial=Trial(model,80,200,reserve=True)
        assert trial.play()=='confirmed' and trial.funds_reads>=3
    return rows


if __name__=='__main__':
    cv2.setNumThreads(1)
    results=run()
    for kind in ('fixed','area'):
        for width in (20,40,80,120):
            print(kind,width,Counter(r[3] for r in results if r[0]==kind and r[2]==width))
    import sys
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(json.dumps(results),encoding='utf8')
