"""python evaluate_coins.py original.mp4"""
import csv,sys,time
from pathlib import Path
import cv2,numpy as np
import coin_vision,coin_temporal,core
from test_coin_vision import LABELS,builtins


def samples(video):
    times=[round(t*60) for t in coin_temporal.TIMES]
    base={i*150:tuple((v.partition('/')[0]+' - '+(v.partition('/')[2] or '-')).split()) for i,v in enumerate(LABELS)}
    extra={int(i):(s,b,o) for i,s,b,o in (t.split() for t in Path(__file__).with_name('coin_holdout.txt').read_text().splitlines())}
    cap=cv2.VideoCapture(video)
    if not cap.isOpened() or int(cap.get(7))!=16195:
        raise ValueError("需要 16195 帧原始录像")
    n=0
    for i,labels in sorted({**base,**extra}.items()):
        images=[]
        for t in times:
            while n<=i+t:
                assert cap.grab()
                n+=1
            ok,img=cap.retrieve()
            assert ok
            images.append(img[542:669,786:1372,::-1].copy())
        yield ('原抽样' if i in base else '追加'),i,labels,images


def evaluate(video,out):
    ts=builtins()
    rows=[]
    for split,i,(truth,flare,occluded),imgs in samples(video):
        target=set(truth)-{'-'}
        for mode in ('整图','局部','多帧'):
            count=[]
            def frames():
                for f in imgs:
                    count.append(1)
                    yield f
            tic=time.perf_counter()
            if mode=='整图':
                pts=[m.center for m in core.find_template_matches(imgs[0],ts,.7)]
            elif mode=='局部':
                pts=coin_vision.locate(imgs[0],ts,.7)
            else:
                pts=coin_temporal.stream(frames(),ts,.7)
            ms=(time.perf_counter()-tic)*1000
            slots={str(1+int(p[0]*5/586)) for p in pts}
            rows.append([split,i/60,mode,truth,flare,occluded,''.join(sorted(slots)) or '-',len(slots&target),len(pts)-len(slots&target),
                         len(target-slots),len(set(flare)&slots),len(set(occluded)&slots),len(count) or 1,round(ms,2)])
    with open(out,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['组','时间秒','方法','人工金币格','追加亮光格','遮挡格','检出格','命中','误报含重复','漏检','亮光命中','遮挡命中','帧数','计算毫秒'])
        w.writerows(rows)
    for split in ('原抽样','追加'):
        for mode in ('整图','局部','多帧'):
            s=[r for r in rows if r[0]==split and r[2]==mode]
            print(split,mode,'TP FP FN 亮光 遮挡',np.sum([r[7:12] for r in s],axis=0),'平均耗时,帧数',round(np.mean([r[-1] for r in s]),2),round(np.mean([r[-2] for r in s]),2))
            if mode=='多帧':print([r[1:10] for r in s if sum(r[8:10])])

if __name__=='__main__':
    cv2.setNumThreads(2)
    evaluate(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '金币识别明细.csv')
