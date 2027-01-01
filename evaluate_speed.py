"""Replay paired equipment frames on the same labelled splits as the catalogue release."""
from pathlib import Path
import csv,sys
import cv2,numpy as np
from test_coin_vision import builtins,LABELS
import coin_decision as d

def pairs(video):
    base={k*150:((v.split('/')[0]),'-',(v.partition('/')[2] or '-')) for k,v in enumerate(LABELS)}
    extra={int(i):(s,b,o) for i,s,b,o in (t.split() for t in Path(__file__).with_name('coin_holdout.txt').read_text().splitlines())}
    if video:
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened() or int(cap.get(7))!=16195:raise ValueError('需指定原始 60fps 录像')
        n=0
    else:
        a=np.load('../coinwork/temporal.npy',mmap_mode='r')
        b=np.load('../coinhold/source.npy',mmap_mode='r')
    for i,row in sorted({**base,**extra}.items()):
        if video:
            images=[]
            for frame in (i,i+4):
                while n<=frame:
                    assert cap.grab()
                    n+=1
                ok,rgb=cap.retrieve()
                assert ok
                images.append(rgb[542:669,786:1372,::-1].copy())
        else:
            images=a[i//150,[0,4]] if i in base else b[i//150,[0,2]]
        yield i,row,images
    if video:cap.release()

def evaluate(video,out):
    ts=builtins()
    rows=[]
    for i,(truth,flare,occ),images in pairs(video):
        it=iter(images)
        results=d.scan(lambda:next(it),ts,.70,lambda t:False)
        for k,r in enumerate(results):
            key=str(k+1)
            target='coin' if key in truth else 'empty'
            rows.append([i/60,key,target,key in flare,key in occ,r.status,r.reason])
    with open(out,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['首帧秒','装备格','首帧标注','追加高亮标记','遮挡','决策','单击原因'])
        w.writerows(rows)
    import collections
    print(collections.Counter((r[2],r[5]) for r in rows))
    print(collections.Counter(r[6] for r in rows))
    print('error',[r for r in rows if r[5] not in (r[2],'check')][:15])
    for k in [3,4]:
        print(k,collections.Counter(r[5] for r in rows if r[k]),[(r[0],r[1]) for r in rows if r[k] and r[5]!='check'][:15])

if __name__=='__main__':
    evaluate(sys.argv[1] if len(sys.argv)>1 else None,'按需单击复测.csv')
