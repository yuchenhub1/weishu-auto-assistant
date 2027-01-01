"""Offline evaluation of the provided 1920x1080 60 FPS recording or cached 2 FPS shop strips."""
import sys,csv
from pathlib import Path
import cv2
import numpy as np
import shop_yolo, avatar_match

def strips(path, labels):
    if path.suffix == '.npy':
        a=np.load(path,mmap_mode='r')
        for k in labels:
            yield k,a[k]
        return
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-60)>.1:
        raise ValueError("请提供原始 1080p 60 FPS 录像")
    for frame in range(max(labels)*30+1):
        if not cap.grab():
            raise RuntimeError('录像提前结束')
        if frame%30==0 and frame//30 in labels:
            ok,image=cap.retrieve()
            assert ok and image.shape[:2]==(1080,1920)
            yield frame//30,image[800:1079,361:1674,::-1].copy()
    cap.release()

def canonical(name):
    return name.replace('(卫戍协议)','').replace('领主·Sharp','Sharp')

def evaluate(path,report):
    labels={}
    for line in Path(__file__).with_name('shop_labels.txt').read_text('utf-8-sig').splitlines():
        i,*names=line.split()
        assert len(names)==6
        labels[int(i)]=names
    rows=[]
    for k,rgb in strips(path,labels):
        for j,score in enumerate(shop_yolo.detect(rgb)):
            truth=labels[k][j]
            slot=rgb[:,219*j:219*(j+1)]
            rows.append([k/2,j+1,truth,round(score,5),score>=shop_yolo.THRESHOLD,slot])
    print("YOLO",sum(x[4]==(x[2]!='-') for x in rows),len(rows),flush=True)
    heads=['秒','格位','人工标注','YOLO分数','YOLO判干员']
    for mode,title in enumerate(['默认','含精二','含精二及皮肤']):
        heads.extend([title+'首选',title+'相关性',title+'采信',title+'命中'])
        total=hits=accepted=correct=0
        missed=set()
        for row in rows:
            name,conf,use=avatar_match.predict(row[5],elite=mode>=1,skin=mode>=2) if row[4] else ('',0.,False)
            ok=canonical(name)==row[2]
            row.extend([name,round(conf,5),bool(use),ok if row[2]!='-' else ''])
            if row[2]!='-':
                total+=1
                hits+=ok
                if not (ok and use):missed.add(row[2])
            if use:
                accepted+=1
                correct+=ok
        print(title,total,hits,accepted,correct,sorted(missed),flush=True)
    with open(report,'w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(heads)
        for row in rows:
            out.writerow(row[:5]+row[6:])

if __name__=='__main__':
    evaluate(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else '商店识别明细.csv')
