"""Rebuild the supplemental bank from the curated game recording or its PNG samples.
python index_gameplay.py --video input.mp4 --folder samples
python index_gameplay.py --folder samples
"""
from pathlib import Path
import json,hashlib,csv,argparse
import numpy as np
import cv2
import front_library
from reward_bench import DEFAULT_BOXES

# The entire second round [90s,145s) is reserved for replay. Frame numbers are
# zero-based sequential decode indices. No keyframe seeks or approximate times.
CLIPS = [
    (1,"山 · 乌云",[360,1170,3060,11520]),
    (2,"老鲤 · 默认",[360,900,2970,11610]),
    (3,"星源 · 默认",[270,990,3870,11430]),
    (4,"云迹 · 默认",[450,990,2610,11610]),
    (10,"锡人 · 相位面容",[450,1170,4050,9810]),
    (8,"诗怀雅 · 默认",[3920,15270]),
    (9,"诗怀雅 · 默认",[2420,4230,4610,10480]),
    (8,"烛煌 · 默认",[4590,4610,4630,4640]),
    (8,"帕拉斯 · 默认",[12800,12810,12820]),
    (9,"荒芜拉普兰德 · 无序的谦卑",[15639])
]


def items():
    for slot, label, frames in CLIPS:
        for i in frames:
            if 5400<=i<8700:
                raise ValueError("禁止使用留出片段")
            yield slot,label,i,f"f{i:05d}_s{slot:02d}.png"


def extract(video, path):
    v=cv2.VideoCapture(str(video))
    try:
        if (round(v.get(3)),round(v.get(4)),round(v.get(5)),round(v.get(7)))!=(1920,1080,60,16195):
            raise ValueError("请使用原始的 1920×1080、60 帧、16195 帧录像。")
        frames={}
        for slot,label,i,name in items():
            frames.setdefault(i,[]).append((slot,name))
        for i in range(max(frames)+1):
            if not v.grab():
                raise ValueError(f"视频在第 {i} 帧中断")
            if i not in frames:
                continue
            ok,frame=v.retrieve()
            if not ok:
                raise ValueError(i)
            for slot,name in frames[i]:
                x,y,w,h=DEFAULT_BOXES[slot-1]
                crop=frame[y:y+h,x:x+w]
                cv2.imencode('.png',crop)[1].tofile(path/name)
    finally:
        v.release()


def anchored(tile, bank, model):
    # Remove all points not supported by an independently aligned original
    # character. In particular a rank icon, gold token or board seam cannot vote.
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    pts,d=front_library.features(gray)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    valid=set()
    for desc,xy,offset in bank.views:
        a,b=offset[model:model+2]
        pairs=matcher.knnMatch(d,desc[a:b].astype(np.float32),k=2)
        good=[u for u,v in pairs if u.distance<.83*v.distance and u.distance<330]
        if len(good)<8:
            continue
        source=xy[a:b][[m.trainIdx for m in good]].astype('float32')
        target=pts[[m.queryIdx for m in good]]
        mat,mask=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
                                             ransacReprojThreshold=3.5,maxIters=300)
        if mat is None or mask.sum()<8:continue
        x,y=mat @ np.array([108,168,1.])
        if not (.65<mat[0,0]<1.32 and 31<x<88 and 130<y<208):continue
        for m,keep in zip(good,mask.ravel()):
            px,py=pts[m.queryIdx]
            if keep and 6<px<115 and 39<py<164:
                if model==bank.labels.index("帕拉斯 · 默认") and py>129 and px>53:continue
                valid.add(m.queryIdx)
    if len(valid)<12:raise ValueError(f"{bank.labels[model]} 仅 {len(valid)} 个本体特征")
    idx=sorted(valid)
    return pts[idx],d[idx].astype(np.uint8)


def build(path,output):
    lib=front_library.load()
    pts=[]; desc=[]; ids=[]; offsets=[0]; manifest=[]
    for slot,label,i,name in items():
        raw=(path/name).read_bytes()
        tile=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),1)
        if tile is None or tile.shape!=(180,121,3):raise ValueError(name)
        model=lib.labels.index(label)
        check=lib.match(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),debug=True)
        if not check or check[0].id!=model or check[0].votes<12:
            raise ValueError((name,label,check[:2]))
        xy,d=anchored(tile,lib,model)
        pts.append(xy);desc.append(d);ids.append(model);offsets.append(offsets[-1]+len(d))
        manifest.append([name,label,slot,i,round(i/60,3),len(d),hashlib.sha256(raw).hexdigest()])
    tmp=output.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,xy=np.concatenate(pts).astype(np.float16),desc=np.concatenate(desc),
                        ids=np.int32(ids),offset=np.int32(offsets),labels=[lib.labels[i] for i in ids])
    tmp.replace(output)
    with (path/'样本清单.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['文件','干员及外观','备战格','视频帧号（从0起）','秒','本体特征数','SHA256'])
        w.writerows(manifest)
    print('labels, samples, features:',len(set(ids)),len(ids),offsets[-1])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path)
    ap.add_argument('--folder',type=Path,required=True)
    args=ap.parse_args()
    cv2.setNumThreads(2)
    args.folder.mkdir(exist_ok=True,parents=True)
    if args.video:extract(args.video,args.folder)
    build(args.folder,Path(__file__).parent/'assets'/'gameplay.npz')
