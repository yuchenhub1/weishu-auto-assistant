"""Build the recognition index from front-only static references and their PRTS manifest.
Usage: python index_front.py path/to/full.json path/to/refs [path/to/p1 path/to/p2]
Extra folders contain idle frames sampled at 33% and 67% duration.
"""
from pathlib import Path
import json,sys
import numpy as np
import cv2
from front_library import features

def build(manifest,folder,output,extra=()):
    rows=json.loads(Path(manifest).read_bytes())
    desc=[];xy=[];offset=[0];names=[];labels=[]
    cv2.setNumThreads(2)
    for root, row in ((p,r) for p in (folder,*extra) for r in rows):
        key=row['id']
        if Path(key).name!=key or '/' in key or '\\' in key or '..' in key: raise ValueError(key)
        img=cv2.imdecode(np.fromfile(Path(root)/(key+'.png'),np.uint8),-1)
        if img is None or img.shape!=(194,216,4):raise ValueError(key)
        # Use the warm wood colour at the bench behind the transparent silhouette.
        alpha=img[:,:,3].astype(np.float32)/255
        gray=cv2.cvtColor(img[:,:,:3],cv2.COLOR_BGR2GRAY)
        frame=(gray*alpha+197*(1-alpha)).astype(np.uint8)
        pts,d=features(frame,(alpha>.45).astype('uint8')*255)
        if len(pts)<6: raise ValueError((key,len(pts)))
        desc.append(d.astype(np.uint8))
        xy.append(pts.astype(np.float16))
        offset.append(offset[-1]+len(pts))
        names.append(row['operator'])
        labels.append(row['name']+' · '+row['skin'])
    models = len(rows)
    temp = Path(output).with_suffix('.tmp.npz')
    np.savez_compressed(temp,desc=np.concatenate(desc),xy=np.concatenate(xy),
                        offset=np.int32(offset),names=names[:models],labels=labels[:models])
    temp.replace(output)
    print('operators,models,poses,features',len(set(names)),models,len(extra)+1,offset[-1])

if __name__=='__main__':
    if len(sys.argv) not in (3,5):
        raise SystemExit(__doc__)
    assets = Path(__file__).parent / 'assets'
    build(sys.argv[1],sys.argv[2],assets/'front_index.npz')
    if len(sys.argv)==5:
        build(sys.argv[1],sys.argv[3],assets/'front_poses.npz',sys.argv[4:])
