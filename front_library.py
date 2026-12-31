"""PRTS 战斗正面特征索引。只处理备战区候选格，商店模板保持独立。"""
from __future__ import annotations
import sys
import threading
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import cv2
import numpy as np


def features(gray, mask=None):
    # Smaller features on hair/clothing survive character movement better than whole sprites.
    points, desc = cv2.SIFT_create(nfeatures=205, contrastThreshold=.024).detectAndCompute(gray, mask)
    if desc is None:
        return np.empty((0,2),np.float32), np.empty((0,128),np.float32)
    return np.float32([p.pt for p in points]), desc


@dataclass(frozen=True)
class Match:
    label: str
    id: int
    votes: int
    error: float
    pose: int = 0  # 0、1、2 为原模型姿态，3 为录像本体特征


class Gameplay:
    """Fast path for manually vetted in-game body descriptors."""
    def __init__(self,path,labels):
        with np.load(path,allow_pickle=False) as bank:
            ids=bank['ids']
            off=bank['offset']
            self.xy=bank['xy'].astype(np.float32)
            self.des=bank['desc'].astype(np.float32)
            if (ids.ndim!=1 or not len(ids) or ids.min()<0 or ids.max()>=len(labels)
                    or bank['labels'].tolist()!=[labels[i] for i in ids]
                    or off.shape!=(len(ids)+1,) or off[0]!=0 or np.min(np.diff(off))<12
                    or self.xy.shape!=(off[-1],2) or self.des.shape!=(off[-1],128)
                    or not np.isfinite(self.xy).all()):
                raise ValueError("实战样本和正面识别库不匹配")
        self.labels=labels
        self.ids=np.repeat(ids,np.diff(off))
        self.sample_count=len(ids)
        self.models=len(set(ids))

    def identify(self,pts,desc):
        if len(pts)<14:
            return None
        pairs=cv2.BFMatcher(cv2.NORM_L2).match(desc,self.des)
        votes={}
        for m in pairs:
            if m.distance>248:continue
            j=m.trainIdx
            a,b=self.xy[j]
            x,y=pts[m.queryIdx]
            if abs(x-a)>19 or abs(y-b)>19:continue
            votes.setdefault(int(self.ids[j]),[]).append((j,m.queryIdx))
        if not votes:return None
        ranked=sorted(votes,key=lambda k:-len(votes[k]))
        model=ranked[0]
        support=votes[model]
        if len(support)<14 or (len(ranked)>1 and len(votes[ranked[1]])*2>=len(support)):
            return None
        src,dst=zip(*support)
        source=self.xy[list(src)]
        target=pts[list(dst)]
        mat,inside=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
                                               ransacReprojThreshold=3.6,maxIters=120)
        if mat is None or not .83<mat[0,0]<1.18 or abs(mat[1,0])>.14:
            return None
        keep=inside.ravel().astype(bool)
        loc=target[keep]
        count=min(len(np.unique(np.round(x/3),axis=0)) for x in (loc,source[keep]))
        if count<13 or np.ptp(loc[:,1])<34 or np.ptp(loc[:,0])<20:
            return None
        err=float(np.median(np.linalg.norm(source[keep]@mat[:,:2].T+mat[:,2]-loc,axis=1)))
        return Match(self.labels[model],model,count,err,3)


class Library:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as archive:
            self.labels = archive["labels"].tolist()
            self.names = archive["names"].tolist()
            self.xy = archive["xy"].astype(np.float32)
            self.offset = archive["offset"]
            self.des = archive["desc"].astype(np.float32)
        self.ids = np.repeat(np.arange(len(self.labels),dtype=np.int32),np.diff(self.offset))
        # PRTS 为不同模式的近同外观分配不同 ID。保留每个样本独立投票，
        # 只在判定身份和检查候选冲突时按卫戍模式归组，时装保持独立。
        self.groups = list(range(len(self.labels)))
        defaults = {s.removesuffix(" · 默认"):i for i,s in enumerate(self.labels) if s.endswith(" · 默认")}
        for preferred, aliases in (
            ("Pith(卫戍协议)", ("Pith",)),
            ("Sharp(卫戍协议)", ("Sharp", "领主·Sharp")),
            ("Touch(卫戍协议)", ("Touch",)),
            ("Stormeye(卫戍协议)", ("Stormeye",)),
            ("郁金香(卫戍协议)", ("郁金香",)),
            ("暮落", ("暮落(集成战略)",)),
            ("预备干员-先锋(卫戍协议)", ("预备干员-近战",)),
            ("预备干员-辅助(卫戍协议)", ("盟约·辅助干员",)),
            ("预备干员-医疗(卫戍协议)", ("预备干员-后勤",)),
            ("预备干员-术师(卫戍协议)", ("预备干员-术师",)),
            ("预备干员-狙击(卫戍协议)", ("预备干员-狙击",)),
            ("预备干员-重装(卫戍协议)", ("预备干员-重装",)),
        ):
            for alias in aliases:
                if preferred in defaults and alias in defaults:
                    self.groups[defaults[alias]] = defaults[preferred]
        if (self.des.shape!=(len(self.ids),128) or len(self.xy)!=len(self.ids)
                or len(self.labels)!=len(self.names)):
            raise ValueError('特征库索引不完整')
        # 使用单份 FLANN 作候选召回。额外姿态常驻 uint8，按需转换候选，
        # 同一张脸在不同姿态中的票数不能相加。
        self.views = [(self.des, self.xy, self.offset)]
        poses = Path(path).with_name("front_poses.npz")
        if poses.is_file():
            with np.load(poses,allow_pickle=False) as bank:
                offset, xy, desc = bank["offset"], bank["xy"], bank["desc"]
                n = len(self.labels)
                if (bank["labels"].tolist()!=self.labels or bank["names"].tolist()!=self.names
                        or offset.shape!=(2*n+1,) or offset[0]!=0 or np.min(np.diff(offset))<6
                        or desc.shape!=(offset[-1],128) or xy.shape!=(offset[-1],2)):
                    raise ValueError("待机姿态索引与正面识别库不一致")
                for i in (0,n):
                    self.views.append((desc, xy, offset[i:i+n+1]))
        self.gameplay=None
        extra=Path(path).with_name("gameplay.npz")
        if extra.is_file():
            self.gameplay=Gameplay(extra,self.labels)
        self.lock=threading.Lock()
        self.index = cv2.flann_Index(self.des,dict(algorithm=1,trees=4))

    def __len__(self):
        return len(self.labels)

    def match(self, tile, debug=False):
        gray=tile if tile.ndim==2 else cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
        pts,des=features(gray)
        if len(pts)<6:return [] if debug else None
        # Debug and rebuild must always use independent original references.
        if self.gameplay is not None and not debug:
            direct=self.gameplay.identify(pts,des)
            if direct is not None:
                return direct
        with self.lock:
            idx,dist=self.index.knnSearch(des,6,params={"checks":96})
        owners=self.ids[idx]
        # Find candidates across skins first. Recheck with exact descriptor distances
        # and a single scale/translation supported by independent image locations.
        score=np.bincount(owners.ravel(),weights=np.maximum(0,1-np.sqrt(dist)/365).ravel()**2,
                          minlength=len(self.labels))
        matches=[]
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        shortlist = np.argsort(-score)[:14]
        strongest = 0
        for rank, k in enumerate(shortlist):
            if score[k]<=0:break
            best_pose = None
            # 名次靠后的弱候选仍要参与原版复核。只有已确认强命中时，
            # 才对剩余低分候选省略额外姿态。遮挡、低分和冲突时继续全查。
            views = self.views
            if rank >= 3 and strongest >= 12 and score[k] < .10*score[shortlist[0]]:
                views = views[:1]
            for phase, (descs, coords, offset) in enumerate(views):
                a,b=offset[k:k+2]
                if b-a<6:continue
                candidate = descs[a:b].astype(np.float32, copy=False)
                pairs = matcher.knnMatch(des, candidate, k=2)
                good = [p for p,q in pairs if p.distance<.81*q.distance and p.distance<330]
                if len(good)<5:continue
                source = coords[a:b][[p.trainIdx for p in good]].astype(np.float32, copy=False)
                target = pts[[p.queryIdx for p in good]]
                mat,inliers=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
                                                        ransacReprojThreshold=4.2,maxIters=300)
                if mat is None:continue
                scale=np.hypot(mat[0,0],mat[1,0])
                x,y=mat @ np.array([108,168,1.])
                if not (.51<scale<1.56 and mat[0,0]>.87*scale and
                        abs(x-gray.shape[1]/2)<gray.shape[1]*.31 and
                        abs(y-162)<45):continue
                keep=inliers.ravel().astype(bool)
                t=target[keep]
                votes=len(np.unique(np.round(t/3),axis=0))
                if votes<5 or np.linalg.norm(np.ptp(t,axis=0))<21:continue
                err=float(np.median(np.linalg.norm(source[keep]@mat[:,:2].T+mat[:,2]-t,axis=1)))
                if best_pose is None or (votes,-err)>(best_pose.votes,-best_pose.error):
                    best_pose = Match(self.labels[k],int(k),votes,err,phase)
            if best_pose is not None:
                matches.append(best_pose)
                strongest = max(strongest, best_pose.votes)
        matches.sort(key=lambda m:(-m.votes,m.error))
        if debug:return matches
        if not matches or matches[0].votes<6:return None
        best = matches[0]
        group = self.groups[best.id]
        if any(self.groups[m.id]!=group and m.votes>=best.votes-1 for m in matches[1:]):
            return None
        return Match(self.labels[group], group, best.votes, best.error, best.pose)


@lru_cache(maxsize=1)
def load():
    path=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))/'assets'/'front_index.npz'
    return Library(path) if path.is_file() else None
