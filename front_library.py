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


@lru_cache(maxsize=20)
def _tile_features(shape, pixels):
    # 只缓存两排原始灰度格的 SIFT 结果。整格逐字节相同才能复用，绝不缓存身份。
    return features(np.frombuffer(pixels, np.uint8).reshape(shape))


def _norm2(desc):
    return np.einsum('ij,ij->i', desc, desc)


def _distances(query, qnorm, reference, rnorm):
    # SIFT 各维是 0..255 的整数，128 维平方和及两倍点积均小于 2**24。
    # 用一次矩阵乘法求完整欧氏距离表，float32 可以精确表示这些整数。
    d = query @ reference.T
    d *= -2
    d += rnorm
    d += qnorm[:, None]
    return d


def _nearest(query, qnorm, reference, rnorm, *, two=False):
    """只保留最近邻序号和距离，不保存命中、投票或坐标判断。"""
    d = _distances(query, qnorm, reference, rnorm)
    best = d.argmin(axis=1)
    rows = np.arange(len(query))
    first = np.sqrt(d[rows, best])
    if not two:
        return best, first
    d[rows, best] = np.inf
    return best, first, np.sqrt(d.min(axis=1))


def _pairs(query, qnorm, reference, rnorm=None, cache=None, key=None):
    """保留原 BFMatcher 的最近邻顺序、次近邻比值和距离门槛。"""
    result = cache.get(key) if cache is not None else None
    if result is None:
        if rnorm is None:
            rnorm = _norm2(reference)
        result = _nearest(query, qnorm, reference, rnorm, two=True)
        if cache is not None:
            cache[key] = result
    best, first, second = result
    # 原版 DMatch.distance 先取 float32 平方根，再用 Python 双精度乘 0.81。
    good = np.flatnonzero((first < .81 * second.astype(np.float64)) & (first < 330))
    return good, best[good]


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
        self.norm = _norm2(self.des)
        reference, norm = self.des, self.norm

        @lru_cache(maxsize=20)
        def nearest(packed):
            query = np.frombuffer(packed, np.float32).reshape(-1, 128)
            return _nearest(query, _norm2(query), reference, norm)

        self._nearest = nearest

    def identify(self,pts,desc):
        if len(pts)<14:
            return None
        if len(desc) <= 220 and desc.dtype == np.float32:
            nearest, distances = self._nearest(desc.tobytes())
        else:
            nearest, distances = _nearest(desc, _norm2(desc), self.des, self.norm)
        valid = ((distances <= 248)
                 & (np.abs(pts - self.xy[nearest]) <= 19).all(axis=1))
        votes={}
        for i in np.flatnonzero(valid):
            j = nearest[i]
            votes.setdefault(int(self.ids[j]),[]).append((j,i))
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
            self.des = archive["desc"]
            if self.des.dtype != np.uint8:
                self.des = self.des.astype(np.float32, copy=False)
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
        # OpenCV FLANN 会留存独立的浮点样本副本。先构建索引再加载其它姿态，
        # 避免建树时同时持有全部图库。三套姿态均保留原始字节，按需转换候选，
        # 同一张脸在不同姿态中的票数不能相加。
        self.index = cv2.flann_Index(self.des.astype(np.float32, copy=False),
                                     dict(algorithm=1,trees=4))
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
        # 缓存仅归当前索引所有。相同的描述子可以复用召回结果，坐标和票数重新复核。
        index, lock, views = self.index, self.lock, self.views

        @lru_cache(maxsize=20)
        def neighbors(packed):
            des = np.frombuffer(packed, np.float32).reshape(-1, 128)
            with lock:
                idx, dist = index.knnSearch(des, 6, params={"checks": 96})
            # 每个描述子序列最多 14 个候选 × 3 姿态，复用的是对应点距离。
            return idx, dist, {}

        self._neighbors = neighbors

        @lru_cache(maxsize=72)
        def reference(k, phase):
            # 同一姿态在相邻帧反复参与比对，限制常驻 float32 副本数量。
            descs, coords, offset = views[phase]
            a, b = offset[k:k+2]
            candidate = descs[a:b].astype(np.float32, copy=False)
            return candidate, _norm2(candidate), coords[a:b]

        self._reference = reference

    def __len__(self):
        return len(self.labels)

    def match(self, tile, debug=False):
        gray=tile if tile.ndim==2 else cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
        cache = not debug and gray.dtype == np.uint8 and gray.size <= 180 * 121
        pts,des = _tile_features(gray.shape, gray.tobytes()) if cache else features(gray)
        if len(pts)<6:return [] if debug else None
        # Debug and rebuild must always use independent original references.
        if self.gameplay is not None and not debug:
            direct=self.gameplay.identify(pts,des)
            if direct is not None:
                return direct
        if cache:
            idx, dist, distances = self._neighbors(des.tobytes())
        else:
            distances = None
            with self.lock:
                idx, dist = self.index.knnSearch(des, 6, params={"checks": 96})
        owners=self.ids[idx]
        # Find candidates across skins first. Recheck with exact descriptor distances
        # and a single scale/translation supported by independent image locations.
        score=np.bincount(owners.ravel(),weights=np.maximum(0,1-np.sqrt(dist)/365).ravel()**2,
                          minlength=len(self.labels))
        matches=[]
        qnorm = _norm2(des)
        shortlist = np.argsort(-score)[:14]
        strongest = 0
        for rank, k in enumerate(shortlist):
            if score[k]<=0:break
            best_pose = None
            # 名次靠后的弱候选仍要参与原版复核。只有已确认强命中时，
            # 才对剩余低分候选省略额外姿态。遮挡、低分和冲突时继续全查。
            phases = len(self.views)
            if rank >= 3 and strongest >= 12 and score[k] < .10*score[shortlist[0]]:
                phases = 1
            for phase in range(phases):
                candidate, norm, coords = self._reference(k, phase)
                if len(candidate)<6:continue
                good, refs = _pairs(des, qnorm, candidate, norm, distances, (k, phase))
                if len(good)<5:continue
                # 内点去重后的票数不会高于原始配对数。保留所有可能并列、
                # 只差一票或同一外观误差更小的姿态。调试模式仍输出全部候选。
                if not debug and len(good) < strongest - 1:continue
                if best_pose is not None and len(good) < best_pose.votes:continue
                source = coords[refs].astype(np.float32, copy=False)
                target = pts[good]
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


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load():
    path=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))/'assets'/'front_index.npz'
    return Library(path) if path.is_file() else None


def load():
    # 启动检查与截图测试可能同时首次进入。先持锁再查缓存，避免构建两份 FLANN。
    with _load_lock:
        return _load()


load.cache_clear = _load.cache_clear
load.cache_info = _load.cache_info
