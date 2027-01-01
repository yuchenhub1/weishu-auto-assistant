"""Offline synthesis of 640x96 rows from a labelled capture and static reference crops."""
from pathlib import Path
import hashlib
import numpy as np
import cv2

XS = [round((291+i*121.25)/3) for i in range(10)]
FILLED = (0,1,2,7,8,9)

def frame(path):
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    if bgr.shape[:2] == (1112,1922):
        bgr = bgr[31:-1,1:-1]
    if bgr.shape[:2] == (1141,1934):
        bgr = bgr[42:1122,1:1921]
    if bgr.shape[:2] != (1080,1920):
        raise ValueError(f"Expected 1920x1080 client in {path}")
    return bgr

def reference_split(folder, heldout):
    # Fixed appearance split, shared by both detectors. No holdout screenshots.
    paths = sorted(Path(folder).glob("*.png"))
    selected = [p for p in paths if (hashlib.sha256(p.stem.encode()).digest()[0] < 26) == heldout]
    if not selected:
        raise ValueError("Please supply the unpacked refs folder")
    return selected

class Rows:
    def __init__(self, capture, refs, rng, heldout=False):
        self.rng = rng
        self.row = cv2.resize(frame(capture)[525:813], (640,96), interpolation=cv2.INTER_AREA)
        self.tiles = [self.row[18:78,x:x+40].copy() for x in XS]
        self.sprites = []
        for p in reference_split(refs, heldout):
            im = cv2.imdecode(np.fromfile(p, np.uint8), -1)
            if im.shape != (194,216,4):
                raise ValueError(p)
            # Preserve aspect ratio, even when an accessory extends across slot boundaries.
            self.sprites.append(cv2.resize(im, (72,65), interpolation=cv2.INTER_AREA))
        self.used = set()
        self.count = self.obstructed = self.new = self.distractors = 0

    def describe(self):
        return dict(rows=self.count, appearances=len(self.used), synthetic_units=self.new,
                    occlusions=self.obstructed, distractors=self.distractors)

    def draw(self, synthetic_only=False, heavy=False):
        rng = self.rng
        self.count += 1
        canvas = self.row.copy()
        slots = []
        flags = rng.random(10) < rng.uniform(.12,.98)
        for i, x in enumerate(XS):
            tile = self.tiles[int(rng.integers(3,7))].copy()
            occupied = flags[i]
            unit = self.tiles[rng.choice(FILLED)]
            if occupied:
                slots.append(i)
                if synthetic_only or rng.random() < .72:
                    k = int(rng.integers(len(self.sprites)))
                    self.new += 1
                    self.used.add(k)
                    w = int(rng.integers(57,75))
                    h = round(w*65/72)
                    left = 20-w//2+int(rng.integers(-2,3))
                    top = 54-round(w*56/72)+int(rng.integers(-2,3))
                    sprite = cv2.resize(self.sprites[k],(w,h))
                    lo,hi = max(0,top),min(60,top+h)
                    pic = sprite[lo-top:hi-top, -left:40-left]
                    alpha = pic[:,:,3:4].astype(np.float32)/255.
                    tile[lo:hi] = pic[:,:,:3]*alpha + tile[lo:hi]*(1-alpha)
                    if rng.random() < (.60 if heavy else .90):
                        tile[:14,:34] = unit[:14,:34]
                else:
                    tile[:] = unit
                if rng.random() < (.70 if heavy else .25):
                    self.obstructed += 1
                    # Equipment / effect over a single part of the operator.
                    u,v = int(rng.integers(0,22)),int(rng.integers(0,41))
                    roi = tile[v:v+14,u:u+18]
                    color = rng.integers(30,255,3).astype(np.uint8)
                    roi[:] = roi*.3 + color*.7
            elif rng.random()<.23:
                self.distractors += 1
                if rng.random() < .5:
                    tile[:13,:34] = unit[:13,:34]
                else:
                    cv2.circle(tile,(int(rng.integers(5,35)),28),int(rng.integers(4,11)),(240,245,245),2)
            canvas[18:78,x:x+40] = tile
        return canvas, slots

def resample(x, rng):
    # Simulate 720p..2160p scaling and resampling of the original user interface.
    h,w = x.shape[:2]
    if rng.random()<.40:
        scale = rng.choice((.67,.77,.83,1.33,1.5,2.0))
        x = cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        return cv2.resize(x, (w,h), interpolation=cv2.INTER_AREA)
    return x
