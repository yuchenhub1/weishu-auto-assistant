"""Read the small price badge in one calibrated six-card shop slot."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np


@lru_cache(maxsize=1)
def _badges():
    with np.load(Path(__file__).parent/'assets/shop_prices.npz',allow_pickle=False) as z:
        chips=z['rgb']
    # Green stays bright for both normal gold digits and discounted cyan digits.
    return np.ascontiguousarray(chips[:,:,:,1])


def price(shot, center_x):
    """0 is free. An absent or ambiguous badge is None, never a guessed price."""
    if (shot is None or getattr(shot,'ndim',0)!=3 or shot.shape[2]!=3
            or shot.dtype!=np.uint8 or not 0<=center_x<shot.shape[1]):
        return None
    h,w=shot.shape[:2]
    if w<480 or h<56:
        return None
    scale=w/1313
    slot=int(center_x*6//w)
    x=106+slot*219
    patch=shot[:round(70*scale),round((x-37)*scale):round((x+37)*scale)]
    if patch.shape[0]<round(50*scale):
        return None
    rgb=cv2.resize(patch,(74,70),interpolation=cv2.INTER_LINEAR)
    green=np.ascontiguousarray(rgb[:,:,1])
    refs=_badges()
    # First find the shared rim. Separate correlation inside the rim prevents a
    # similar border or missing digit from accidentally winning a price vote.
    rim=cv2.matchTemplate(green,refs[0],cv2.TM_CCOEFF_NORMED)
    _,_,_,(l,t)=cv2.minMaxLoc(rim)
    if t<1 or t>22:
        return None
    window=green[t+6:t+34,l+12:l+38]
    scores=[]
    for digit,ref in enumerate(refs):
        corr=cv2.matchTemplate(window,ref[9:31,15:35],cv2.TM_CCOEFF_NORMED)
        scores.append((float(corr.max()),digit))
    scores.sort(reverse=True)
    score,digit=scores[0]
    if score<.80 or score-scores[1][0]<.10:
        return None
    full=green[t-1:t+41,l-1:l+51] if l>=1 else None
    if full is None or full.shape!=(42,52):
        return None
    if cv2.matchTemplate(full,refs[digit],cv2.TM_CCOEFF_NORMED).max()<.70:
        return None
    return digit
