"""Replay calibration on source images and a separate holdout, plus synthesized rows.
Usage: python check_detectors.py annotated.png clean.png holdout.jpg refs [bench.onnx regions.onnx]
"""
from pathlib import Path
import sys
import cv2
import numpy as np
import regions, bench_editor
from train_rows import Rows, frame, resample, FILLED

cv2.setNumThreads(1)

def shots(paths, bench, model):
    import core
    templates=core.load_money_digit_templates(sorted(Path("assets/money_digits").glob("*.png")))
    total=bench_correct=five=coins=0
    for path, expected, cash in zip(paths, ({0,1,2,3,9},set(FILLED),{0,1,2,3}), (21,34,6)):
        bgr=frame(path)
        for w,h in [(1280,720),(1366,768),(1536,864),(1600,900),(1920,1080),(2560,1440),(3200,1800),(3840,2160)]:
            total+=1
            rgb=cv2.resize(bgr,(w,h))[:,:,::-1].copy()
            boxes,hits=bench_editor.detect(rgb,bench)
            correct=set(hits)==expected
            rects,conf=regions.detect(rgb,model)
            try:
                regions.validate(rects,(w,h))
                ok=all(max(abs(a-b) for a,b in zip(box,regions.scale_rect(ref,w,h))) <= 7*w/1920 for box,ref in zip(rects,regions.REFERENCE))
            except ValueError:
                ok=False
            n=None
            if rects[4]:
                left,top,right,bottom=rects[4]
                def grab(b):
                    x,y,ww,hh=b
                    return rgb[y:y+hh,x:x+ww]
                chip=regions.money_chip(grab,(left,top,right-left,bottom-top))
                if chip is not None:
                    n=(core.read_money_amount(chip,templates) or (None,))[0]
            print(cash,w,'hits',sorted(hits),'dx,dy',boxes[0][0]-291,boxes[0][1]-579,'five',ok,'read',n,flush=True)
            if not ok: print(rects)
            bench_correct+=correct
            five+=ok
            coins+=n==cash
    print('captures/scales:',total,'correct bench',bench_correct,'correct regions',five,'digits',coins,flush=True)
    return bench_correct == five == coins == total

def synthesized(clean, refs, model, count=120):
    rng=np.random.default_rng(9034)
    sims=Rows(clean,refs,rng,heldout=True)
    for occlusion in (False,True):
        tp=fp=fn=0
        for _ in range(count):
            bgr,slots=sims.draw(synthetic_only=True,heavy=occlusion)
            row=resample(cv2.convertScaleAbs(bgr,alpha=rng.uniform(.58,1.10)),rng)
            canvas=np.zeros((1080,1920,3),np.uint8)
            canvas[525:813]=cv2.resize(row,(1920,288))[:,:,::-1]
            _,hits=bench_editor.detect(canvas,model)
            tp+=len(set(hits)&set(slots))
            fp+=len(set(hits)-set(slots))
            fn+=len(set(slots)-set(hits))
        print('heavy occlusion',occlusion, 'TP FP FN',tp,fp,fn,'precision/recall',round(tp/max(tp+fp,1),4),round(tp/max(tp+fn,1),4),flush=True)
    print('holdout:',sims.describe())

if __name__=='__main__':
    bench,regions_path=sys.argv[5:7] or ('assets/bench_yolo.onnx','assets/regions_yolo.onnx')
    ok=shots(sys.argv[1:4],bench,regions_path)
    synthesized(sys.argv[2],sys.argv[4],bench)
    raise SystemExit(0 if ok else 1)

