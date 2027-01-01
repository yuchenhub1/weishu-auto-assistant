"""Train a single-class, single-anchor YOLO grid detector for the bench (CPU).
Usage: python train_bench.py clean.png 1200 path/to/refs [output.onnx]
The clean capture must have slots 1,2,3,8,9,10 occupied.
For training only. No training dependencies in the desktop app.
"""
from pathlib import Path
import sys
import numpy as np
import cv2
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.manual_seed(127)
cv2.setNumThreads(1)
rng = np.random.default_rng(273)
from train_rows import Rows, XS, resample
rows = Rows(sys.argv[1], sys.argv[3], rng)
row = rows.row
output = sys.argv[4] if len(sys.argv)>4 else 'assets/bench_yolo.onnx'

def example():
    canvas, slots = rows.draw()
    positions = [(XS[i]+20,48) for i in slots]
    z = rng.uniform(.91,1.08)
    tx,ty = 320*(1-z)+rng.uniform(-12,12),48*(1-z)+rng.uniform(-12,12)
    a=cv2.warpAffine(canvas, np.float32([[z,0,tx],[0,z,ty]]), (640,96),
                     borderMode=cv2.BORDER_REPLICATE)
    a=cv2.convertScaleAbs(a,alpha=rng.uniform(.56,1.18),beta=rng.uniform(-12,14))
    a=resample(a,rng)
    if rng.random()<.15:
        a=cv2.GaussianBlur(a,(3,3),.55)
    target=np.zeros((5,6,40),np.float32)
    if rng.random() < .035:
        a[:]=rng.integers(0,220,size=(1,1,3))
        return a,target
    for x,y in positions:
        cx,cy=(x*z+tx)/16,(y*z+ty)/16
        target[:,int(cy),int(cx)]=[1,cx%1,cy%1,np.log(z),np.log(z)]
    return a,target


def block(c,n,s=1):
    return nn.Sequential(nn.Conv2d(c,n,3,s,1,bias=False),nn.BatchNorm2d(n),nn.LeakyReLU(.1))


net=nn.Sequential(block(3,8,2),block(8,16,2),block(16,24,2),block(24,32),
                  block(32,48,2),block(48,48),block(48,32),nn.Conv2d(32,5,1))
opt=torch.optim.AdamW(net.parameters(),lr=.003)
steps=int(sys.argv[2]) if len(sys.argv)>2 else 800
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
for k in range(steps):
    images,targets=zip(*(example() for _ in range(12)))
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255.
    y=torch.from_numpy(np.stack(targets))
    p=net(x)
    obj=y[:,0]
    weight=1+obj*5
    focal=(p[:,0].sigmoid()-obj).abs().pow(1.5)
    loss_obj=(F.binary_cross_entropy_with_logits(p[:,0],obj,reduction='none')*weight*focal).sum()/obj.sum().clamp_min(1)
    loc=((p[:,1:3].sigmoid()-y[:,1:3])**2).sum(1)
    wh=((p[:,3:]-y[:,3:])**2).sum(1)
    loss=loss_obj+((6*loc+wh)*obj).sum()/obj.sum().clamp_min(1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    schedule.step()
    if k%100==99 or k==steps-1:
        net.eval()
        with torch.no_grad():
            pred=net(torch.from_numpy(row).permute(2,0,1).float().unsqueeze(0)/255.)[0]
            print(k+1,round(loss.item(),4),[(int(j),int(i),round(pred[0,i,j].sigmoid().item(),2)) for i,j in torch.nonzero(pred[0]>0)],flush=True)
        if k==steps-1 or k%400==399:
            print(rows.describe(),flush=True)
            torch.onnx.export(net,torch.zeros(1,3,96,640),output,
                          opset_version=12,input_names=['bgr'],output_names=['grid'])
        net.train()
