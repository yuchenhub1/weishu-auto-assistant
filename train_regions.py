"""Train the five-class YOLO grid model on aligned local captures; not used at runtime.
Usage: python train_regions.py annotated.png clean.jpg 1050 path/to/refs [output.onnx]
Both inputs must depict the same 1920x1080 UI layout; money labels below are 21 and 34.
"""
import sys
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

torch.set_num_threads(1)
torch.manual_seed(532)
cv2.setNumThreads(1)
rng=np.random.default_rng(874)
from train_rows import Rows, resample
rows=Rows(sys.argv[2],sys.argv[4],rng)
output=sys.argv[5] if len(sys.argv)>5 else 'assets/regions_yolo.onnx'
images=[]
for path in sys.argv[1:3]:
    im=cv2.imdecode(np.fromfile(path,np.uint8),1)
    if im.shape[:2]==(1141,1934): im=im[42:1122,1:1921]
    if im.shape[:2]==(1112,1922): im=im[31:1111,1:1921]
    assert im.shape[:2]==(1080,1920)
    images.append(cv2.resize(im[440:],(384,128),interpolation=cv2.INTER_AREA))

# Left, top, right, bottom in the game client. Never train on the currency frame.
labels=np.float32([[362,800,1674,1079],[273,589,1503,781],[786,542,1372,669],
                   [1702,672,1901,758],[1797,810,1824,833]])
anchors=np.float32([[1312,279],[1230,192],[586,127],[199,86],[30,23]])

def sample():
    src=int(rng.random()<.68)
    img=images[src].copy()
    rects=labels.copy()
    if src: rects[-1]=[1793,809,1828,832]
    if rng.random()<.36:
        # Shuffle card interiors while preserving frame geometry.
        other=images[1-src]
        for j in range(6):
            x=73+j*44
            u=73+rng.integers(6)*44
            img[82:125,x:x+39]=other[82:125,u:u+39]
    if rng.random() < .55:
        # Independent mixed bench compositions while preserving the labels.
        bench,_ = rows.draw()
        img[28:64,58:300] = cv2.resize(bench[18:78,97:500],(242,36),interpolation=cv2.INTER_AREA)
    if rng.random() < .24:
        # Randomize individual equipment positions, icons and upper-edge occlusion.
        for slot in rng.choice(5, size=int(rng.integers(1,6)), replace=False):
            u = 157+23*slot
            if rng.random()<.5:
                cv2.circle(img,(u+11,34),7,tuple(int(c) for c in rng.integers(10,235,3)),-1)
            else:
                img[21:39,u:u+22] = images[1-src][21:39,u:u+22]
    if rng.random() < .25:
        # Vary occupancy of the fixed two-digit window without shifting the icon.
        img[74:79,359:366] = (9,12,15)
        text = str(int(rng.integers(1,100)))
        cv2.putText(img,text,(362-2*len(text),78),cv2.FONT_HERSHEY_SIMPLEX,.17,(0,195,255),1,cv2.LINE_AA)
        rects[-1]=[1793,809,1828,832]
    z=rng.uniform(.93,1.025)
    tx,ty=192*(1-z)+rng.uniform(-8,8),64*(1-z)+rng.uniform(-5,4)
    x=cv2.warpAffine(img,np.float32([[z,0,tx],[0,z,ty]]),(384,128),
                     borderMode=cv2.BORDER_REPLICATE)
    x=cv2.convertScaleAbs(x,alpha=rng.uniform(.69,1.14),beta=rng.uniform(-13,15))
    x=resample(x,rng)
    target=np.zeros((5,5,8,24),np.float32)
    if rng.random()<.06:
        x[:]=rng.integers(0,220,size=(1,1,3))
        return x,target
    for i,(l,t,r,b) in enumerate(rects):
        cx=((l+r)*z/10+tx)/16
        cy=((t+b-880)*z/10+ty)/16
        target[i,:,int(cy),int(cx)]=[1,cx%1,cy%1,np.log(z*(r-l)/anchors[i,0]),np.log(z*(b-t)/anchors[i,1])]
    return x,target

def block(c,n,s=1):
    return nn.Sequential(nn.Conv2d(c,n,3,s,1,bias=False),nn.BatchNorm2d(n),nn.LeakyReLU(.1))

net=nn.Sequential(block(3,12,2),block(12,20,2),block(20,28,2),block(28,36),
                  block(36,48,2),block(48,64),block(64,48),nn.Conv2d(48,25,1))
steps=int(sys.argv[3]) if len(sys.argv)>3 else 950
opt=torch.optim.AdamW(net.parameters(),lr=.003)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
for step in range(1,steps+1):
    batch,targets=zip(*(sample() for _ in range(12)))
    x=torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float()/255.
    y=torch.from_numpy(np.stack(targets))
    p=net(x).reshape(-1,5,5,8,24)
    obj=y[:,:,0]
    focal=(p[:,:,0].sigmoid()-obj).abs().pow(1.5)
    cls=F.binary_cross_entropy_with_logits(p[:,:,0],obj,reduction='none')*(1+obj*7)*focal
    loc=((p[:,:,1:3].sigmoid()-y[:,:,1:3])**2).sum(2)
    wh=((p[:,:,3:]-y[:,:,3:])**2).sum(2)
    loss=(cls+(8*loc+2*wh)*obj).sum()/obj.sum().clamp_min(1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    schedule.step()
    if step%100==0 or step==steps:
        net.eval()
        with torch.no_grad():
            results=net(torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255.)
            print(step,round(loss.item(),4),results[:,::5].sigmoid().amax((2,3)).numpy().round(2),flush=True)
        net.train()
net.eval()
torch.onnx.export(net,torch.zeros(1,3,128,384),output,
                  opset_version=12,input_names=['bgr'],output_names=['regions'])

print(rows.describe())
