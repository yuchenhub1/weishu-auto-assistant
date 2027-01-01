import cv2,sys,csv
cv2.setNumThreads(1)
from pathlib import Path
from unittest.mock import Mock,patch
import core,live_preview,coin_feedback
from test_catalog import CatalogTest,builtins

def run(cap,first,ref):
 f=CatalogTest()
 f.setUp()
 f.cfg.coin_fast_drag=bool(int(sys.argv[2]))
 f.cfg.money_region_left,f.cfg.money_region_top=1788,808
 f.cfg.money_region_width,f.cfg.money_region_height=44,26
 f.e._coin_digits=live_preview._money(())
 b=f.b
 b.coins={0}
 logs=[]
 f.e._log=logs.append
 clock=0.
 release=None
 grabs=[]
 before=first-5
 assert cap.set(1,before)
 n=before-1
 data={}
 def frame(i):
  nonlocal n
  while n<i:
   assert cap.grab()
   n+=1
  if i not in data:
   assert i==n
   ok,image=cap.retrieve()
   assert ok and abs(cap.get(0)/1000-n/60)<.01
   data[i]=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
  return data[i]
 def wait(t):
  nonlocal clock
  clock+=t
  return False
 def grab(rect):
  x,y,w,h=rect
  idx=first+10 if b.state=='dragging' else before
  if b.moves:
   idx=ref+round((clock-release)*60)
   grabs.append(idx)
  return frame(idx)[y:y+h,x:x+w]
 b.grab=grab
 orig=b.drag
 def drag(*a,**kw):
  nonlocal release
  orig(*a,**kw)
  release=clock
 b.drag=drag
 f.e._stop_event.wait=wait
 with patch('core.time.perf_counter',side_effect=lambda:clock):
  result=f.e._use_equipment_coins(f.cfg,builtins(),700,685,Mock(),economy=True)
 print(first,ref,result,round((clock-release)*1000) if release else None,grabs,logs[-2:],len(b.moves),len(b.clicks),flush=True)
cap=cv2.VideoCapture(sys.argv[1],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
rows={int(r[1]):[int(i) for i in r[3:5]] for r in list(csv.reader(open(Path(__file__).resolve().parent/'docs'/'V2.17'/'事件帧.csv',encoding='utf-8-sig')))[1:] if r[0]=='short'}
for start,end in [(5078,5160),(8403,8464),(13223,13320),(15870,16025)]:
 first=max(i for i in range(start,end) if rows[i][1] and not rows[i-1][1])
 ref=next(i for i in range(first,end) if not rows[i][1])
 run(cap,first,ref)
cap.release()
