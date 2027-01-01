"""Run from the source root. Arguments: recording, complete application folder, output directory."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import cv2,numpy as np,csv,collections
import core, screen_test, regions
cv2.setNumThreads(1)
video,app,out=map(Path,sys.argv[1:4])
app=app.resolve()
out.mkdir(exist_ok=True,parents=True)
cfg=core.load_config_file(app/'config.json')
for seq in (cfg.templates,cfg.template_bodies,cfg.reward_exclude_templates,cfg.coin_templates):
    seq[:]=[str(app/x) if x else '' for x in seq]
cfg.money_templates=[str(p) for p in sorted(Path('assets/money_digits').glob('*.png'))]
cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS)
total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
rows=[]
t0=time.time()
sampled={}
with (out/'screen.csv').open('w',encoding='utf-8-sig',newline='') as fh:
    w=csv.writer(fh)
    w.writerow(['区段','轮次','秒','高度','商店状态','UI检测','采用比例','商店格数','备战格数','装备格数','金额','检出五区数','待补画区域','提示','分析毫秒','同帧复现'])
    for k in range(128):
        target=int(total*(k+.5)/128)
        cap.set(cv2.CAP_PROP_POS_FRAMES,target)
        ok,bgr=cap.read()
        assert ok,k
        tm=round(cap.get(cv2.CAP_PROP_POS_MSEC)*.001,3)
        assert abs(tm-target/fps)<1,(tm,target/fps)
        raw=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        for idx,h in enumerate((1080,720,1080),1):
            rgb=raw if h==1080 else cv2.resize(raw,(1280,720),interpolation=cv2.INTER_AREA)
            start=time.perf_counter()
            result=screen_test.analyze(rgb,cfg)
            elapsed=round(1000*(time.perf_counter()-start),2)
            missing=[regions.NAMES[i] for i,b in enumerate(regions.detect(rgb,Path('assets/regions_yolo.onnx'))[0]) if not b]
            money=next((m.text.split()[1] for m in result.marks if m.text.startswith('资金 ')),'')
            counts=[sum(m.lane==lane for m in result.marks) for lane in ('card','bench','coin')]
            signature=(result.headline(),tuple(result.warnings),[(m.box,m.text) for m in result.marks])
            if idx==1:base=signature
            if idx<3:
                x,y,ww,hh=cfg.region_tuple()
                crop=rgb[round(y*h/1080):round((y+hh)*h/1080),round(x*h/1080):round((x+ww)*h/1080)]
                if core.reward_pending(crop) or result.state=='晋升奖励界面':
                    print('guard',k+1,h,result.state,len(core.find_reward_option_centers(crop)),core.glowing_reward(crop))
            if k in (3,63,114) and idx==1:screen_test.render(rgb,result).save(out/f'sample{k}.png')
            row=[k+1,idx,tm,h,result.state,result.evidence.percent,result.used,*counts,money,5-len(missing),'、'.join(missing),' / '.join(result.warnings),elapsed,int(base==signature) if idx==3 else '']
            rows.append(row)
            w.writerow(row)
            if idx==1 and result.state not in sampled:
                sampled[result.state]=tm
        fh.flush()
        if k%8==7:print(k+1,round(time.time()-t0,1),sampled,flush=True)
cap.release()
for j in (1,2,3):
    batch=[r for r in rows if r[1]==j]
    good=[r for r in batch if r[4]=='普通商店']
    print(j,len(batch),len(good),'UI',collections.Counter(r[5] for r in good),'money',sum(bool(r[10]) for r in good),'zones',collections.Counter(r[12] for r in good),'all',sum(r[7:10]==[6,10,5] for r in good),'equal',sum(r[-1]==1 for r in good))
print('done')

