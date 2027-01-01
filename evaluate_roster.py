"""Run the bundled presets against labelled shop crops. No game connection."""
from pathlib import Path
import sys,time,csv
import numpy as np
import core,stack_cards
from evaluate_shop import strips

def run(path):
    labels={}
    for filename in ('shop_labels.txt','shop_extra.txt'):
        for line in Path(__file__).with_name(filename).read_text('utf8').splitlines():
            i,*names=line.split()
            labels[int(i)]=names
    templates=[core.purchase_template(core.load_template(stack_cards.ROOT/(n+'.png'))) for n in stack_cards.NAMES]
    times=[]
    rows=[]
    errors=[]
    for k,shot in strips(path,dict(sorted(labels.items()))):
        started=time.perf_counter()
        hit=core.best_match(shot,templates)
        times.append(1000*(time.perf_counter()-started))
        name=templates[hit.template_index].stack_name if hit.score>=.85 else '-'
        j=hit.center[0]//219
        expected=set(labels[k])&set(stack_cards.NAMES)
        good=(name=='-' and not expected) or (name!='-' and labels[k][j]==name)
        rows.append([k/2,','.join(sorted(expected)),name,round(hit.score,4),j+1 if name!='-' else '-',good])
        if not good:errors.append(rows[-1])
    with open('叠层商店复测.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['秒','可选目标','命中','分数','格位','判定正确'])
        w.writerows(rows)
    print('rows, positive rows, errors, ms',len(rows),sum(bool(r[1]) for r in rows),len(errors),round(np.mean(times),1))
    print(errors[:12])

if __name__=='__main__':run(Path(sys.argv[1]))