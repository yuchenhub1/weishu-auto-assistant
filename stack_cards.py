"""Bundled shop crops and explicit opt-in for the stacking roster."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import prts_catalog

NAMES = ('逻各斯','锏','黍','仇白','忍冬','哈洛德','截云','锡人','雪猎','拉普兰德','拜松','摆渡人','灰喉','角峰','霜叶')
TIERS = ('VI','VI','V','IV','III','II','II','II','II','I','I','I','I','I','I')
# Only alliances whose stacks increase on acquisition, not every shop tag.
PACT_GAINS = {
    '逻各斯': ('远见', '奥术'),
    '锏': ('卡西米尔', '谢拉格', '莱塔尼亚'),
    '黍': ('炎', '远见'),
    '仇白': ('炎', '灵巧'),
    '忍冬': ('叙拉古', '迅捷'),
    '哈洛德': ('维多利亚', '谢拉格'),
    '截云': ('炎',),
    '锡人': ('投资人',),
    '雪猎': ('谢拉格', '精准'),
    '拉普兰德': ('叙拉古',),
    '拜松': ('炎', '坚守'),
    '摆渡人': ('坚守', '不屈'),
    '灰喉': ('精准',),
    '角峰': ('谢拉格',),
    '霜叶': ('灵巧',),
}


def pact_label(name):
    return '（' + ' '.join(PACT_GAINS[name]) + '）'


ROOT = Path(__file__).resolve().parent / 'assets' / 'stack_cards'


@lru_cache(maxsize=1)
def preload():
    """Read all 15 shop crops and body files once without initializing the global SIFT index."""
    refs={r['name']:r for r in prts_catalog.entries() if r['skin']=='默认'}
    loaded={}
    for name in NAMES:
        card=ROOT/(name+'.png')
        model=ROOT/('PRTS_'+refs[name]['id']+'.png')
        with Image.open(card) as image:
            if image.info.get('StackOperator')!=name:
                raise ValueError('预设卡面不匹配 '+name)
            face=image.convert('RGB')
        with Image.open(model) as image:
            if image.info.get('PRTS_front')!=refs[name]['id']:
                raise ValueError('预设本体不匹配 '+name)
        loaded[name]=(face,card.read_bytes(),model.name,model.read_bytes())
    return loaded


def install(name,folder):
    # Only materialise selected templates beside the app. Never save _MEIPASS paths.
    _,raw,model_name,model=preload()[name]
    folder=Path(folder)/'叠层干员'
    folder.mkdir(parents=True,exist_ok=True)
    def save(filename,data):
        path=folder/filename
        if path.is_file() and path.read_bytes()==data:
            return path.resolve()
        if path.exists():
            raise ValueError(f'同名文件已被修改，未覆盖 {path}')
        with path.open('xb') as f:
            f.write(data)
        return path.resolve()
    return save(name+'.png',raw),save(model_name,model)


def current(paths):
    return {p.stem:i for i,p in enumerate(map(Path,paths)) if p.parent.name=='叠层干员' and p.stem in NAMES}


def manual_names(app):
    """The preset picker must never toggle or duplicate a manual entry."""
    import materials
    import shop_import
    existing = current(app.template_paths)
    claimed = shop_import.roster_names(app)
    return {n for n in NAMES if n not in existing and materials.name_key(n) in claimed}


def apply(app,chosen,elite,coins):
    existing=current(app.template_paths)
    conflicts=manual_names(app).intersection(chosen)
    if conflicts:
        names='、'.join(n for n in NAMES if n in conflicts)
        raise ValueError(f'名单中已有{names}，请在「干员与装备」中调整原条目，未重复添加。')
    new={n:install(n,app.templates_dir) for n in NAMES if n in chosen and n not in existing}
    previous=[(items,items.copy()) for items in (
        app.template_paths,app.template_enabled,app.template_names,app.template_kind,
        app.template_bodies,app.template_auto_sell,app.template_elite_sell,
        app.template_use_coins,app.template_min_funds,app.template_roles)]
    try:
        for name,idx in existing.items():
            app.template_enabled[idx]=name in chosen
        for name,(card,body) in new.items():
            app.template_paths.append(card)
            app.template_enabled.append(True)
            app.template_names.append(name)
            app.template_kind.append('operator')
            app.template_bodies.append(str(body))
            app.template_auto_sell.append(False)
            app.template_elite_sell.append(bool(elite))
            app.template_use_coins.append(bool(elite and coins))
            app.template_min_funds.append(0)
            app.template_roles.append("stack")
        if not app._save_config_silent():
            raise ValueError('设置未能写入磁盘，请检查当前配置与目录权限。')
    except Exception:
        for items,old in previous:
            items[:]=old
        raise
    app._refresh_template_tree()
    app._log('已启用叠层预设 '+('、'.join(n for n in NAMES if n in chosen) or '无'))


def coarse(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray,None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA)


def search(shot,small,ref,tiny):
    """Cheap shortlist followed by the original full-resolution RGB correlation."""
    if small.shape[0]<tiny.shape[0] or small.shape[1]<tiny.shape[1]:
        return 0.,0,0
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(small,tiny,cv2.TM_CCOEFF_NORMED))
    if score<.55:
        return 0.,0,0
    h,w=ref.shape[:2]
    left,top=max(0,x*3-6),max(0,y*3-6)
    crop=shot[top:y*3+h+6,left:x*3+w+6]
    if crop.shape[0]<h or crop.shape[1]<w:
        return 0.,0,0
    _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(crop,ref,cv2.TM_CCOEFF_NORMED))
    return float(score),left+u,top+v
