"""Local, read-only startup checks. Worker never sees Tk, a window or an input backend."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import front_library, live_preview, bench_editor, regions, shop_yolo, shop_names, stack_cards, core

STAGES=('区域定位','文字与盟约','资金与金币','干员图库','当前名单')


def _version(path):
    path=Path(path).absolute()
    try:
        stat=path.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f'找不到模板图片：{path}') from None
    return path,stat.st_ino,stat.st_size,stat.st_mtime_ns


@lru_cache(maxsize=128)
def _check_image(version,kind):
    """Remember successful checks only. Never retain images or feed a cached match to the engine."""
    path=version[0]
    if kind=='body':
        core.load_body_template(path)
    else:
        tpl=core.load_template(path)
        if kind in ('operator','economy'):
            core.purchase_template(tpl,kind=='economy')


def _check_roster(cfg):
    count=0
    seen=set()
    for i in cfg.enabled_template_indices():
        image=_version(cfg.templates[i])
        kind=cfg.template_kind_at(i)
        if kind=='operator' and i<len(cfg.template_roles) and cfg.template_roles[i]=='economy':
            kind='economy'
        _check_image(image,kind)
        seen.add(image)
        if kind!='equipment' and i<len(cfg.template_bodies) and cfg.template_bodies[i]:
            body=_version(cfg.template_bodies[i])
            _check_image(body,'body')
            seen.add(body)
        count+=1
    if cfg.reward_enabled:
        for i in cfg.enabled_reward_exclude_indices():
            image=_version(cfg.reward_exclude_templates[i])
            if image not in seen:
                _check_image(image,'picture')
                seen.add(image)
    return f'已检查 {count} 个启用目标' if count else None


@lru_cache(maxsize=1)
def _check_items(money,coins,versions):
    # Preview caches key by paths only. A user may repair a template in place.
    live_preview._money.cache_clear()
    live_preview._coins.cache_clear()
    digits=live_preview._money(money)
    loaded=live_preview._coins(coins)
    if not loaded:
        raise ValueError('找不到金币模板，请恢复内置模板。')
    return f'{len(digits)} 个数字，{len(loaded)} 张金币模板'


def _check_previews(cfg,assets):
    money=tuple(cfg.money_templates)
    coins=tuple(cfg.coin_templates)
    files=money or tuple(sorted((assets/'money_digits').glob('*.png')))
    files+=coins or tuple(sorted((assets/'coin_templates').glob('*.png')))
    return _check_items(money,coins,tuple(_version(p) for p in files))


def check(cfg,assets,events):
    def detectors():
        sample=np.zeros((1080,1920,3),np.uint8)
        regions.predict(sample,assets/'regions_yolo.onnx')
        bench_editor.detect(sample,assets/'bench_yolo.onnx')
        shop_yolo.detect(sample[800:,362:1674])
        return '五区、备战十格、商店六格'

    def cards():
        roster=stack_cards.preload()
        keys=[k for k in shop_names.load() if not k.startswith('原版_')]
        if not keys:raise ValueError('商店文字模板为空，请重新解压完整程序包。')
        for k in keys:
            shop_names.variants(k)
        return f'{len(keys)} 张文字模板，{len(roster)} 名叠层预设'

    def items():
        return _check_previews(cfg,assets)

    def library():
        lib=front_library.load()
        if not lib:
            raise ValueError('正面图库缺失，请重新解压完整程序包。')
        return f'{len(set(lib.names)):,} 名干员，{len(lib.labels):,} 套外观'

    def roster():
        return _check_roster(cfg)

    library_failed=False
    for i,work in enumerate((detectors,cards,items,library,roster)):
        events.put((i,'active','载入中…'))
        try:
            text=work()
        except Exception as exc:
            if work is library:library_failed=True
            events.put((i,'error',str(exc) or type(exc).__name__))
        else:
            events.put((i,'ok',text) if text is not None else (i,'empty','尚未选择，请前往「干员与装备」'))
    if library_failed:
        # A body check can look up the missing library again. Clear the cached
        # miss after checking the roster so the first retry sees repaired files.
        front_library.load.cache_clear()
    events.put((None,'done',''))

