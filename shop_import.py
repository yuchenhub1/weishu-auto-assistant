"""Prepare a name-and-alliance crop for the shop add dialog, without clicking."""
from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

import game_ui
import prts_catalog
import shop_names
import shop_yolo
import stack_cards


@dataclass(frozen=True)
class Card:
    image: Image.Image | None = None
    name: str = ''       # confirmed by name and alliance, never by portrait alone
    percent: int = 0
    preset: bool = False
    reason: str = ''


def bound_name(image):
    """Built-in presets and explicitly confirmed shop imports carry a fixed name."""
    return image.info.get('ShopOperator') or image.info.get('StackOperator') or ''


def roster_names(app):
    """Include disabled entries and renamed bindings, even after a profile transfer."""
    import materials
    names = set()
    for i, label in materials.roster(app).items():
        names.add(label)
        body = app.template_bodies[i] if i < len(app.template_bodies) else ''
        # Display aliases are editable. The saved card or model may still
        # identify the same operator, independent of its folder and filename.
        for path in (app.template_paths[i], body):
            if (not path or Path(path).suffix.lower() != '.png'
                    or str(path).startswith(('\\\\', '//'))):
                continue
            try:
                with Image.open(path) as image:
                    name = bound_name(image) or image.info.get('MaterialName')
                    key = image.info.get('PRTS_front')
                if isinstance(name, str) and name:
                    names.add(name)
                if key:
                    names.update(r['name'] for r in prts_catalog.entries() if r['id'] == key)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                # A missing legacy image should not disable the rest of the roster.
                continue
    return {materials.name_key(name) for name in names}


def check_body(card_path, body_path):
    """Reject cross-operator PRTS bindings even outside the model picker."""
    with Image.open(card_path) as card:
        name = bound_name(card)
    if name:
        model = prts_catalog.model_index(body_path)
        if model is not None:
            actual = prts_catalog.entries()[model]['name']
            if name != actual:
                raise ValueError(f'卡面为{name}，不能绑定{actual}的本体。请选同名外观。')
        else:
            return name  # a manual photo has no verifiable PRTS identity
    return ''


def _has_ink(block, value, rows):
    return np.count_nonzero(np.count_nonzero(block >= value, axis=1) >= 2) >= rows


def _letter_box(row, start):
    """Locate the lower label when this operator has no matching preset.

    All offsets refer to the 90% shop at 1080p. The name baseline can move
    inside a calibrated row. Find it from the white strokes, then include the
    profession icon and up to three rows of alliances.
    """
    x = round(start) + 6
    if x < 0 or x + 193 > row.shape[1]:
        return None
    light = shop_names.plane(row[:, x:x + 193])
    rows = np.flatnonzero(np.count_nonzero(light[-68:-12, 31:185] >= 157, axis=1) >= 2)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
    bands = [r for r in runs if len(r) >= 10 and 11 <= r[-1] - r[0] <= 23]
    if len(bands) != 1:
        return None
    bottom = len(light) - 68 + int(bands[0][-1]) + 10
    if bottom < 128 or bottom > len(light):
        return None
    # Two alliance lines fit in 108 pixels. A third extends 20 px higher.
    h = 128 if _has_ink(light[bottom-125:bottom-107, :58], 125, 7) else 108
    return x, bottom - h, 193, h


def _usable(crop):
    """Require a name, profession icon and last alliance, not the purchase overlay."""
    if min(crop.shape[:2]) < 70:
        return False
    white = shop_names.plane(crop)
    r, g, b = cv2.split(crop[-34:])
    overlay = (cv2.subtract(g, r) > 70) & (g > 150) & (g > b)
    return (np.mean(overlay) < .35 and _has_ink(white[-32:, 31:180], 150, 10)
            and _has_ink(white[-36:, :28], 145, 8)
            and _has_ink(white[-76:-36, :76], 125, 9))


def _card(rgb, row, ratio, start, text, slot, percent, mode):
    # Prefer the recorded strips for alignment. A portrait suggestion never
    # grants a key. Some older strips stop on the bottom stroke of the name.
    ranked = sorted(((shop_names.search(text, '录像_' + name, slot), name)
                     for name in (*stack_cards.NAMES, '诗怀雅')), reverse=True)
    (score, *box), name = ranked[0]
    if score >= .85:
        if score - ranked[1][0][0] < .04:
            return Card(reason='姓名冲突，请重截')
        x, y, w, h = box
        if _has_ink(shop_names.plane(row[y+h-3:y+h, x+31:x+180]), 150, 1):
            h += 8
    else:
        name = ''
        box = _letter_box(row, start)
        if not box:
            return Card(reason='姓名不完整')
        x, y, w, h = box
    if (x < 0 or y < 0 or x+w > row.shape[1] or y+h > len(row)
            or abs(x - start - 6) > 10 or not _usable(row[y:y+h, x:x+w])
            or _has_ink(shop_names.plane(row[y+h-2:y+h, x+31:x+180]), 150, 1)):
        return Card(reason='文字被遮挡或不完整')
    # Saving the normalized image would cause literal matching to search
    # 90% pixels in e.g. a 100% game. Map both edges back to the original.
    l, t, r, b = (round(v / ratio) for v in (x, y, x+w, y+h))
    if not (0 <= l < r <= rgb.shape[1] and 0 <= t < b <= len(rgb)):
        return Card(reason='文字超出截图')
    preset = name in stack_cards.NAMES and (mode != 'off' or ratio == 1.)
    return Card(Image.fromarray(rgb[t:b, l:r].copy()), name, percent, preset)


def cards(rgb, *, client_width=1920, mode='auto'):
    """Return the six source crops. Geometry and UI size must agree first."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3
            or not 640 <= client_width <= 8192 or mode not in game_ui.MODES
            or not 3.9 <= rgb.shape[1] / max(1, len(rgb)) <= 6.4):
        raise ValueError('请完整框住商店六张卡，再重新识别。')
    # Strip-only detection is calibrated at 1920 pixels, regardless of UI size.
    s = 1920 / client_width
    if not 1120 <= rgb.shape[1]*s <= 1600 or not 200 <= len(rgb)*s <= 355:
        raise ValueError('商店框尺寸不符，请重新标定六张卡。')
    ref = cv2.resize(rgb, None, fx=s, fy=s) if s != 1. else rgb
    evidence = game_ui.detect(ref, strip=True)
    pct = evidence.percent
    if (not pct or not evidence.matches((0, 0, ref.shape[1], len(ref)))
            or game_ui.cards_rising(ref, pct)):
        raise ValueError('六张卡未停稳或边界不清，请等商店完全展开后再识别。')
    if mode in ('90', '100') and int(mode) != pct:
        raise ValueError(f'检测到 {pct}% UI，与固定 {mode}% 不同，请先核对游戏 UI 比例。')
    row, ratio = game_ui.align(rgb, (pct, client_width))
    scores = shop_yolo.detect(row)
    # shop_names normally reads the engine's context. This standalone row
    # has already been normalized. Never apply its scale a second time.
    token = game_ui.active.set(None)
    try:
        text = shop_names.prepare(row)
        return [(_card(rgb, row, ratio, (evidence.left + j*evidence.pitch)*90/pct,
                       text, j, pct, mode)
                 if score >= shop_yolo.THRESHOLD else Card(reason='未检出干员'))
                for j, score in enumerate(scores)]
    finally:
        game_ui.active.reset(token)


def install(app, card, model):
    """Only persist a confirmed pair. Preserve all existing entries on failure."""
    import core
    import materials
    if app._closing or app._is_busy_ui():
        return
    if (card.image is None or card.reason or type(model) is not int
            or not 0 <= model < len(prts_catalog.entries())):
        raise ValueError('请选择清晰的卡面和对应干员外观。')
    name = prts_catalog.entries()[model]['name']
    if card.name and card.name != name:
        raise ValueError(f'卡面为{card.name}，不能绑定{name}的本体。')
    if materials.name_key(name) in roster_names(app):
        raise ValueError(f'名单中已有{name}。请在原条目中选择外观，或在「更新识别素材库」更换文字图。')
    root = Path(app.templates_dir)
    root.mkdir(parents=True, exist_ok=True)
    values = dict(template_paths=None, template_names=name, template_kind='operator',
                  template_bodies=None, template_enabled=False, template_auto_sell=False,
                  template_elite_sell=False, template_use_coins=False,
                  template_min_funds=0, template_roles='none')
    old = {key: list(getattr(app, key)) for key in values}
    folder = Path(tempfile.mkdtemp(prefix='商店-', dir=root.resolve()))
    try:
        path = folder / '姓名与盟约.png'
        info = PngImagePlugin.PngInfo()
        info.add_itxt('ShopOperator', name)
        info.add_text('ShopUI', str(card.percent))
        if card.preset:
            info.add_itxt('StackOperator', name)
        card.image.save(path, pnginfo=info)
        core.load_template(path)
        body = prts_catalog.export_body(model, folder)
        core.load_body_template(body)
        app._ensure_template_lists()
        values.update(template_paths=path, template_bodies=str(body))
        if any(len(getattr(app,key)) != len(app.template_paths) for key in values):
            raise ValueError('名单数据不完整，请先核对配置。')
        for key, value in values.items():
            getattr(app, key).append(value)
        if not app._save_config_silent():
            raise ValueError('配置保存失败，本次添加已取消。')
    except Exception:
        for key, previous in old.items():
            getattr(app, key)[:] = previous
        for file in folder.glob('*.png'):
            file.unlink(missing_ok=True)
        folder.rmdir()
        raise
    app._refresh_template_tree()
    app._log(f'已添加{name}的姓名与盟约图及 PRTS 本体。当前停用，请先核对分组和卖牌设置。')
