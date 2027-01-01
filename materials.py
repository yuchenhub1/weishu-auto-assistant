"""本地识别素材。只接收静态 PNG，批量清单不携带操作权限或配置。

商店文字按用户截图的实际比例匹配。备战区结合启用的自定义本体和内置索引。
导入不会改变详情姓名库、盟约收益表、内置姿态或出售条件。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import tempfile
import unicodedata
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

import front_library
import prts_catalog
import sale_identity


_MIB = 1024 * 1024
_MAX_IMAGE = 4 * _MIB
_MAX_ITEMS = 50
_FOLDER = '离线素材'
_UNSAFE = re.compile(r'[<>:"/\\|?*]')
_BODY = re.compile(r'body-([a-f0-9]{64})\.png')
_CARD = re.compile(r'card-([a-f0-9]{64})\.png')


@dataclass(frozen=True)
class Item:
    name: str
    skin: str
    card: bytes | None
    body: bytes | None


def _label(value, field):
    if not isinstance(value, str) or any(unicodedata.category(c).startswith('C') for c in value):
        raise ValueError(f'{field}含有无效字符。')
    value = unicodedata.normalize('NFC', value.strip())
    if ((not value and field == '干员名') or len(value) > 40 or ' · ' in value
            or _UNSAFE.search(value) or value in ('.', '..', '未知')):
        raise ValueError(f'请检查{field}，限 40 字，不含路径符号或外观分隔符。')
    return value


def name_key(name):
    """旧名单可能保留组合字符。预览和提交必须按相同规则判重。"""
    return unicodedata.normalize('NFC', name.strip()).casefold()


def known_name(name):
    """仅提示详情图库是否收录此姓名，不代表本帧已验证。"""
    base = sale_identity.canonical(name)
    return bool(base) and any(sale_identity.canonical(r['name']) == base
                              for r in prts_catalog.entries())


def _read(path, suffix, limit):
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError(f'请选择本地 {suffix} 文件。')
    p = Path(path)
    if (p.suffix.lower() != suffix or str(p).startswith(('\\\\', '//'))
            or ':' in str(p)[len(p.drive):] or not p.is_file()):
        raise ValueError(f'请选择本地 {suffix} 文件。')
    with p.open('rb') as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f'{p.name} 为空或超过 {limit // _MIB} MiB。')
    return data


def _rgb(src):
    bg = Image.new('RGBA', src.size, (24, 24, 24, 255))
    bg.alpha_composite(src.convert('RGBA'))
    return bg.convert('RGB')


def _decode(raw, body):
    kind = '本体' if body else '商店文字'
    lo, hi = ((32, 48), (512, 640)) if body else ((24, 12), (480, 360))
    if not isinstance(raw, bytes) or not 0 < len(raw) <= _MAX_IMAGE:
        raise ValueError(f'{kind}图为空或超过 4 MiB。')
    try:
        with Image.open(io.BytesIO(raw), formats=['PNG']) as src:
            w, h = src.size
            if not (lo[0] <= w <= hi[0] and lo[1] <= h <= hi[1]):
                raise ValueError(f'{kind}图应宽 {lo[0]}–{hi[0]}、高 {lo[1]}–{hi[1]} 像素。')
            if getattr(src, 'n_frames', 1) != 1:
                raise ValueError('素材仅支持单帧 PNG。')
            src.verify()
        with Image.open(io.BytesIO(raw), formats=['PNG']) as src:
            image = _rgb(src)
            metadata = dict(src.info)
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError, zlib.error) as exc:
        raise ValueError(f'{kind}图无法读取，请重新导出静态 PNG。') from exc
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    if gray.std() < 5 or np.ptp(gray) < 24 or cv2.countNonZero(cv2.Canny(gray, 30, 80)) < 20:
        raise ValueError(f'{kind}图为空白、透明或特征不足，请重新截取。')
    return image, gray, metadata


def _body_features(gray):
    keys, des = cv2.SIFT_create(nfeatures=205).detectAndCompute(gray, None)
    if des is None or len(keys) < 12:
        raise ValueError('本体图特征点不足，请截取清晰的干员正面。')
    xy = np.float32([p.pt for p in keys])
    if len(np.unique(np.round(xy / 3), axis=0)) < 12 or np.any(np.ptp(xy, axis=0) < (12, 18)):
        raise ValueError('本体特征过于集中，请保留头部和躯干，避开装备、文字和相邻格。')
    return xy, des


def _png(image, name='', skin=''):
    # 重新编码，避免来源图片夹带的 StackOperator / PRTS_front 指向另一份内置模板。
    metadata = PngImagePlugin.PngInfo()
    if name:
        metadata.add_itxt('MaterialName', name)
        metadata.add_itxt('MaterialSkin', skin)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', pnginfo=metadata)
    return buffer.getvalue()


def _prepare(name, card, body, skin):
    name, skin = _label(name, '干员名'), _label(skin, '皮肤名')
    if card is None and body is None:
        raise ValueError('请提供商店文字图或备战本体图。')
    if skin and body is None:
        raise ValueError('保存时装名需要本体图。只更新商店文字图时，请将时装名留空。')
    if not sale_identity.canonical(name):
        raise ValueError('请填写完整干员名。')
    if card is not None:
        card = _png(_decode(card, False)[0])
    if body is not None:
        image, gray, _ = _decode(body, True)
        _body_features(gray)
        body = _png(image)
        if card == body:
            raise ValueError('商店文字图和备战本体图不能是同一张图片。')
    return Item(name, skin, card, body)


def prepare(name, card=None, body=None, skin=''):
    """读取并验证原图。预览和最终写入使用同一份字节，源文件可随后移除。"""
    def read(path):
        return None if path is None or path == '' else _read(path, '.png', _MAX_IMAGE)
    return _prepare(name, read(card), read(body), skin)


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('素材清单含有重复字段。')
    return value


def _check_members(archive):
    infos = archive.infolist()
    if len(infos) > 201 or sum(m.file_size for m in infos) > 64 * _MIB:
        raise ValueError('素材包文件太多或展开后超过 64 MiB。')
    files, seen = {}, set()
    for m in infos:
        path = m.filename
        fields = path.removesuffix('/').split('/')
        if (path != m.orig_filename or len(path) > 255 or path.casefold() in seen
                or any(p in ('', '.', '..') or p != p.strip(' .') or _UNSAFE.search(p)
                       or any(ord(c) < 32 for c in p) for p in fields)
                or stat.S_ISLNK(m.external_attr >> 16) or m.flag_bits & 1
                or m.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)):
            raise ValueError('素材包含不安全路径、重名、链接、加密或不支持的压缩格式。')
        seen.add(path.casefold())
        if m.is_dir():
            continue
        if path != 'materials.json' and not path.lower().endswith('.png'):
            raise ValueError('素材包只允许根目录 materials.json 和 PNG 图片。')
        limit = 65536 if path == 'materials.json' else _MAX_IMAGE
        if not 0 < m.file_size <= limit:
            raise ValueError('清单或图片为空或超过大小限制。')
        files[path] = m
    if 'materials.json' not in files:
        raise ValueError('素材包根目录缺少 materials.json。')
    return files


def read_pack(path):
    """读取 ZIP 中明确引用的图片，禁止将包内路径解压到本机。"""
    raw = _read(path, '.zip', 32 * _MIB)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            files = _check_members(archive)
            data = json.loads(archive.read('materials.json').decode('utf-8-sig'),
                              object_pairs_hook=_unique_object)
            if (not isinstance(data, dict) or set(data) != {'version', 'items'}
                    or type(data['version']) is not int or data['version'] != 1
                    or not isinstance(data['items'], list) or not 1 <= len(data['items']) <= _MAX_ITEMS):
                raise ValueError('素材清单须为 version 1，items 含 1 到 50 条。')

            def read(entry, key):
                if key not in entry:
                    return None
                name = entry[key]
                if not isinstance(name, str) or name not in files or not name.lower().endswith('.png'):
                    raise ValueError('清单引用的 PNG 在素材包内不存在。')
                return archive.read(files[name])

            items = []
            for i, entry in enumerate(data['items'], 1):
                if (not isinstance(entry, dict) or 'name' not in entry
                        or set(entry) - {'name', 'skin', 'card', 'body'}):
                    raise ValueError(f'第 {i} 条须提供 name，仅支持 skin、card、body。')
                try:
                    item = _prepare(entry['name'], read(entry, 'card'), read(entry, 'body'),
                                    entry.get('skin', ''))
                except ValueError as exc:
                    raise ValueError(f'第 {i} 条素材无效，{exc}') from exc
                items.append(item)
            _unique_items(items)
            return items
    except (zipfile.BadZipFile, UnicodeError, json.JSONDecodeError, RecursionError,
            NotImplementedError, EOFError, zlib.error) as exc:
        raise ValueError('无法读取 ZIP 或 UTF-8 素材清单。') from exc


def _unique_items(items):
    names = [name_key(i.name) for i in items]
    images = [raw for i in items for raw in (i.card, i.body) if raw is not None]
    if len(set(names)) != len(names) or len(set(images)) != len(images):
        raise ValueError('同一批次含有重复姓名或重复图片，请分别核对。')


def _check_retained(path, name, replacement, *, body):
    """只核对沿用的旧图。保留旧版模板支持的图片格式和尺寸。"""
    kind = '本体' if body else '商店文字'
    path = Path(path)
    if str(path).startswith(('\\\\', '//')) or not path.is_file():
        raise ValueError(f'「{name}」的原{kind}图不存在或不在本机，请同时提供新图。')
    digest = (_BODY if body else _CARD).fullmatch(path.name)
    source = path
    if digest:
        raw = _read(path, '.png', _MAX_IMAGE)
        if hashlib.sha256(raw).hexdigest() != digest[1]:
            raise ValueError(f'「{name}」的原{kind}图已改变，请同时提供新图。')
        source = io.BytesIO(raw)
    try:
        with Image.open(source) as old, Image.open(io.BytesIO(replacement)) as new:
            if old.width * old.height > 16_000_000 or min(old.size) < 2:
                raise ValueError(f'「{name}」的原{kind}图尺寸异常，请同时提供新图。')
            old.load()
            if body and digest and _label(old.info.get('MaterialName', ''), '干员名') != unicodedata.normalize('NFC', name):
                raise ValueError(f'「{name}」与原本体姓名不一致，请同时提供新图。')
            if old.size == new.size and _rgb(old).tobytes() == new.tobytes():
                raise ValueError('商店文字图和备战本体图不能是同一张图片。')
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError, zlib.error) as exc:
        raise ValueError(f'「{name}」的原{kind}图不可读，请同时提供新图。') from exc


def roster(app):
    """沿用实际名单下标，不能用显示顺序替代配置下标。"""
    return {i: app._template_name_full(i) for i in range(len(app.template_paths))
            if app._template_kind_at(i) == 'operator'}


_LISTS = ('template_paths', 'template_names', 'template_kind', 'template_bodies',
          'template_enabled', 'template_auto_sell', 'template_elite_sell',
          'template_use_coins', 'template_min_funds', 'template_roles')


def _write(folder, kind, data, created):
    dest = folder / f'{kind}-{hashlib.sha256(data).hexdigest()}.png'
    with dest.open('xb') as out:
        created.append(dest)
        out.write(data)
    return dest


def apply(app, items, targets=None):
    """在 UI 线程一次提交。新增与替换均须重新启用和授权，旧文件保留。"""
    if app._is_busy_ui():
        raise ValueError('请先停止运行，再导入素材。')
    items = list(items)
    targets = list(targets) if targets is not None else [None] * len(items)
    if not 1 <= len(items) <= _MAX_ITEMS or len(items) != len(targets):
        raise ValueError('每次导入 1 到 50 条，须逐条确认目标。')
    existing = roster(app)
    checked = []
    for item, index in zip(items, targets):
        if not isinstance(item, Item):
            raise ValueError('素材条目无效，请重新校验。')
        item = _prepare(item.name, item.card, item.body, item.skin)
        if index is None:
            if any(name_key(name) == name_key(item.name) for name in existing.values()):
                raise ValueError(f'「{item.name}」已在名单中，请明确选择要替换的同名干员。')
            if item.body is None or item.card is None:
                raise ValueError(f'新增「{item.name}」需要商店文字图和备战本体图。')
        elif (type(index) is not int or index not in existing
              or name_key(existing[index]) != name_key(item.name)):
            raise ValueError('替换目标不是同名干员，或名单已变化，请重新确认。')
        elif item.card is None:
            _check_retained(app.template_paths[index], existing[index], item.body, body=False)
        elif item.body is None and index < len(app.template_bodies) and app.template_bodies[index]:
            _check_retained(app.template_bodies[index], existing[index], item.card, body=True)
        checked.append(item)
    _unique_items(checked)
    old = {key: list(getattr(app, key)) for key in _LISTS}
    root = Path(app.templates_dir)
    destination = root / _FOLDER
    if (str(root).startswith(('\\\\', '//')) or root.is_symlink() or destination.is_symlink()
            or destination.resolve().parent != root.resolve()):
        raise ValueError('素材目录指向其他位置，已取消写入。')
    destination.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=destination.resolve(), prefix='batch-'))
    indices, created = [], []
    try:
        app._ensure_template_lists()
        if any(len(getattr(app, key)) != len(app.template_paths) for key in _LISTS):
            raise ValueError('名单数据不完整，未导入素材。')
        for item, index in zip(checked, targets):
            fresh = index is None
            name = item.name if fresh else existing[index]
            card = (_write(folder, 'card', item.card, created) if item.card
                    else app.template_paths[index])
            if item.body:
                image, _, _ = _decode(item.body, True)
                body = str(_write(folder, 'body', _png(image, name, item.skin), created))
            else:
                body = app.template_bodies[index]
            minimum = 0 if fresh else app.template_min_funds[index]
            values = (card, name, 'operator', body, False, False, False, False, minimum, 'none')
            indices.append(len(app.template_paths) if fresh else index)
            for key, value in zip(_LISTS, values):
                if fresh:
                    getattr(app, key).append(value)
                else:
                    getattr(app, key)[index] = value
        if not app._save_config_silent():
            raise ValueError('配置保存失败，已取消整批导入。请检查配置和目录权限。')
    except Exception as exc:
        for key, previous in old.items():
            getattr(app, key)[:] = previous
        failed = []
        for file in created:
            try:
                file.unlink(missing_ok=True)
            except OSError:
                failed.append(file.name)
        if failed:
            raise OSError(f'{exc} 有 {len(failed)} 张新图未能清理，请检查 {folder}。') from exc
        try:
            folder.rmdir()
        except OSError as cleanup_error:
            raise OSError(f'{exc} 批次目录未能清理，{cleanup_error}') from exc
        raise
    app._refresh_template_tree()
    return indices


@dataclass(frozen=True)
class _Reference:
    label: str
    identity: int
    center: tuple
    points: np.ndarray
    desc: np.ndarray
    norms: np.ndarray

    def match(self, xy, desc, norms, shape, minimum):
        # 不采用模板里的姓名作为单独证据。要求两个方向上分散的独立本体位置。
        best, first, second = front_library._nearest(desc, norms, self.desc, self.norms, two=True)
        h, w = shape
        inside = ((xy[:, 0] >= 8) & (xy[:, 0] < w - 8)
                  & (xy[:, 1] >= 38) & (xy[:, 1] < h - 15))
        good = np.flatnonzero(inside & (first < 250) & (first < .74 * second))
        if len(good) < minimum:
            return None
        source, target = self.points[best[good]], xy[good]
        mat, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                ransacReprojThreshold=3.4, maxIters=200)
        if mat is None or mask is None:
            return None
        scale = np.hypot(mat[0, 0], mat[1, 0])
        x, y = mat @ self.center
        if not (.20 < scale < 3.5 and mat[0, 0] > .965 * scale
                and .13 * w < x < .87 * w and 40 < y < h - 22):
            return None
        keep = mask.ravel().astype(bool)
        source, target = source[keep], target[keep]
        votes = min(len(np.unique(np.round(q / 3), axis=0)) for q in (source, target))
        if (votes < minimum or keep.mean() < .55
                or np.any(np.ptp(target, axis=0) < (16, 24))):
            return None
        error = float(np.median(np.linalg.norm(source @ mat[:, :2].T + mat[:, 2] - target, axis=1)))
        if error > 2.5:
            return None
        return front_library.Match(self.label, self.identity, votes, error, 4)


class _Library:
    def __init__(self, base, refs, minimum):
        self.base, self.refs, self.minimum = base, refs, minimum
        self.names, self.views, self.gameplay = base.names, base.views, base.gameplay

    def __len__(self):
        return len(self.base)

    def match(self, tile, debug=False):
        if debug:
            return self.base.match(tile, debug=True)
        original = self.base.match(tile)
        gray = tile if tile.ndim == 2 else cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        if gray.dtype != np.uint8 or gray.shape[0] != 180 or not 100 <= gray.shape[1] <= 121:
            return original
        xy, desc = front_library._tile_features(gray.shape, gray.tobytes())
        if len(xy) < self.minimum:
            return original
        norms = front_library._norm2(desc)
        custom = None
        for ref in self.refs:
            match = ref.match(xy, desc, norms, gray.shape, self.minimum)
            if match is None:
                continue
            if custom is not None:
                return None
            custom = match
        if custom is None:
            return original
        name = sale_identity.canonical(custom.label)
        if original is not None:
            return original if sale_identity.canonical(original.label) == name else None
        # 内置索引若因多个强候选冲突而留空，不能让导入的单图覆盖冲突。
        if any(m.votes >= 6 for m in self.base.match(tile, debug=True)):
            return None
        return custom


@lru_cache(maxsize=2)
def _bind(base, specs, minimum):
    refs = []
    for index, path, expected, *_ in specs:
        raw = _read(path, '.png', _MAX_IMAGE)
        if hashlib.sha256(raw).hexdigest() != _BODY.fullmatch(path.name)[1]:
            raise ValueError(f'「{expected}」的导入本体已改变，请重新导入。')
        image, gray, info = _decode(raw, True)
        name = _label(info.get('MaterialName', ''), '干员名')
        skin = _label(info.get('MaterialSkin', ''), '皮肤名')
        if name != unicodedata.normalize('NFC', expected):
            raise ValueError(f'名单姓名与导入本体「{name}」不一致，请核对绑定。')
        points, desc = _body_features(gray)
        refs.append(_Reference(name + ' · ' + (skin or '自定义'), len(base) + index,
                               (image.width / 2, image.height / 2, 1.), points, desc,
                               front_library._norm2(desc)))
    return _Library(base, refs, minimum)


def library(base, cfg):
    """按当前启用名单建立只读补充库，不污染内置库或其他配置的预览。"""
    if base is None:
        return None
    specs = []
    for i in cfg.enabled_template_indices():
        if cfg.template_kind_at(i) != 'operator' or i >= len(cfg.template_bodies):
            continue
        path = Path(cfg.template_bodies[i])
        if not _BODY.fullmatch(path.name):
            continue
        if str(path).startswith(('\\\\', '//')):
            raise ValueError('导入本体必须保存在本机。')
        name = cfg.template_names[i].strip() if i < len(cfg.template_names) else ''
        status = path.stat()
        specs.append((i, path.resolve(), name, status.st_size, status.st_mtime_ns))
    if not specs:
        return base
    return _bind(base, tuple(specs), max(12, int(cfg.sell_min_inliers)))
