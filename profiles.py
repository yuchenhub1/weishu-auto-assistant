"""Named, self-contained local configurations. No game capture or input."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import zipfile

from PIL import Image

import core
import materials
import startup_check
import winapi


_FORMAT = b'weishu-profile/1'
_FILES = ('templates', 'template_bodies', 'reward_exclude_templates', 'coin_templates')
_MAX_FILES = 512
_MAX_CONFIG = 1024 * 1024
_MAX_IMAGE = 12 * 1024 * 1024
_MAX_TOTAL = 64 * 1024 * 1024
_IMAGE_TYPES = {'.png': 'PNG', '.jpeg': 'JPEG', '.jpg': 'JPEG', '.bmp': 'BMP', '.webp': 'WEBP'}


def _component(name, limit=48):
    if (not isinstance(name, str) or not name or len(name) > limit or name != name.strip()
            or name.startswith('.') or name.endswith('.') or PureWindowsPath(name).is_reserved()
            or re.search(r'[<>:"/\\|?*\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]', name)):
        raise ValueError(f'名称须为 1 至 {limit} 个字符，不能包含路径、特殊符号或保留文件名。')
    return name


def _local(path):
    """Do not follow a link or Windows junction inside a storage directory."""
    if str(path).startswith(('\\\\', '//')) or ':' in str(path)[len(path.drive):]:
        raise ValueError('方案和图片须是本机普通文件。')
    if path.is_symlink() or path.is_junction():
        raise ValueError('方案或模板路径包含链接，请改用本机普通文件夹。')
    return path


def _directory(parent, component):
    path = _local(parent / component)
    path.mkdir(exist_ok=True)
    return path


def _read(path, limit):
    if not _local(path).is_file():
        raise FileNotFoundError(f'找不到文件「{path.name}」。')
    with path.open('rb') as src:
        data = src.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'文件「{path.name}」过大，请检查方案或模板。')
    return data


def _new_name(src, dest):
    # Windows rename fails on an existing destination. POSIX rename would overwrite it.
    if os.name == 'nt':
        src.rename(dest)
    else:
        os.link(src, dest)
        src.unlink()


def _write(path, data, expected=None):
    """Publish a fully written sibling. Overwrite requires an explicitly reviewed revision."""
    _local(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.profile-', delete=False) as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if expected is None:
            _new_name(temp, path)
        else:
            _unchanged(path, expected)
            temp.replace(path)
    except FileExistsError:
        raise FileExistsError(f'「{path.stem}」已存在，请换一个名称。') from None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _unchanged(path, expected):
    raw = _read(path, _MAX_TOTAL + _MAX_CONFIG)
    if expected is not None and sha256(raw).digest() != expected:
        raise ValueError('方案已在其他窗口被修改，请重新选择后再操作。')
    return raw


def _check_image(name, data):
    _component(name, 150)
    fmt = _IMAGE_TYPES.get(Path(name).suffix.lower())
    if not fmt or len(data) > _MAX_IMAGE:
        raise ValueError(f'「{name}」须为 PNG、JPEG、BMP 或 WebP 图片，且不超过 12 MB。')
    try:
        with Image.open(BytesIO(data), formats=[fmt]) as image:
            if min(image.size) < 2 or image.width * image.height > 16_000_000:
                raise ValueError(f'「{name}」的图片尺寸无效或过大。')
            image.load()
            if 'MaterialName' in image.info and name != f'body-{sha256(data).hexdigest()}.png':
                raise ValueError('自定义干员本体已改名或内容发生变化，请重新导入原始素材。')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f'无法读取模板「{name}」，请检查图片。') from exc


def _map_files(cfg, convert):
    result = cfg.clone()
    for key in _FILES:
        setattr(result, key, [convert(item) if item or key != 'template_bodies' else ''
                              for item in getattr(cfg, key)])
    return result


def _config(raw):
    if len(raw) > _MAX_CONFIG:
        raise ValueError('方案的配置内容过大。')
    data, cfg = core._decode_config(raw)
    if set(data) != set(cfg.to_dict()) or cfg.money_templates:
        raise ValueError('方案字段不完整或版本不兼容，请用本版助手重新导出。')
    if sum(len(getattr(cfg, field)) for field in _FILES) > _MAX_FILES * 3:
        raise ValueError('方案模板条目过多。')
    if winapi.parse_hotkey(cfg.hotkey_start) == winapi.parse_hotkey(cfg.hotkey_stop):
        raise ValueError('开始和停止热键不能相同。')
    cfg.validate_parameters()
    if cfg.fund_cycle and not 0 < cfg.fund_low < cfg.fund_high <= 9999:
        raise ValueError('资金切换要求 0 < 下限 X < 上限 Y ≤ 9999。')
    if cfg.strategy.get('speed_mode', 'manual') not in tuple(core.adaptive_speed.MODES):
        raise ValueError('方案中的速度模式无效。')
    for key in ('replay', 'miss_tracking'):
        if key in cfg.strategy and type(cfg.strategy[key]) is not bool:
            raise ValueError('方案中的录像或复查设置无效。')
    if cfg.reward_boxes:
        core.bench.validate_boxes(cfg.reward_boxes)
    for pair in (cfg.calibration_size, cfg.refresh_box_size):
        if pair and (len(pair) != 2 or not 0 < min(pair) <= max(pair) <= 8192):
            raise ValueError('标定尺寸无效，请检查方案。')
    core.run_session.validate(cfg)
    return cfg


def _pack(cfg, images):
    raw = json.dumps(cfg.to_dict(), ensure_ascii=False, allow_nan=False).encode('utf-8')
    _config(raw)
    if sum(map(len, images.values())) + len(raw) > _MAX_TOTAL:
        raise ValueError('方案图片与配置合计不能超过 64 MB。')
    out = BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.comment = _FORMAT
        archive.writestr('config.json', raw)
        for item, content in images.items():
            archive.writestr(item, content)
    return out.getvalue()


@dataclass
class Profile:
    config: core.ClickerConfig
    revision: bytes
    images: dict[str, bytes]


def _unpack(raw, *, preview=False):
    """Read exact members only. No ZIP names are passed to an extraction API."""
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            members = archive.infolist()
            if archive.comment != _FORMAT or len(members) > _MAX_FILES + 1:
                raise ValueError('请使用助手导出的方案 ZIP 文件。')
            if sum(info.file_size for info in members) > _MAX_TOTAL:
                raise ValueError('方案解压后的内容超过 64 MB。')
            names = set()
            for info in members:
                path = info.filename
                if (path != info.orig_filename or path.casefold() in names
                        or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
                        or info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
                        or info.flag_bits & 1 or info.file_size > _MAX_IMAGE):
                    raise ValueError('方案中有重复、加密或不受支持的文件。')
                names.add(path.casefold())
            if archive.getinfo('config.json').file_size > _MAX_CONFIG:
                raise ValueError('方案配置过大。')
            cfg = _config(archive.read('config.json'))
            refs = {s for key in _FILES for s in getattr(cfg, key) if s or key != 'template_bodies'}
            if refs | {'config.json'} != set(archive.namelist()):
                raise ValueError('方案中的模板与配置不一致，文件可能缺失或含有额外内容。')
            images = {}
            for ref in refs:
                match = re.fullmatch(r'templates/([0-9a-f]{64})/(?:叠层干员/)?([^/]+)', ref)
                if not match:
                    raise ValueError('方案包含不安全的模板路径。')
                digest, filename = match.groups()
                _component(filename, 150)
                if not preview:
                    content = archive.read(ref)
                    if sha256(content).hexdigest() != digest:
                        raise ValueError(f'「{filename}」内容已改变，不能载入。')
                    _check_image(filename, content)
                    images[ref] = content
            return Profile(cfg, sha256(raw).digest(), images)
    except (zipfile.BadZipFile, KeyError, EOFError, RuntimeError) as exc:
        raise ValueError('方案包已损坏或格式不正确。') from exc


class ProfileStore:
    def __init__(self, base_dir):
        self.base = Path(base_dir).resolve()
        self.folder = _directory(self.base, 'profiles')

    def path(self, name):
        return _local(_local(self.folder) / (_component(name) + '.zip'))

    def names(self):
        result = []
        for path in _local(self.folder).glob('*.zip'):
            try:
                if _local(path).is_file():
                    result.append(_component(path.stem))
            except ValueError:
                continue
        return sorted(result, key=str.casefold)

    def read(self, name, *, expected=None, preview=False):
        return _unpack(_unchanged(self.path(name), expected), preview=preview)

    def save(self, name, cfg, *, expected=None):
        _write(self.path(name), self.bundle(cfg), expected)

    def bundle(self, cfg):
        """Serialize a current form directly, preserving custom coin and card images."""
        images, sources = {}, {}
        total = 0

        def collect(item):
            nonlocal total
            path = Path(item)
            if not path.is_absolute():
                path = self.base / path
            if '..' in path.parts or not path.is_relative_to(self.base / 'templates'):
                raise ValueError('请先通过助手导入模板，方案仅收录本机 templates 目录中的图片。')
            if path in sources:
                return sources[path]
            current = self.base
            for part in path.relative_to(self.base).parts:
                current = _local(current / _component(part, 150))
            data = _read(current, _MAX_IMAGE)
            _check_image(current.name, data)
            # The preset picker identifies its own cards by parent folder and stem.
            preset = '叠层干员/' if current.parent.name == '叠层干员' else ''
            ref = f'templates/{sha256(data).hexdigest()}/{preset}{current.name}'
            if ref not in images:
                total += len(data)
                if total > _MAX_TOTAL or len(images) >= _MAX_FILES:
                    raise ValueError('每套方案最多收录 512 张图片、共 64 MB。')
                images[ref] = data
            sources[path] = ref
            return ref

        portable = _map_files(cfg, collect)
        portable.money_templates = []
        return _pack(portable, images)

    def copy(self, source, name, *, expected=None):
        data = _unchanged(self.path(source), expected)
        _unpack(data)
        _write(self.path(name), data)

    def rename(self, source, name, *, expected=None):
        path, dest = self.path(source), self.path(name)
        _unchanged(path, expected)
        if path == dest:
            raise ValueError('请输入不同的方案名称。')
        _new_name(path, dest)

    def delete(self, name, *, expected=None):
        path = self.path(name)
        _unchanged(path, expected)
        path.unlink()

    @staticmethod
    def open_file(source):
        source = Path(source)
        if source.suffix.lower() != '.zip':
            raise ValueError('请选择助手导出的 ZIP 设置文件，无需解压。')
        return _unpack(_read(source, _MAX_TOTAL + _MAX_CONFIG))

    def import_file(self, source, name):
        profile = self.open_file(source)
        # Rebuild the archive to discard any outer file data and unneeded metadata.
        _write(self.path(name), _pack(profile.config, profile.images))

    def export_file(self, name, destination, *, expected=None):
        dest = Path(destination)
        if dest.suffix.lower() != '.zip':
            raise ValueError('导出文件名需要以 .zip 结尾。')
        _component(dest.name, 160)
        profile = self.read(name, expected=expected)
        _write(dest, _pack(profile.config, profile.images))

    def load(self, name, *, expected=None):
        profile = self.read(name, expected=expected)
        with ExitStack() as undo:
            cfg = self.install(profile, undo)
            undo.pop_all()
            return cfg

    def install(self, profile, undo):
        """Restore verified image bytes, never overwriting an existing template."""
        paths = {}
        for ref, data in profile.images.items():
            _, digest, *parts = ref.split('/')
            filename = parts[-1]
            folder = _directory(_directory(self.base, 'templates'), '方案')
            folder = _directory(folder, digest[:20])
            if len(parts) == 2:
                folder = _directory(folder, '叠层干员')
            dest = _local(folder / filename)
            if dest.exists():
                if _read(dest, _MAX_IMAGE) != data:
                    raise ValueError(f'已存在不同内容的「{filename}」，请先检查本机方案模板。')
            else:
                _write(dest, data)
                undo.callback(_discard_new_image, dest, data)
            paths[ref] = str(dest.relative_to(self.base))
        return _map_files(profile.config, paths.__getitem__)


def _discard_new_image(dest, original):
    # Only undo files created by this attempt, never a changed or pre-existing image.
    try:
        if _read(dest, _MAX_IMAGE) == original:
            dest.unlink()
    except (OSError, ValueError):
        pass


def _idle(app):
    if app._closing or app._is_busy_ui() or app.engine is not None:
        raise ValueError('请先停止运行，等本轮完全结束后再管理方案。')
    if app.ui.warming:
        raise ValueError('正在检查识别模块，请等待检查结束。')
    if any(getattr(app, field, None) for field in (
            '_screen_panel', '_video_panel', '_capture_overlay', '_bench_editing',
            '_countdown_job', '_hotkey_capture')):
        raise ValueError('请先结束截图、录像、标定或热键设置，再管理方案。')


def _current(app):
    cfg = app._read_config_from_ui()
    cfg.coin_templates = [str(path) for path in app.coin_custom_paths]
    cfg.money_templates = []
    return cfg


def activate(app, store, name, *, expected=None):
    """Open a named profile through the same transaction as a portable settings file."""
    _idle(app)
    _activate(app, store, name, store.read(name, expected=expected))


def _activate(app, store, name, profile):
    _idle(app)
    if app._config_load_error:
        raise ValueError(app._config_load_error)
    if store.base != Path(app.base_dir).resolve():
        raise ValueError('请先将方案导入当前助手的本机方案列表。')
    with ExitStack() as undo:
        cfg = store.install(profile, undo)
        _apply_settings(app, store, cfg, undo)

    ui = app.ui
    ui.ready = ui.reviewed = False
    ui.last_scan = ui.report = None
    ui.scan_row.pack_forget()
    ui.stage_text.configure(text='01    /    03     采集画面')
    ui.welcome_title.configure(text='核对新方案的商店画面')
    ui.welcome_note.configure(text='请确认目标窗口与标定分辨率。\n可截取普通商店画面，也可导入本地截图。')
    ui.skip.configure(text='沿用已有配置，进入总览')
    ui.show('welcome')
    ui.initialize()
    app._log(f'已载入方案「{name}」。请重新核对画面、目标名单和旧牌保护。')


def _apply_settings(app, store, cfg, undo):
    import shop_import
    old = _current(app)
    absolute = _map_files(cfg, lambda ref: str(store.base / ref))
    startup_check._check_roster(absolute)
    for i, (card, body) in enumerate(zip(absolute.templates, absolute.template_bodies)):
        if body and absolute.template_kind_at(i) == 'operator':
            shop_import.check_body(card, body)
    if any(Path(path).name.startswith('body-') for path in absolute.template_bodies):
        materials.library(core.front_library.load(), absolute)
    for path in absolute.coin_templates:
        core.load_template(path)
    if app._saved_form != app._read_config_from_ui() and not app._save_config_silent():
        raise ValueError('当前修改还未保存，请先处理保存错误，原方案未切换。')

    def apply(form):
        app._apply_config(form)
        if app._hotkey_monitor is not None:
            app._hotkey_monitor.set_hotkeys(form.hotkey_start, form.hotkey_stop)

    ui = app.ui
    was_pending = ui.pending
    ui.pending = True
    try:
        apply(cfg)
        app._config_snapshot = core.save_config_file(app.config_file, cfg, expected=app._config_snapshot)
        undo.pop_all()  # The on-disk config now owns these files, even if a later UI refresh fails.
    except Exception:
        try:
            apply(old)
            ui.pending = was_pending
        except Exception as restore_error:
            app._config_load_error = '恢复原界面失败，已暂停保存。请重启以重新读取原配置。'
            ui.ready = False
            raise RuntimeError(app._config_load_error) from restore_error
        raise
    finally:
        # Traced Tk fields otherwise write a second, normalized copy over the backup.
        if getattr(app, '_save_job', None):
            app.root.after_cancel(app._save_job)
            app._save_job = None


def export_settings(app):
    """Save the live form as a portable ZIP without creating a named local profile."""
    return _settings_action(app, importing=False)


def import_settings(app):
    """Select and immediately apply a local ZIP. The engine remains stopped."""
    return _settings_action(app, importing=True)


def _settings_action(app, *, importing):
    ui = app.ui
    if app._offline_dialog:
        ui.notice('请先关闭当前操作窗口。', error=True)
        return False
    app._offline_dialog = True
    error = '设置导入失败' if importing else '设置导出失败'
    try:
        _idle(app)
        if app._config_load_error:
            raise ValueError(app._config_load_error)
        options = dict(parent=app.root, filetypes=[('助手设置与方案', '*.zip')])
        if importing:
            choice = filedialog.askopenfilename(**options, title='导入并应用设置 · 选择助手导出的 ZIP 文件')
        else:
            choice = filedialog.asksaveasfilename(
                **options, title='导出设置和自定义模板', defaultextension='.zip',
                initialfile=datetime.now().strftime('卫戍助手设置_%Y%m%d_%H%M%S.zip'),
                confirmoverwrite=False)
        if not choice:
            return False
        # Native file dialogs run a nested event loop. Re-check before touching disk.
        _idle(app)
        path = _local(Path(choice))
        store = ProfileStore(app.base_dir)
        if importing:
            profile = store.open_file(path)
            _activate(app, store, path.name, profile)
            cfg = profile.config
            count = len(cfg.equipment_template_indices())
            label = f'已导入  ·  干员 {len(cfg.templates)-count}  ·  装备 {count}  ·  刷新 {cfg.click_interval_ms} 毫秒'
            ui.settings_status.set(label)
            ui.notice('已应用设置，请核对窗口、名单和旧牌保护。')
        else:
            if path.suffix.lower() != '.zip':
                raise ValueError('请将设置保存为 .zip 文件。')
            _component(path.name, 160)
            expected = None
            if path.exists():
                try:
                    expected = store.open_file(path).revision
                except (OSError, ValueError) as exc:
                    raise ValueError('同名文件无法确认为助手设置，已保留原文件。请另选文件名。') from exc
                if not messagebox.askyesno('替换设置文件', f'用当前设置和模板替换「{path.name}」？',
                                           parent=app.root, default='no'):
                    return False
                _idle(app)
            data = store.bundle(_current(app))
            verified = _unpack(data)
            _write(path, data, expected)
            ui.settings_status.set(f'已导出设置和 {len(verified.images)} 张模板  ·  导入时直接选择 ZIP 文件。')
            ui.notice('设置已导出，保存位置已记入运行日志。')
            app._log(f'已导出设置与模板到「{path}」。')
        if ui.message and ui.message[0] in ('设置导入失败', '设置导出失败'):
            ui.dismiss()
        return True
    except Exception as exc:
        if not app._closing:
            ui.error(error, str(exc) or type(exc).__name__)
            ui.notice(error + '，请查看上方提示。', error=True)
        return False
    finally:
        app._offline_dialog = False


class ProfileDialog(tk.Toplevel):
    def __init__(self, app, store):
        super().__init__(app.root)
        self.app, self.store = app, store
        self.selected = self.revision = None
        p, btn = app.px, app.ui.btn
        self.title('配置方案')
        self.transient(app.root)
        self.configure(bg='#eef3f7')
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        width, height = min(sw - p(24), p(850)), min(sh - p(76), p(570))
        self.geometry(f'{width}x{height}+{max(0,(sw-width)//2)}+{max(0,(sh-height)//2-p(15))}')
        self.minsize(min(width, p(730)), min(height, p(440)))
        self.bind('<Escape>', lambda _event: self.destroy())

        header = tk.Frame(self, bg='#102b40', padx=p(20), pady=p(15))
        header.pack(fill='x')
        btn(header, '保存为新方案', lambda: self.run(self.save_new), primary=True).pack(side='right')
        btn(header, '导入 ZIP', lambda: self.run(self.import_file)).pack(side='right', padx=p(9))
        tk.Label(header, text='配置方案', bg=header['bg'], fg='white', font=app.f_title).pack(anchor='w')
        tk.Label(header, text='本机保存   ·   名单、模板、策略与窗口标定',
                 bg=header['bg'], fg='#97e8d7', font=app.f_small).pack(anchor='w')

        self.actions = []
        def action(parent, text, command, **style):
            widget = btn(parent, text, lambda: self.run(command), **style)
            self.actions.append(widget)
            return widget

        footer = tk.Frame(self, bg='white', padx=p(18), pady=p(11))
        footer.pack(side='bottom', fill='x')
        action(footer, '载入方案', self.load, primary=True).pack(side='right')
        btn(footer, '关闭', self.destroy).pack(side='right', padx=p(9))
        self.notice = app.ui.flow(footer, '', width=410)
        self.notice.pack(side='left', fill='x', expand=True)

        body = tk.Frame(self, bg='#eef3f7')
        body.pack(fill='both', expand=True, padx=p(16), pady=p(15))
        body.columnconfigure(0, weight=4, uniform='profiles')
        body.columnconfigure(1, weight=6, uniform='profiles')
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg='white', padx=p(12), pady=p(12))
        left.grid(row=0, column=0, sticky='nsew', padx=(0,p(12)))
        right = tk.Frame(body, bg='white', padx=p(15), pady=p(12))
        right.grid(row=0, column=1, sticky='nsew')
        self.count = app.ui.label(left, '', font=app.f_section)
        self.count.pack(anchor='w', pady=(0,p(7)))
        tools = tk.Frame(left, bg='white')
        tools.pack(side='bottom', fill='x', pady=(p(9),0))
        for text, command in [('复制', self.copy), ('重命名', self.rename), ('删除', self.remove)]:
            w = action(tools, text, command)
            w.configure(padx=p(8))
            if text == '删除':
                w.configure(fg='#b51c39')
            w.pack(side='left', expand=True, fill='x', padx=p(2))
        self.list = tk.Listbox(left, font=app.f_body, width=1, height=4,
                               activestyle='none', bg='#f4f8fb', fg='#162d43',
                               selectbackground='#ccefe7', selectforeground='#085951',
                               highlightthickness=0, relief='flat', exportselection=False)
        sx = ttk.Scrollbar(left, command=self.list.xview, orient='horizontal')
        sy = ttk.Scrollbar(left, command=self.list.yview)
        self.list.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sx.pack(side='bottom', fill='x')
        sy.pack(side='right', fill='y')
        self.list.pack(fill='both', expand=True)
        self.list.bind('<<ListboxSelect>>', lambda _e: self.run(self.preview))

        tools = tk.Frame(right, bg='white')
        tools.pack(side='bottom', fill='x', pady=(p(8),0))
        action(tools, '用当前配置更新', self.replace).pack(side='left')
        action(tools, '导出 ZIP', self.export_file).pack(side='left', padx=p(8))
        self.details = tk.Text(right, width=1, height=5, wrap='char', relief='flat', bg='white',
                               fg='#243e52', font=app.f_body, spacing3=p(4), highlightthickness=0)
        bar = ttk.Scrollbar(right, command=self.details.yview)
        self.details.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.details.pack(fill='both', expand=True)
        self.details.tag_configure('heading', font=app.f_section, foreground='#00776f', spacing3=p(10))
        self.details.tag_configure('sub', font=app.f_small, foreground='#536980', spacing1=p(8))
        self.details.tag_configure('risk', foreground='#a44a12')
        self.run(self.refresh)
        self.grab_set()
        self.list.focus_set()

    def run(self, command):
        try:
            command()
        except Exception as exc:
            messagebox.showerror('方案操作未完成', str(exc) or type(exc).__name__, parent=self)

    def refresh(self, name=None, hint=''):
        names = self.store.names()
        self.list.delete(0, 'end')
        self.count.configure(text=f'本机方案    {len(names)}')
        if names:
            self.list.insert('end', *names)
            index = names.index(name) if name in names else 0
            self.list.selection_set(index)
            self.list.see(index)
        self.preview()
        if hint:
            self.notice.configure(text=hint)

    def preview(self):
        text = self.details
        text.configure(state='normal')
        text.delete('1.0', 'end')
        self.selected = self.revision = None
        for b in self.actions:
            b.configure(state='disabled')
        try:
            if not self.list.curselection():
                text.insert('end', '为不同设备或打法保存设置\n', 'heading')
                text.insert('end', '点击「保存为新方案」为当前配置命名。\n\n'
                            '已有方案包时，点击「导入 ZIP」。导入后可先查看内容，再决定是否载入。')
                self.notice.configure(text='方案只保存在本机。')
                return
            self.selected = name = self.list.get(self.list.curselection()[0])
            raw = _unchanged(self.store.path(name), None)
            self.revision = sha256(raw).digest()
            self.notice.configure(text='载入前会保留原配置。切换后须重新核对画面。')
            text.insert('end', name + '\n', 'heading')
            try:
                cfg = _unpack(raw, preview=True).config
            except Exception as exc:
                text.insert('end', '无法读取方案\n' + str(exc), 'risk')
                for b in self.actions:
                    if b['text'] in ('删除', '重命名'):
                        b.configure(state='normal')
                return
            for b in self.actions:
                b.configure(state='normal')
            def section(title, value, style=''):
                text.insert('end', title + '\n', 'sub')
                text.insert('end', value + '\n', style)
            size = ' × '.join(map(str, cfg.calibration_size)) or '未记录分辨率'
            section('目标窗口与标定', f'{cfg.target_window or "未指定"}    ·    {size}\n'
                    f'UI {core.game_ui.MODES[cfg.game_ui_mode]}    ·    {"相对坐标" if cfg.relative_to_window else "屏幕坐标"}')
            enabled = cfg.enabled_template_indices()
            labels = [(cfg.template_names[i] if i < len(cfg.template_names) else '') or
                      Path(cfg.templates[i]).stem for i in enabled]
            section(f'已启用 {len(enabled)} / {len(cfg.templates)} 项', '、'.join(labels) or '尚未选择')
            section('买卖与刷新', (f'资金切换 {cfg.fund_low} / {cfg.fund_high}' if cfg.fund_cycle else '固定名单') +
                    f'    ·    {cfg.click_interval_ms} ms    ·    {"出售奖励" if cfg.reward_auto_sell else "保留奖励"}')
            flags = []
            if not cfg.foreground_only:
                flags.append('已关闭前台限制')
            if cfg.strategy.get('initial') and cfg.fund_cycle:
                flags.append('切组时允许清仓旧牌')
            section('启动与停止', f'{cfg.hotkey_start} 开始    ·    {cfg.hotkey_stop} 停止')
            if flags:
                section('请特别核对', '、'.join(flags), 'risk')
        finally:
            text.configure(state='disabled')
            text.yview_moveto(0)

    def ask(self, title, default=''):
        name = simpledialog.askstring(title, '方案名称（最多 48 个字符）', initialvalue=default, parent=self)
        return None if name is None else _component(name.strip())

    def confirm(self, question):
        return messagebox.askyesno('配置方案', question, parent=self, default='no')

    def save_new(self):
        name = self.ask('保存当前配置')
        if name:
            _idle(self.app)
            self.store.save(name, _current(self.app))
            self.refresh(name, '已将当前配置和模板保存为新方案。')

    def replace(self):
        if self.confirm(f'用当前配置和模板替换「{self.selected}」？原方案内容将被覆盖。'):
            _idle(self.app)
            self.store.save(self.selected, _current(self.app), expected=self.revision)
            self.refresh(self.selected, '已更新所选方案。')

    def copy(self):
        name = self.ask('复制方案', self.selected[:44] + ' 副本')
        if name:
            self.store.copy(self.selected, name, expected=self.revision)
            self.refresh(name, '已复制方案。')

    def rename(self):
        name = self.ask('重命名方案', self.selected)
        if name and name != self.selected:
            self.store.rename(self.selected, name, expected=self.revision)
            self.refresh(name, '已重命名方案。')

    def remove(self):
        if self.confirm(f'删除「{self.selected}」？已载入的配置和本机模板会保留。'):
            self.store.delete(self.selected, expected=self.revision)
            self.refresh(hint='已删除所选方案。')

    def import_file(self):
        path = filedialog.askopenfilename(parent=self, title='导入配置方案', filetypes=[('配置方案', '*.zip')])
        if path:
            name = self.ask('导入为本机方案', Path(path).stem[:48])
            if name:
                self.store.import_file(path, name)
                self.refresh(name, '已导入。当前配置未改变。')

    def export_file(self):
        path = filedialog.asksaveasfilename(parent=self, title='导出配置和模板到新文件',
                    defaultextension='.zip', initialfile=self.selected + '.zip',
                    filetypes=[('配置方案', '*.zip')], confirmoverwrite=False)
        if path:
            self.store.export_file(self.selected, path, expected=self.revision)
            self.notice.configure(text='导出完成。方案包包含窗口标题及自定义模板。')

    def load(self):
        if self.confirm(f'载入「{self.selected}」并替换当前配置？\n名单、模板、策略、热键与设备标定会一起切换。\n载入后请重新核对游戏画面。'):
            activate(self.app, self.store, self.selected, expected=self.revision)
            self.destroy()


def open_dialog(app):
    if getattr(app, '_offline_dialog', False):
        app.ui.notice('请先关闭当前操作窗口。')
        return None
    try:
        _idle(app)
        store = ProfileStore(app.base_dir)
    except (OSError, ValueError) as exc:
        app.ui.notice(str(exc), error=True)
        return None
    app._offline_dialog = True
    try:
        dialog = ProfileDialog(app, store)
        def closed(event):
            if event.widget is dialog:
                app._offline_dialog = False
        dialog.bind('<Destroy>', closed, add='+')
        return dialog
    except Exception:
        app._offline_dialog = False
        raise
