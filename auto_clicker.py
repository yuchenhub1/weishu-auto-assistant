"""卫戍自动倒转助手

一个 Windows 桌面小工具：按设定的间隔在固定位置连点鼠标，同时不断在一个
指定屏幕区域里寻找模板图片；一旦匹配分数达到阈值，就点击匹配到的位置。

用法：
    python auto_clicker.py

依赖：Pillow、numpy、opencv-python-headless（见 requirements.txt）。
"""
from __future__ import annotations

import gc
import os
import queue
import shutil
import sys
import tempfile
from collections import deque
from threading import Lock
import time
import traceback
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, simpledialog, ttk

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageGrab, ImageTk

import core
import viewport
import diagnostics
import workspace_ui
import bench_editor
import front_library
import region_editor
import regions
import reward_bench
import stack_cards
import winapi
from tk_traces import on_destroy, watch_write
from core import ClickerConfig, Engine, EngineState, VERSION


# ---------------------------------------------------------------------------
# 目录 / 资源
# ---------------------------------------------------------------------------


def app_dir() -> Path:
    """可写目录：源码运行时是脚本目录，打包后是 exe 所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_dir() -> Path:
    """只读资源目录：打包后位于 PyInstaller 的临时解包目录。"""
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) if meipass else Path(__file__).resolve().parent


def builtin_coin_template_paths() -> list[str]:
    """内置的盟约之币图标模板（assets/coin_templates 里，随 exe 一起打包）。

    同时包含旧 2560 宽窗口的 5 张模板，以及 2026-12-27 的 1920×1080 录屏
    新裁的 3 张动画状态模板；低分辨率下内置模板认不到时，用户可在界面
    「金币识别模板」截屏添加自己的模板覆盖内置列表。
    """
    try:
        folder = resource_dir() / "assets" / "coin_templates"
        return [str(p) for p in sorted(folder.glob("*.png")) if p.is_file()]
    except Exception:
        return []


def builtin_money_template_paths() -> list[str]:
    """内置资金数字 0~9 模板（assets/money_digits 里，随 exe 一起打包）。"""
    try:
        folder = resource_dir() / "assets" / "money_digits"
        files = [p for p in folder.glob("*.png") if p.is_file()]
        return [str(p) for p in sorted(files, key=lambda p: p.stem)]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 配色 & 字体
# ---------------------------------------------------------------------------

BG = "#f1f5f9"
CARD = "#ffffff"
CARD_ALT = "#f6f9fd"
BORDER = "#dbe4ef"
TEXT = "#122033"
MUTED = "#536980"
ACCENT = "#00776f"
ACCENT_HOVER = "#00645f"
ACCENT_SOFT = "#e7efff"
GREEN = "#0a9161"
GREEN_SOFT = "#e3f7ef"
RED = "#b51c39"
WARN = "#b46a0a"
NAVY = "#12314e"
NAVY_SOFT = "#1b466a"
NAVY_SUBTITLE = "#b8d5ee"
DOCK_BG = "#f8fbff"

# 字号倍率只影响文字，不影响截图识别/点击；小/标准/大/特大。
UI_FONT_OPTIONS = (("小", 0.90), ("标准", 1.00), ("大", 1.15), ("特大", 1.30))
UI_FONT_SPECS = (
    ("f_title", 21, "bold"),
    ("f_subtitle", 11, "normal"),
    ("f_section", 15, "bold"),
    ("f_body", 13, "normal"),
    ("f_body_bold", 13, "bold"),
    ("f_small", 12, "normal"),
    ("f_tiny", 11, "normal"),
    ("f_button", 12, "bold"),
    ("f_big_button", 14, "bold"),
    ("f_log", 12, "normal"),
    ("f_mono_value", 10, "bold"),
)


def _pick_font_family(root: tk.Misc) -> str:
    try:
        installed = set(tkfont.families(root))
    except Exception:
        installed = set()
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "微软雅黑", "Segoe UI", "SimHei"):
        if name in installed:
            return name
    return "TkDefaultFont"


class SlimSlider(tk.Canvas):
    """一条细长的蓝色滑杆（tk.Scale 在高分屏下滑块容易和背景融为一体）。"""

    def __init__(self, parent, variable: tk.DoubleVar, command=None, *,
                 width: int = 200, height: int = 26, bg: str = CARD,
                 accent: str = ACCENT, trough: str = "#dbe7fa"):
        super().__init__(parent, width=width, height=height, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2", takefocus=0)
        self.variable = variable
        self.command = command
        self.accent = accent
        self.trough = trough
        self._h = height
        self._w_pref = width
        self._pressed = False
        self._trace = watch_write(self, variable, self._on_var_changed)
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", lambda _e: self._redraw())
        self.after_idle(self._redraw)

    @property
    def disabled(self) -> bool:
        try:
            return str(self.cget("state")) == "disabled"
        except Exception:
            return False

    def _value(self) -> float:
        try:
            return max(0.0, min(1.0, float(self.variable.get())))
        except Exception:
            return 0.0

    def _on_var_changed(self, *_args) -> None:
        self._redraw()

    def _on_press(self, event) -> None:
        if self.disabled:
            return
        self._pressed = True
        self._set_from_x(event.x)

    def _on_drag(self, event) -> None:
        if self.disabled or not self._pressed:
            return
        self._set_from_x(event.x)

    def _on_release(self, _event) -> None:
        self._pressed = False

    def _set_from_x(self, x: int) -> None:
        w = max(self.winfo_width(), self._w_pref)
        r = self._h / 2.0
        usable = max(1.0, w - 2 * r)
        val = max(0.0, min(1.0, (x - r) / usable))
        val = round(val, 2)
        self.variable.set(val)
        self._redraw()
        if self.command:
            self.command(val)

    def _redraw(self) -> None:
        try:
            w = max(self.winfo_width(), self._w_pref)
            h = max(self.winfo_height(), self._h)
            self.delete("all")
            cy = h / 2.0
            r = min(h * 0.28, 9 * max(1.0, h / self._h))
            x0, x1 = r + 1, w - r - 1
            val = self._value()
            x = x0 + (x1 - x0) * val
            track_w = max(4, int(h * 0.24))
            self.create_line(x0, cy, x1, cy, width=track_w, fill=self.trough, capstyle="round")
            if x > x0 + 1:
                self.create_line(x0, cy, x, cy, width=track_w, fill=self.accent, capstyle="round")
            # 白色描边让滑块更立体
            self.create_oval(x - r - 1, cy - r - 1, x + r + 1, cy + r + 1,
                             fill="#ffffff", outline="#ffffff")
            self.create_oval(x - r, cy - r, x + r, cy + r, fill=self.accent, outline=self.accent)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 主应用
# ---------------------------------------------------------------------------


class _RuntimeEvents:
    """后台线程只写数据。控制通知与日志有各自的上限，不互相挤占。"""
    LIMIT = 500
    MEMORY_BYTES = 512 * 1024

    def __init__(self):
        self._lock = Lock()
        self._control_lock = Lock()
        self._controls = {}
        self._views = {k: deque(maxlen=self.LIMIT) for k in ('all', 'warn', 'error')}
        self._serial = self._errors = self._warnings = 0
        self._alert = None
        self._archive = tempfile.SpooledTemporaryFile(max_size=self.MEMORY_BYTES)
        self._length = self._archived = 0
        self._failure = ''

    def put(self, event):
        kind, payload = event
        if kind == 'log':
            self.record(str(payload))
            return
        with self._control_lock:
            if kind == 'finished':
                # 多次启动时只需处理最新一轮结束通知。
                self._controls[kind] = max(payload, self._controls.get(kind, -1))
            elif kind == 'hotkey' and payload == 'stop':
                self._controls.pop('blocked_start', None)
                self._controls.pop('start', None)
                self._controls['stop'] = None
            elif 'stop' not in self._controls:
                if kind == 'blocked_start':
                    self._controls[kind] = None
                elif kind == 'hotkey' and payload == 'start':
                    self._controls['start'] = None

    def get_nowait(self):
        with self._control_lock:
            if not self._controls:
                raise queue.Empty
            kind = 'stop' if 'stop' in self._controls else next(iter(self._controls))
            payload = self._controls.pop(kind)
            return ('hotkey', kind) if kind in ('start', 'stop') else (kind, payload)

    def record(self, line, level=None, alert=True):
        level = level or workspace_ui.severity(line)
        text = f"[{time.strftime('%H:%M:%S')}] {line}"
        with self._lock:
            if self._archive.closed:
                return
            self._serial += 1
            item = (self._serial, text, level)
            self._views['all'].append(item)
            if level in ('warn', 'error'):
                self._views['warn'].append(item)
            if level == 'error':
                self._views['error'].append(item)
                self._errors += 1
                if alert:
                    self._alert = line
            elif level == 'warn':
                self._warnings += 1
            if not self._failure:
                raw = (text + '\n').encode('utf-8', errors='replace')
                try:
                    self._archive.write(raw)
                    self._length += len(raw)
                    self._archived += 1
                except OSError as exc:
                    self._failure = f'日志临时文件写入失败，后续仅保留近期记录。{exc}'
                    self._alert = self._failure

    def snapshot(self, key, since):
        """按序号取增量。筛选时从独立的近期警告与错误记录中重绘。"""
        with self._lock:
            if since == self._serial:
                return None
            rows = []
            for number, text, level in reversed(self._views[key]):
                if number <= since:
                    break
                rows.append((text, level))
            latest = self._views['all'][-1][1:] if self._serial else None
            return self._serial, self._errors, self._warnings, latest, rows[::-1]

    def take_alert(self):
        with self._lock:
            value, self._alert = self._alert, None
            return value

    def export(self, output):
        """按块复制导出开始时的快照，写目标文件时允许后台继续记录。"""
        with self._lock:
            length, count = self._length, self._archived
            retained = {}
            if self._failure:
                for view in self._views.values():
                    retained.update((i, text) for i, text, _ in view if i > count)
            warning = self._failure
            count += len(retained)
        header = (f"卫戍自动倒转助手 V{VERSION} 运行日志\n"
                  f"导出时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                  + (f"记录可能不完整。{warning}\n共导出 {count} 行\n" if warning else
                     f"本次启动以来共 {count} 行\n") + "=" * 56 + "\n")
        output.write(header.encode('utf-8-sig'))
        pos = 0
        while pos < length:
            with self._lock:
                try:
                    self._archive.seek(pos)
                    chunk = self._archive.read(min(length - pos, 128 * 1024))
                finally:
                    self._archive.seek(0, os.SEEK_END)
            if not chunk:
                raise OSError('临时日志读取不完整')
            output.write(chunk)
            pos += len(chunk)
        for i in sorted(retained):
            output.write((retained[i] + '\n').encode('utf-8', errors='replace'))
        return count, warning

    def close(self):
        with self._lock:
            try:
                self._archive.close()
            except OSError:
                pass


class AutoClickerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.base_dir = app_dir()
        self.config_file = self.base_dir / "config.json"
        self.templates_dir = self.base_dir / "templates"
        try:
            self.templates_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        # ---- 缩放 ----
        try:
            dpi = float(root.winfo_fpixels("1i"))
        except Exception:
            dpi = 96.0
        self.S = max(0.8, dpi / 96.0)
        self.font_family = _pick_font_family(root)
        self._ui_font_scale = 1.0
        self.ui_font_buttons: dict[float, tk.Button] = {}

        self.backend = winapi.WindowsBackend()
        self.strategy={}
        self.last_engine215=None
        self.engine: Optional[Engine] = None
        self._engine_generation = 0
        self.events = _RuntimeEvents()
        on_destroy(self.root, self.events.close)
        self.template_paths: list[Path] = []
        self.template_enabled: list[bool] = []
        self.template_names: list[str] = []
        self.template_kind: list[str] = []
        self.template_bodies: list[str] = []
        self.template_auto_sell: list[bool] = []
        self.template_elite_sell: list[bool] = []
        self.template_use_coins: list[bool] = []
        self.template_min_funds: list[int] = []
        self.template_roles=[]
        self.fund_cycle=False
        self.fund_low,self.fund_high=20,90
        self.reward_exclude_paths: list[Path] = []
        self.reward_exclude_enabled: list[bool] = []
        self.reward_exclude_names: list[str] = []
        self.coin_custom_paths: list[Path] = []
        self._thumbnails: list[ImageTk.PhotoImage] = []
        self._template_cards: dict[int, dict] = {}
        self._reward_exclude_cards: dict[int, dict] = {}
        self._coin_template_cards: dict[int, dict] = {}
        self.template_summary_labels: dict[str, tk.Label] = {}
        self.template_empty_labels: dict[str, tk.Label] = {}
        self.template_summary_label: Optional[tk.Label] = None
        self.template_empty_label: Optional[tk.Label] = None
        self._sell_min_inliers = 8
        self._sell_after_buy_ms = 500
        self._sell_after_select_ms = 140
        self._sell_after_key_ms = 250
        self._coin_match_threshold = 0.70
        self._coin_drag_hold_ms = 120
        self._coin_drag_steps = 12
        self._coin_drag_step_ms = 20
        self._coin_after_drag_ms = 350
        self._coin_zoom_scale = 1.195
        self._coin_drop_offset_y = 90
        self._reward_match_threshold = 0.82
        self._reward_confirm_delay_ms = 800
        self._money_digit_threshold = 0.80
        self._capture_body_index: Optional[int] = None
        self._capture_kind: str = "operator"
        self._bench_calib_first: Optional[tuple[int, int]] = None
        self._coin_calib_first: Optional[tuple[int, int]] = None
        self._money_calib_first: Optional[tuple[int, int]] = None

        # ---- 状态 ----
        self._countdown_job: Optional[str] = None
        self._countdown: Optional[dict] = None
        self._hotkey_capture: Optional[str] = None
        self._capture_overlay: Optional[tk.Toplevel] = None
        self._bench_editing = False
        self.reward_boxes = []
        self._latest_report = None
        self.calibration_size = []
        self.refresh_box_size = []
        self.follow_money_digits = False
        self._capture_photo: Optional[ImageTk.PhotoImage] = None
        self._capture_shot: Optional[Image.Image] = None
        self._capture_origin = (0, 0)
        self._capture_start: Optional[tuple[int, int]] = None
        self._capture_rect_id: Optional[int] = None
        self._capture_size_id: Optional[int] = None
        self._closing = False
        self._tick_job: Optional[str] = None
        self._stop_requested = False
        self._config_widgets: list[tk.Misc] = []
        self._last_finished_state: Optional[EngineState] = None
        self._last_triggered_at = 0.0
        self._hotkey_monitor: Optional[winapi.HotkeyMonitor] = None

        self.var_coin_fast = tk.BooleanVar(self.root, value=True)
        self.game_ui_mode = tk.StringVar(self.root, value="auto")
        self._screen_panel = None
        self._video_panel = None
        self._offline_dialog = False
        self._make_vars()
        self._build_fonts()
        self._build_styles()
        self._build_ui()
        self._load_config()
        self.ui.update(True)
        self.root.report_callback_exception=self._ui_exception
        if not os.environ.get("AUTO_CLICKER_SMOKE_TEST_MS"):
            self._setup_hotkeys()
        self._setup_bindings()
        self._log("程序已启动")
        self.root.after(40,self.ui.initialize)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._tick)

    # ------------------------------------------------------------------
    # 缩放 & 字体
    # ------------------------------------------------------------------
    def px(self, value: float) -> int:
        return max(1, int(round(value * self.S)))

    def _build_fonts(self) -> None:
        fam = self.font_family
        for attr, size, weight in UI_FONT_SPECS:
            setattr(self, attr, tkfont.Font(
                root=self.root, family=fam,
                size=-self.px(size * self._ui_font_scale), weight=weight,
            ))

    def _set_ui_font_scale(self, scale: float, *, persist: bool = True) -> None:
        """调整整套界面字号并可选保存；不改图片模板尺度，也不改识别参数。"""
        try:
            val = max(0.80, min(1.40, float(scale)))
        except (TypeError, ValueError):
            return
        self._ui_font_scale = val
        for attr, size, _weight in UI_FONT_SPECS:
            getattr(self, attr).configure(size=-self.px(size * val))
        for option_scale, btn in getattr(self, "ui_font_buttons", {}).items():
            active = abs(option_scale - val) < 0.01
            try:
                btn.configure(
                    bg=ACCENT if active else "#f1f5f9",
                    fg="#ffffff" if active else TEXT,
                    activebackground=ACCENT_HOVER if active else "#e0eaf8",
                    activeforeground="#ffffff" if active else TEXT,
                )
                btn._round()
            except Exception:
                pass
        if hasattr(self,'ui'):
            for _,_,_,fit in self.ui.panels.values():
                self.root.after_idle(fit)
        if persist and not self._closing:
            name = next((n for n, v in UI_FONT_OPTIONS if abs(v - val) < 0.01), "自定义")
            self._log(f"界面字号已设为「{name}」（{round(val * 100)}%），自动保存。")
            self._save_config_silent()

    # ------------------------------------------------------------------
    # ttk 样式
    # ------------------------------------------------------------------
    def _build_styles(self) -> None:
        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.style.configure(
            "Template.Treeview",
            background=CARD_ALT,
            fieldbackground=CARD_ALT,
            foreground=TEXT,
            borderwidth=0,
            relief="flat",
            rowheight=self.px(46),
            font=self.f_body,
        )
        self.style.map(
            "Template.Treeview",
            background=[("selected", ACCENT_SOFT)],
            foreground=[("selected", TEXT)],
        )
        self.style.layout("Template.Treeview", [
            ("Template.Treeview.treearea", {"sticky": "nswe"}),
        ])
        self.style.configure(
            "Vertical.TScrollbar",
            gripcount=0,
            background="#cbd8e8",
            darkcolor="#cbd8e8",
            lightcolor="#cbd8e8",
            troughcolor=BG,
            bordercolor=BG,
            arrowcolor=MUTED,
            relief="flat",
            width=self.px(11),
        )

    # ------------------------------------------------------------------
    # tk 变量
    # ------------------------------------------------------------------
    def _make_vars(self) -> None:
        self.var_click_x = tk.StringVar(master=self.root, value="")
        self.var_click_y = tk.StringVar(master=self.root, value="")
        self.var_click_interval = tk.StringVar(master=self.root, value="150")
        self.var_threshold = tk.DoubleVar(master=self.root, value=0.85)
        self.var_detect_interval = tk.StringVar(master=self.root, value="80")
        self.var_after_trigger = tk.StringVar(master=self.root, value="301")
        self.var_hit_clicks = tk.StringVar(master=self.root, value="2")
        self.var_verify_click = tk.BooleanVar(master=self.root, value=True)
        self.var_verify_delay = tk.StringVar(master=self.root, value="250")
        self.var_offset_x = tk.StringVar(master=self.root, value="0")
        self.var_offset_y = tk.StringVar(master=self.root, value="0")
        self.var_target = tk.StringVar(master=self.root, value="明日方舟")
        self.var_region = tk.StringVar(master=self.root, value="")
        self.var_bench_region = tk.StringVar(master=self.root, value="")
        self.var_coin_region = tk.StringVar(master=self.root, value="")
        self.var_money_region = tk.StringVar(master=self.root, value="")
        self.var_sell_key = tk.StringVar(master=self.root, value="X")
        self.var_relative = tk.BooleanVar(master=self.root, value=True)
        self.var_foreground_only = tk.BooleanVar(master=self.root, value=True)
        self.var_corner_stop = tk.BooleanVar(master=self.root, value=True)
        self.var_single_trigger = tk.BooleanVar(master=self.root, value=True)
        self.var_stop_on_error = tk.BooleanVar(master=self.root, value=False)
        self.var_coin_click_verify = tk.BooleanVar(master=self.root, value=True)
        self.var_coin_sell_use_drag = tk.BooleanVar(master=self.root, value=False)
        self.var_reward_enabled = tk.BooleanVar(master=self.root, value=True)
        self.var_reward_auto_sell = tk.BooleanVar(master=self.root, value=False)
        self.var_hotkey_start = tk.StringVar(master=self.root, value="F8")
        self.var_hotkey_stop = tk.StringVar(master=self.root, value="F9")
        self.var_threshold_label = tk.StringVar(master=self.root, value="0.85")
        self.var_status = tk.StringVar(master=self.root, value="○ 未运行")
        self.var_tip = tk.StringVar(master=self.root, value="")
        self.var_hotkey_start_label = tk.StringVar(master=self.root, value="开始 · F8")
        self.var_hotkey_stop_label = tk.StringVar(master=self.root, value="停止 · F9")

    # ------------------------------------------------------------------
    # 通用控件工厂
    # ------------------------------------------------------------------
    def _label(self, parent, text="", *, muted=False, small=False, bold=False, bg=CARD):
        return tk.Label(
            parent,
            text=text,
            bg=bg,
            fg=MUTED if muted else TEXT,
            font=self.f_small if small else (self.f_body_bold if bold else self.f_body),
            anchor="w",
            justify="left",
        )

    def _entry(self, parent, var: tk.StringVar, *, width=6, justify="center"):
        e = tk.Entry(
            parent,
            textvariable=var,
            width=width,
            justify=justify,
            font=self.f_body,
            relief="flat",
            bd=0,
            bg=CARD_ALT,
            fg=TEXT,
            insertbackground=TEXT,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            disabledbackground="#eef2f7",
            disabledforeground="#93a1b4",
        )
        return e

    def _spinbox(self, parent, var: tk.StringVar, *, from_: int = 0, to: int = 999999,
                 width=6, increment=1):
        s = tk.Spinbox(
            parent,
            textvariable=var,
            from_=from_,
            to=to,
            increment=increment,
            width=width,
            justify="center",
            font=self.f_body,
            relief="flat",
            bd=0,
            bg=CARD_ALT,
            fg=TEXT,
            insertbackground=TEXT,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            buttonbackground="#eaf1fa",
            disabledbackground="#eef2f7",
            disabledforeground="#93a1b4",
            repeatdelay=250,
            repeatinterval=25,
        )
        return s

    def _button(self, parent, text, command, *, kind="secondary", small=False,
                padx=10, pady=4, width=None) -> tk.Button:
        if kind == "primary":
            bg, fg, hover, active = ACCENT, "#ffffff", ACCENT_HOVER, "#1b4bd0"
        elif kind == "ghost":
            bg, fg, hover, active = CARD, TEXT, "#edf3fb", "#e2ecfa"
        else:
            bg, fg, hover, active = "#edf3fb", TEXT, "#e0eaf8", "#d4e2f7"
        b = tk.Button(
            parent,
            text=text,
            command=command,
            font=self.f_small if small else self.f_body_bold,
            relief="flat",
            bd=0,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground=fg,
            disabledforeground="#9cafc4",
            highlightthickness=0,
            padx=self.px(padx),
            pady=self.px(pady),
            cursor="hand2",
            takefocus=0,
            width=width,
        )

        def _enter(_e, b=b, color=hover):
            if str(b.cget("state")) != "disabled":
                b.configure(bg=color)

        def _leave(_e, b=b, color=bg):
            if str(b.cget("state")) != "disabled":
                b.configure(bg=color)

        b.bind("<Enter>", _enter)
        b.bind("<Leave>", _leave)
        return b

    def _checkbutton(self, parent, text, var, command=None, *, bg=CARD, wrap=None, small=True):
        cb = tk.Checkbutton(
            parent,
            text=text,
            variable=var,
            command=command,
            bg=bg,
            fg=TEXT,
            activebackground=bg,
            activeforeground=TEXT,
            selectcolor="#ffffff",
            disabledforeground="#9cafc4",
            font=self.f_small if small else self.f_body,
            anchor="w",
            justify="left",
            highlightthickness=0,
            bd=0,
            padx=0,
            cursor="hand2",
            takefocus=0,
        )
        if wrap:
            cb.configure(wraplength=self.px(wrap))
        return cb

    def _register_config_widget(self, widget: tk.Misc) -> tk.Misc:
        self._config_widgets.append(widget)
        return widget

    # ------------------------------------------------------------------
    # Navigation, forms, status and diagnostics live in the Tk presentation layer.
    def _build_ui(self):
        self.ui=workspace_ui.Workspace(self,resource_dir()/'assets',SlimSlider,UI_FONT_OPTIONS)

    def _ui_exception(self,kind,value,tb):
        if self._closing:
            return
        if self.engine is not None and self.engine.is_alive():
            self.engine.request_stop("界面异常，已暂停自动操作")
        try:
            (self.base_dir/"error.log").write_text("".join(traceback.format_exception(kind,value,tb)),encoding="utf-8")
        except OSError:
            pass
        self.ui.error('界面异常',str(value))

    def _on_threshold_changed(self, value=None) -> None:
        try:
            v = float(value) if value is not None else float(self.var_threshold.get())
            self.var_threshold_label.set(f"{v:.2f}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 配置：从界面读取 / 写回 / 保存
    # ------------------------------------------------------------------
    def _parse_optional_int(self, text: str, name: str) -> Optional[int]:
        text = (text or "").strip()
        if text == "":
            return None
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"「{name}」必须是整数，现在是：{text!r}")

    def _parse_required_int(self, text: str, name: str) -> int:
        v = self._parse_optional_int(text, name)
        if v is None:
            raise ValueError(f"「{name}」不能为空。")
        return v

    def _read_config_from_ui(self) -> ClickerConfig:
        cfg = ClickerConfig()
        cfg.game_ui_mode=self.game_ui_mode.get()
        cfg.strategy=dict(self.strategy)
        cfg.click_x = self._parse_optional_int(self.var_click_x.get(), "连点位置 X")
        cfg.click_y = self._parse_optional_int(self.var_click_y.get(), "连点位置 Y")
        cfg.click_interval_ms = self._parse_required_int(self.var_click_interval.get(), "连点间隔")
        cfg.ui_font_scale = float(self._ui_font_scale)
        cfg.threshold = float(self.var_threshold.get())
        cfg.detect_interval_ms = self._parse_required_int(self.var_detect_interval.get(), "识别间隔")
        cfg.after_trigger_ms = self._parse_required_int(self.var_after_trigger.get(), "触发后等待")
        cfg.hit_clicks = self._parse_required_int(self.var_hit_clicks.get(), "命中后点击次数")
        cfg.verify_click = bool(self.var_verify_click.get())
        cfg.verify_delay_ms = self._parse_required_int(self.var_verify_delay.get(), "复核等待")
        cfg.offset_x = self._parse_required_int(self.var_offset_x.get(), "触发偏移 X")
        cfg.offset_y = self._parse_required_int(self.var_offset_y.get(), "触发偏移 Y")
        cfg.templates = [str(p) for p in self.template_paths]
        cfg.template_enabled = [
            bool(self.template_enabled[i]) if i < len(self.template_enabled) else True
            for i in range(len(self.template_paths))
        ]
        cfg.template_names = [
            str(self.template_names[i]) if i < len(self.template_names) else ""
            for i in range(len(self.template_paths))
        ]
        cfg.template_kind = [
            self._template_kind_at(i) for i in range(len(self.template_paths))
        ]
        cfg.template_bodies = [
            str(self.template_bodies[i]) if i < len(self.template_bodies) else ""
            for i in range(len(self.template_paths))
        ]
        cfg.template_auto_sell = [
            bool(self.template_auto_sell[i]) if i < len(self.template_auto_sell) else False
            for i in range(len(self.template_paths))
        ]
        cfg.template_elite_sell = [
            bool(self.template_elite_sell[i]) if i < len(self.template_elite_sell) else False
            for i in range(len(self.template_paths))
        ]
        cfg.template_use_coins = [
            bool(self.template_use_coins[i]) if i < len(self.template_use_coins) else False
            for i in range(len(self.template_paths))
        ]
        cfg.fund_cycle=self.fund_cycle
        cfg.fund_low,cfg.fund_high=self.fund_low,self.fund_high
        cfg.template_roles=list(self.template_roles)
        cfg.template_min_funds = [
            max(0, int(self.template_min_funds[i])) if i < len(self.template_min_funds) else 0
            for i in range(len(self.template_paths))
        ]
        cfg.reward_exclude_templates = [str(p) for p in self.reward_exclude_paths]
        cfg.reward_exclude_enabled = [
            self._is_reward_exclude_enabled(i) for i in range(len(self.reward_exclude_paths))
        ]
        cfg.reward_exclude_names = [
            str(self.reward_exclude_names[i]) if i < len(self.reward_exclude_names) else ""
            for i in range(len(self.reward_exclude_paths))
        ]
        region_text = self.var_region.get().strip()
        if region_text:
            l, t, w, h = core.parse_region_text(region_text)
            cfg.region_left, cfg.region_top, cfg.region_width, cfg.region_height = l, t, w, h
        bench_text = self.var_bench_region.get().strip()
        if bench_text:
            l, t, w, h = core.parse_region_text(bench_text)
            cfg.bench_region_left, cfg.bench_region_top = l, t
            cfg.bench_region_width, cfg.bench_region_height = w, h
        coin_text = self.var_coin_region.get().strip()
        if coin_text:
            l, t, w, h = core.parse_region_text(coin_text)
            cfg.coin_region_left, cfg.coin_region_top = l, t
            cfg.coin_region_width, cfg.coin_region_height = w, h
        money_text = self.var_money_region.get().strip()
        if money_text:
            l, t, w, h = core.parse_region_text(money_text)
            cfg.money_region_left, cfg.money_region_top = l, t
            cfg.money_region_width, cfg.money_region_height = w, h
        # 原生核心只吃一份生效模板：自定义非空就只用自定义，否则使用内置。
        cfg.coin_templates = (
            [str(p) for p in self.coin_custom_paths]
            if self.coin_custom_paths else builtin_coin_template_paths()
        )
        cfg.money_templates = builtin_money_template_paths()
        cfg.money_digit_threshold = float(self._money_digit_threshold)
        cfg.coin_match_threshold = float(self._coin_match_threshold)
        cfg.coin_fast_drag = bool(self.var_coin_fast.get())
        cfg.sell_select_offset_y = getattr(self,'_sell_select_offset_y',0)
        cfg.coin_drag_hold_ms = int(self._coin_drag_hold_ms)
        cfg.coin_drag_steps = int(self._coin_drag_steps)
        cfg.coin_drag_step_ms = int(self._coin_drag_step_ms)
        cfg.coin_after_drag_ms = int(self._coin_after_drag_ms)
        cfg.coin_zoom_scale = float(self._coin_zoom_scale)
        cfg.coin_drop_offset_y = int(self._coin_drop_offset_y)
        cfg.sell_key = self.var_sell_key.get().strip().upper() or "X"
        cfg.sell_min_inliers = int(self._sell_min_inliers)
        cfg.sell_after_buy_ms = int(self._sell_after_buy_ms)
        cfg.sell_after_select_ms = int(self._sell_after_select_ms)
        cfg.sell_after_key_ms = int(self._sell_after_key_ms)
        cfg.coin_click_verify = bool(self.var_coin_click_verify.get())
        cfg.coin_sell_use_drag = bool(self.var_coin_sell_use_drag.get())
        cfg.relative_to_window = bool(self.var_relative.get())
        cfg.target_window = self.var_target.get().strip()
        cfg.hotkey_start = self.var_hotkey_start.get().strip()
        cfg.hotkey_stop = self.var_hotkey_stop.get().strip()
        cfg.foreground_only = bool(self.var_foreground_only.get())
        cfg.corner_stop = bool(self.var_corner_stop.get())
        cfg.single_trigger = bool(self.var_single_trigger.get())
        cfg.stop_on_error = bool(self.var_stop_on_error.get())
        cfg.reward_enabled = bool(self.var_reward_enabled.get())
        cfg.reward_auto_sell = bool(self.var_reward_auto_sell.get())
        cfg.reward_boxes = [list(box) for box in self.reward_boxes]
        cfg.calibration_size = list(self.calibration_size)
        cfg.refresh_box_size = list(self.refresh_box_size)
        cfg.follow_money_digits = self.follow_money_digits
        cfg.reward_match_threshold = float(self._reward_match_threshold)
        cfg.reward_confirm_delay_ms = int(self._reward_confirm_delay_ms)
        return cfg

    def _relative_template_path(self, p: Path) -> str:
        try:
            return os.path.relpath(str(p), str(self.base_dir))
        except ValueError:
            return str(p)

    def _save_config_silent(self) -> bool:
        """把当前界面（即使不完整）写回 config.json；失败不弹窗。"""
        try:
            if self._config_load_error:
                raise ValueError(self._config_load_error)
            cfg = self._read_config_from_ui()
            form = cfg.clone()
            cfg.sell_select_offset_y = self._sell_select_offset_y
            cfg.templates = [self._relative_template_path(p) for p in self.template_paths]
            cfg.template_bodies = [
                self._relative_template_path(Path(p)) if str(p).strip() else ""
                for p in self.template_bodies
            ]
            cfg.reward_exclude_templates = [
                self._relative_template_path(p) for p in self.reward_exclude_paths
            ]
            # 内置模板随程序分发，只持久化自定义路径。
            cfg.coin_templates = [self._relative_template_path(p) for p in self.coin_custom_paths]
            cfg.money_templates = []
            self._config_snapshot = core.save_config_file(
                self.config_file, cfg, expected=self._config_snapshot)
        except OSError as exc:
            self.ui.notice('写入失败，请检查目录权限',error=True)
            self.ui.error('配置未保存','写入磁盘失败，'+str(exc))
            return False
        except Exception as exc:
            self.ui.notice('配置未保存，请检查输入',error=True)
            self.ui.error('配置未保存',str(exc))
            return False
        self._saved_form = form
        self._close_save_failed = False
        # 配置已落盘。提示控件失效不能让调用方回滚已被配置引用的图片。
        try:
            self.ui.notice('已自动保存    '+time.strftime('%H:%M:%S'))
            if self.ui.message and self.ui.message[0]=='配置未保存':
                self.ui.dismiss()
            self.ui.updated=0
        except tk.TclError:
            pass
        return True

    def _load_config(self) -> None:
        self._config_load_error = ""
        try:
            cfg, self._config_snapshot = core.load_config_snapshot(self.config_file)
        except (ValueError, OSError) as exc:
            cfg, self._config_snapshot = ClickerConfig(), None
            self._config_load_error = (
                "无法读取 config.json，本次显示默认值并暂停保存，原文件已保留。"
                "请退出后检查文件或目录权限，如有 config.json.bak 可复制还原，再重新启动。\n"
                + str(exc))
        if self._config_snapshot is None:
            cfg.game_ui_mode = "auto"
            cfg.coin_fast_drag = True
        self._apply_config(cfg)

    def _apply_config(self, cfg):
        """Populate all form controls without assuming a new or existing file."""
        self._sell_select_offset_y = cfg.sell_select_offset_y
        self.game_ui_mode.set(cfg.game_ui_mode)
        self.strategy=dict(cfg.strategy)
        self.var_click_x.set("" if cfg.click_x is None else str(cfg.click_x))
        self.var_click_y.set("" if cfg.click_y is None else str(cfg.click_y))
        self.var_click_interval.set(str(cfg.click_interval_ms))
        self.var_threshold.set(cfg.threshold)
        self.var_threshold_label.set(f"{cfg.threshold:.2f}")
        self.var_detect_interval.set(str(cfg.detect_interval_ms))
        self.var_after_trigger.set(str(cfg.after_trigger_ms))
        self.var_hit_clicks.set(str(cfg.hit_clicks))
        self.var_verify_click.set(bool(cfg.verify_click))
        self.var_verify_delay.set(str(cfg.verify_delay_ms))
        self.var_offset_x.set(str(cfg.offset_x))
        self.var_offset_y.set(str(cfg.offset_y))
        if None not in (cfg.region_left, cfg.region_top, cfg.region_width, cfg.region_height):
            self.var_region.set(core.format_region_text(cfg.region_left, cfg.region_top,
                                                        cfg.region_width, cfg.region_height))
        else:
            self.var_region.set("")
        if None not in (cfg.bench_region_left, cfg.bench_region_top,
                        cfg.bench_region_width, cfg.bench_region_height):
            self.var_bench_region.set(core.format_region_text(
                cfg.bench_region_left, cfg.bench_region_top,
                cfg.bench_region_width, cfg.bench_region_height,
            ))
        else:
            self.var_bench_region.set("")
        if None not in (cfg.coin_region_left, cfg.coin_region_top,
                        cfg.coin_region_width, cfg.coin_region_height):
            self.var_coin_region.set(core.format_region_text(
                cfg.coin_region_left, cfg.coin_region_top,
                cfg.coin_region_width, cfg.coin_region_height,
            ))
        else:
            self.var_coin_region.set("")
        if None not in (cfg.money_region_left, cfg.money_region_top,
                        cfg.money_region_width, cfg.money_region_height):
            self.var_money_region.set(core.format_region_text(
                cfg.money_region_left, cfg.money_region_top,
                cfg.money_region_width, cfg.money_region_height,
            ))
        else:
            self.var_money_region.set("")
        self.var_sell_key.set(str(cfg.sell_key or "X").upper())
        self._sell_min_inliers = int(cfg.sell_min_inliers)
        self._sell_after_buy_ms = int(cfg.sell_after_buy_ms)
        self._sell_after_select_ms = int(cfg.sell_after_select_ms)
        self._sell_after_key_ms = int(cfg.sell_after_key_ms)
        self.var_coin_click_verify.set(bool(cfg.coin_click_verify))
        self.var_coin_sell_use_drag.set(bool(cfg.coin_sell_use_drag))
        self._coin_match_threshold = float(cfg.coin_match_threshold)
        self.var_coin_fast.set(cfg.coin_fast_drag)
        self._coin_drag_hold_ms = int(cfg.coin_drag_hold_ms)
        self._coin_drag_steps = int(cfg.coin_drag_steps)
        self._coin_drag_step_ms = int(cfg.coin_drag_step_ms)
        self._coin_after_drag_ms = int(cfg.coin_after_drag_ms)
        self._coin_zoom_scale = float(cfg.coin_zoom_scale)
        self._coin_drop_offset_y = int(cfg.coin_drop_offset_y)
        self.var_relative.set(bool(cfg.relative_to_window))
        self.var_target.set(cfg.target_window or "明日方舟")
        self.var_hotkey_start.set(cfg.hotkey_start or "F8")
        self.var_hotkey_stop.set(cfg.hotkey_stop or "F9")
        self.var_foreground_only.set(bool(cfg.foreground_only))
        self.var_corner_stop.set(bool(cfg.corner_stop))
        self.var_single_trigger.set(bool(cfg.single_trigger))
        self.var_stop_on_error.set(bool(cfg.stop_on_error))
        self.var_reward_enabled.set(bool(cfg.reward_enabled))
        self.var_reward_auto_sell.set(bool(cfg.reward_auto_sell))
        self.reward_boxes = cfg.reward_boxes
        self.calibration_size = cfg.calibration_size
        self.refresh_box_size = cfg.refresh_box_size
        self.follow_money_digits = cfg.follow_money_digits
        if self.reward_boxes:
            self.bench_status.set("奖励区 · 已校正")
        else:
            self.bench_status.set("使用默认十格")
        self._reward_match_threshold = float(cfg.reward_match_threshold)
        self._reward_confirm_delay_ms = int(cfg.reward_confirm_delay_ms)
        self._money_digit_threshold = float(cfg.money_digit_threshold)

        self.template_paths = []
        self.template_enabled = []
        self.template_names = []
        self.template_kind = []
        self.template_bodies = []
        self.template_auto_sell = []
        self.template_elite_sell = []
        self.template_use_coins = []
        self.template_min_funds = []
        self.fund_cycle=cfg.fund_cycle
        self.fund_low,self.fund_high=cfg.fund_low,cfg.fund_high
        self.fund_button.configure(text="资金切换 ✓" if self.fund_cycle else "资金切换")
        self.template_roles=[]
        for item in cfg.templates:
            p = Path(item)
            if not p.is_absolute():
                p = (self.base_dir / p).resolve()
            else:
                p = p.resolve()
            self.template_paths.append(p)
            i = len(self.template_paths) - 1
            self.template_enabled.append(
                bool(cfg.template_enabled[i]) if i < len(cfg.template_enabled) else True
            )
            self.template_names.append(
                str(cfg.template_names[i]) if i < len(cfg.template_names) else ""
            )
            raw_body = (str(cfg.template_bodies[i])
                        if i < len(cfg.template_bodies) else "").strip()
            if raw_body:
                bp = Path(raw_body)
                if not bp.is_absolute():
                    bp = (self.base_dir / bp).resolve()
                else:
                    bp = bp.resolve()
                self.template_bodies.append(str(bp))
            else:
                self.template_bodies.append("")
            self.template_auto_sell.append(
                bool(cfg.template_auto_sell[i]) if i < len(cfg.template_auto_sell) else False
            )
            self.template_elite_sell.append(
                bool(cfg.template_elite_sell[i]) if i < len(cfg.template_elite_sell) else False
            )
            self.template_use_coins.append(
                bool(cfg.template_use_coins[i]) if i < len(cfg.template_use_coins) else False
            )
            default="stack" if p.parent.name=="叠层干员" else "none"
            if self.template_names[i]=="诗怀雅" or p.stem=="模板_20261229_143303_1080p":
                default="economy"
            self.template_roles.append(cfg.template_roles[i] if i<len(cfg.template_roles) else default)
            self.template_min_funds.append(
                max(0, int(cfg.template_min_funds[i])) if i < len(cfg.template_min_funds) else 0
            )
            self.template_kind.append(cfg.template_kind_at(i))
        self.reward_exclude_paths = []
        self.reward_exclude_enabled = []
        self.reward_exclude_names = []
        for i, item in enumerate(cfg.reward_exclude_templates):
            p = Path(item)
            p = (self.base_dir / p) if not p.is_absolute() else p
            self.reward_exclude_paths.append(p.resolve())
            self.reward_exclude_enabled.append(
                bool(cfg.reward_exclude_enabled[i]) if i < len(cfg.reward_exclude_enabled) else True
            )
            self.reward_exclude_names.append(
                str(cfg.reward_exclude_names[i]) if i < len(cfg.reward_exclude_names) else ""
            )
        self.coin_custom_paths = []
        for item in cfg.coin_templates:
            p = Path(item)
            p = (self.base_dir / p) if not p.is_absolute() else p
            self.coin_custom_paths.append(p.resolve())
        self._refresh_template_tree()
        self._refresh_hotkey_labels()
        self._on_threshold_changed()
        self._set_ui_font_scale(float(cfg.ui_font_scale), persist=False)
        self._close_save_failed = False
        try:
            self._saved_form = self._read_config_from_ui().clone()
        except (ValueError, TypeError, tk.TclError):
            self._saved_form = None
        if self._config_load_error:
            self.ui.notice('配置读取失败，已暂停保存', error=True)
            self.ui.error('配置读取失败', self._config_load_error)

    # ------------------------------------------------------------------
    # 模板列表
    # ------------------------------------------------------------------
    def _make_thumb(self, path: Path) -> Optional[ImageTk.PhotoImage]:
        try:
            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((self.px(38), self.px(38)), Image.LANCZOS)
                bg = Image.new("RGBA", (self.px(40), self.px(40)), (246, 249, 253, 255))
                x = (bg.width - im.width) // 2
                y = (bg.height - im.height) // 2
                bg.alpha_composite(im, (max(0, x), max(0, y)))
                return ImageTk.PhotoImage(bg)
        except Exception:
            return None

    def _refresh_template_tree(self):
        self.ui.templates()

    def _refresh_reward_exclude_tree(self) -> None:
        """绘制「领奖时排除的干员」独立名单（不使用主买牌模板的数组下标）。"""
        frame = self.reward_exclude_list_frame
        self._reward_exclude_cards = {}
        try:
            for child in frame.winfo_children():
                child.destroy()
            for c in range(4):
                frame.grid_columnconfigure(c, weight=0, uniform="")
        except Exception:
            pass
        count = len(self.reward_exclude_paths)
        if not count:
            empty = tk.Label(
                frame, text="还没有排除的干员\n点上方「导入图片」或「截屏添加」",
                bg=CARD_ALT, fg=MUTED, font=self.f_tiny, justify="center",
            )
            empty.grid(row=0, column=0, columnspan=3, sticky="ew", pady=self.px(20))
            self.reward_exclude_empty_label = empty
            return
        cols = 3
        for c in range(cols):
            frame.grid_columnconfigure(c, weight=1, uniform="reward_exclude")
        for pos, i in enumerate(range(count)):
            p = self.reward_exclude_paths[i]
            photo = self._make_thumb(p) if p.exists() else None
            if photo is not None:
                self._thumbnails.append(photo)
            enabled = self._is_reward_exclude_enabled(i)
            row, col = divmod(pos, cols)
            card = tk.Frame(
                frame, bg=CARD_ALT,
                highlightthickness=max(1, self.px(2 if enabled else 1)),
                highlightbackground=WARN if enabled else BORDER,
            )
            card.grid(row=row, column=col, sticky="nsew", padx=self.px(3), pady=self.px(3))
            card.grid_columnconfigure(0, weight=1)
            if photo is not None:
                thumb = tk.Label(card, image=photo, bg=CARD_ALT, bd=0, cursor="hand2")
                thumb.grid(row=0, column=0, padx=self.px(4), pady=(self.px(4), self.px(2)))
            else:
                thumb = tk.Label(card, text="无缩略图", bg=CARD_ALT, fg=MUTED,
                                 font=self.f_tiny, cursor="hand2")
                thumb.grid(row=0, column=0, padx=self.px(4), pady=(self.px(18), self.px(16)))
            name = self._reward_exclude_name(i)
            label_text = ("✕ 排除 " if enabled else "○ 已停用 ") + name
            lbl = tk.Label(card, text=label_text, bg=CARD_ALT,
                           fg=WARN if enabled else MUTED, font=self.f_small,wraplength=self.px(150),
                           anchor="center", justify="center", cursor="hand2", padx=self.px(2))
            lbl.grid(row=1, column=0, sticky="ew", padx=self.px(3))
            for widget in (card, thumb, lbl):
                widget.bind("<Button-1>", lambda _e, idx=i: self._toggle_reward_exclude_at(idx))
                widget.bind("<Button-3>", lambda e, idx=i: self._show_reward_exclude_menu(idx, e))
            self._reward_exclude_cards[i] = {"card": card, "thumb": thumb, "name": lbl}
        enabled_count = sum(1 for i in range(count) if self._is_reward_exclude_enabled(i))
        summary = tk.Label(
            frame, text=f"已启用排除 {enabled_count}/{count} · 点卡片启用或停用，右键可改名或移除",
            bg=CARD_ALT, fg=MUTED, font=self.f_tiny, anchor="w", justify="left",
            wraplength=self.px(270 * self._ui_font_scale),
        )
        summary.grid(row=(count - 1) // cols + 1, column=0, columnspan=cols,
                     sticky="w", padx=self.px(4), pady=(self.px(1), self.px(4)))

    def _is_reward_exclude_enabled(self, index: int) -> bool:
        if index < 0 or index >= len(self.reward_exclude_paths):
            return False
        return (bool(self.reward_exclude_enabled[index])
                if index < len(self.reward_exclude_enabled) else True)

    def _reward_exclude_name(self, index: int) -> str:
        alias = (str(self.reward_exclude_names[index]).strip()
                 if index < len(self.reward_exclude_names) else "")
        return alias or self.reward_exclude_paths[index].stem

    def _refresh_coin_template_tree(self) -> None:
        """金币模板区：自定义会完全替换内置；没有自定义就显示内置数量说明。"""
        frame = self.coin_template_list_frame
        self._coin_template_cards = {}
        try:
            for child in frame.winfo_children():
                child.destroy()
            for c in range(4):
                frame.grid_columnconfigure(c, weight=0, uniform="")
        except Exception:
            pass
        count = len(self.coin_custom_paths)
        if not count:
            builtin_count = len(builtin_coin_template_paths())
            text = (f"当前使用内置金币模板（{builtin_count}张）\n"
                    "若换了分辨率/窗口大小后认不到金币：点上方「截屏添加」，"
                    "框住装备槽里的盟约之币；建议隔几帧再加一张作备用。")
            empty = tk.Label(
                frame, text=text, bg=CARD_ALT, fg=MUTED,
                font=self.f_tiny, justify="center", wraplength=self.px(270 * self._ui_font_scale),
            )
            empty.grid(row=0, column=0, columnspan=3, sticky="ew", pady=self.px(16))
            self.coin_template_empty_label = empty
            self.btn_coin_builtin.configure(state="disabled")
            return
        cols = 3
        for c in range(cols):
            frame.grid_columnconfigure(c, weight=1, uniform="coin_templates")
        for i, p in enumerate(self.coin_custom_paths):
            photo = self._make_thumb(p) if p.exists() else None
            if photo is not None:
                self._thumbnails.append(photo)
            row, col = divmod(i, cols)
            card = tk.Frame(frame, bg=CARD_ALT,
                            highlightthickness=max(1, self.px(2)),
                            highlightbackground=ACCENT)
            card.grid(row=row, column=col, sticky="nsew", padx=self.px(3), pady=self.px(3))
            card.grid_columnconfigure(0, weight=1)
            if photo is not None:
                thumb = tk.Label(card, image=photo, bg=CARD_ALT, bd=0)
                thumb.grid(row=0, column=0, padx=self.px(4), pady=(self.px(4), self.px(2)))
            else:
                thumb = tk.Label(card, text="无缩略图", bg=CARD_ALT, fg=MUTED, font=self.f_tiny)
                thumb.grid(row=0, column=0, padx=self.px(4), pady=(self.px(18), self.px(16)))
            lbl = tk.Label(card, text=f"自定义 {i + 1}", bg=CARD_ALT, fg=ACCENT,
                           font=self.f_small, anchor="center", justify="center", padx=self.px(2))
            lbl.grid(row=1, column=0, sticky="ew", padx=self.px(3))
            for widget in (card, thumb, lbl):
                widget.bind("<Button-3>", lambda e, idx=i: self._show_coin_template_menu(idx, e))
            self._coin_template_cards[i] = {"card": card, "thumb": thumb, "name": lbl}
        summary = tk.Label(
            frame, text=f"自定义 {count} 张（已替换内置，不再用内置）· 右键可移除；点上方「恢复内置」",
            bg=CARD_ALT, fg=MUTED, font=self.f_tiny, anchor="w", justify="left",
            wraplength=self.px(270 * self._ui_font_scale),
        )
        summary.grid(row=(count - 1) // cols + 1, column=0, columnspan=cols,
                     sticky="w", padx=self.px(4), pady=(self.px(1), self.px(4)))
        self.btn_coin_builtin.configure(state="normal")

    def _is_template_enabled(self, index: int) -> bool:
        """模板默认启用；旧配置的 template_enabled 为空时也全部视为启用。"""
        if index < 0 or index >= len(self.template_paths):
            return False
        return bool(self.template_enabled[index]) if index < len(self.template_enabled) else True

    def _template_kind_at(self, index: int) -> str:
        if 0 <= index < len(self.template_kind):
            return "equipment" if self.template_kind[index] == "equipment" else "operator"
        return "operator"

    def _template_name_full(self, index: int) -> str:
        alias = ""
        if index < len(self.template_names):
            alias = str(self.template_names[index]).strip()
        if alias:
            return alias
        return self.template_paths[index].stem

    def _toggle_template_at(self, idx: int) -> None:
        """点击整张模板卡片：切换该模板的启用状态（模板文件保留）。"""
        if self._is_busy_ui():
            return
        if not (0 <= idx < len(self.template_paths)):
            return
        if len(self.template_enabled) < len(self.template_paths):
            self.template_enabled += [True] * (len(self.template_paths) - len(self.template_enabled))
        self.template_enabled[idx] = not self.template_enabled[idx]
        enabled = bool(self.template_enabled[idx])
        self._refresh_template_tree()
        action = "已勾选（启用）" if enabled else "已取消勾选（停用）"
        self._log(f"{action}识别图像：{self.template_paths[idx].name}")
        self._save_config_silent()

    def _rename_template(self, idx: int) -> None:
        if self._is_busy_ui():
            return
        if not (0 <= idx < len(self.template_paths)):
            return
        current = self.template_names[idx] if idx < len(self.template_names) else ""
        new_name = simpledialog.askstring(
            "重命名模板",
            f"给「{self.template_paths[idx].stem}」起一个方便看的名（留空恢复用原文件名）：",
            initialvalue=current, parent=self.root,
        )
        if new_name is None:
            return
        new_name = " ".join(str(new_name).split())
        if len(self.template_names) < len(self.template_paths):
            self.template_names += [""] * (len(self.template_paths) - len(self.template_names))
        self.template_names[idx] = new_name
        self._refresh_template_tree()
        shown = new_name or self.template_paths[idx].stem
        self._log(f"识别图像已重命名：{shown}")
        self._save_config_silent()

    def _ensure_template_lists(self) -> None:
        n = len(self.template_paths)
        while len(self.template_enabled) < n:
            self.template_enabled.append(True)
        while len(self.template_names) < n:
            self.template_names.append("")
        while len(self.template_kind) < n:
            self.template_kind.append("operator")
        while len(self.template_bodies) < n:
            self.template_bodies.append("")
        while len(self.template_auto_sell) < n:
            self.template_auto_sell.append(False)
        while len(self.template_elite_sell) < n:
            self.template_elite_sell.append(False)
        while len(self.template_use_coins) < n:
            self.template_use_coins.append(False)
        while len(self.template_roles)<n:
            self.template_roles.append("none")
        while len(self.template_min_funds) < n:
            self.template_min_funds.append(0)

    def _is_template_auto_sell(self, index: int) -> bool:
        return bool(self.template_auto_sell[index]) if index < len(self.template_auto_sell) else False

    def _is_template_elite_sell(self, index: int) -> bool:
        return (bool(self.template_elite_sell[index])
                if index < len(self.template_elite_sell) else False)

    def _coins_inactive(self, index: int) -> bool:
        return self.fund_cycle and (index>=len(self.template_roles) or self.template_roles[index]!='economy')

    def _is_template_use_coins(self, index: int) -> bool:
        return bool(self.template_use_coins[index]) if index < len(self.template_use_coins) else False

    def _template_min_fund(self, index: int) -> int:
        return max(0, int(self.template_min_funds[index])) if index < len(self.template_min_funds) else 0

    def _template_body_path(self, index: int) -> str:
        return str(self.template_bodies[index]).strip() if index < len(self.template_bodies) else ""

    def _set_template_body(self, idx: int, path: Path, *, copy: bool = True) -> None:
        """给某张识别模板指定“干员本体”图片（用于在备战区里找到它）。"""
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        if self._template_kind_at(idx) != "operator":
            return
        try:
            import shop_import
            unverified = shop_import.check_body(self.template_paths[idx], path)
            if unverified and not messagebox.askokcancel(
                    "核对本体外观", f"此图片没有可核验的 PRTS 标识。请确认它是「{unverified}」的本体后再绑定。",
                    default='cancel', parent=self.root):
                return
            dest = self._copy_template_into_dir(Path(path)) if copy else Path(path)
            core.load_body_template(dest)   # 验证图片可读、SIFT 特征足够
        except Exception as exc:
            messagebox.showwarning(
                "无法使用干员本体模板",
                f"{Path(path).name}：\n{exc}\n\n请在备战区截取干员本体（头像/上半身），不要带等级数字或金币等会变化的东西。",
                parent=self.root,
            )
            return
        self._ensure_template_lists()
        self.template_bodies[idx] = str(dest.resolve())
        self._refresh_template_tree()
        shown = self._template_name_full(idx)
        self._log(f"已设置「{shown}」的干员本体模板：{Path(dest).name}")
        self._save_config_silent()

    def _fund_roster(self):
        if self._is_busy_ui() or self._bench_editing or self._capture_overlay is not None:
            return
        self._cancel_countdown(quiet=True)
        self._bench_editing=True
        try:
            import fund_picker
            self._ensure_template_lists()
            dialog=fund_picker.FundPicker(self)
            self.root.wait_window(dialog)
            if dialog.result is None or self._closing:
                return
            self.fund_cycle,self.fund_low,self.fund_high,self.template_roles=dialog.result
            self.fund_button.configure(text="资金切换 ✓" if self.fund_cycle else "资金切换")
            self._refresh_template_tree()
            if not self._save_config_silent():
                messagebox.showwarning("资金切换","设置未保存，请检查其他配置或目录权限。",parent=self.root)
            self._log(f"资金切换已开启，低于 {self.fund_low} 买经济，高于 {self.fund_high} 买叠层。" if self.fund_cycle else "已关闭资金切换。")
        finally:
            self._bench_editing=False

    def _stack_roster(self):
        if self._is_busy_ui() or self._bench_editing or self._capture_overlay is not None:
            return
        self._cancel_countdown(quiet=True)
        self._bench_editing=True
        try:
            import stack_picker
            stack_cards.preload()
            dialog=stack_picker.StackPicker(self)
            self.root.wait_window(dialog)
            if dialog.result is not None and not self._closing:
                stack_cards.apply(self,*dialog.result)
        except Exception as exc:
            if not self._closing:
                messagebox.showwarning("叠层干员",str(exc),parent=self.root)
        finally:
            self._bench_editing=False

    def _scan_shop(self):
        if self._is_busy_ui() or self._bench_editing or self._capture_overlay is not None:
            return
        self._cancel_countdown(quiet=True)
        self._bench_editing = True
        self.root.withdraw()
        self.root.after(450, self._read_shop)

    def _read_shop(self):
        import model_picker, shop_import
        try:
            try:
                title = self.var_target.get().strip()
                view = self._view_backend()
                if not title or not view.is_foreground(title):
                    raise ValueError("请将游戏放在助手下方，确保商店已打开且没有其他遮挡。")
                x,y,w,h = core.parse_region_text(self.var_region.get().strip())
                origin, size = view.client_origin(title), view.client_size(title)
                if not origin or not size or abs(size[0]/max(1,size[1])-16/9) > .025:
                    raise ValueError("请使用可见的 16:9 游戏客户区重新识别商店。")
                if self.var_relative.get():
                    x,y = origin[0]+x,origin[1]+y
                if not (origin[0]<=x<x+w<=origin[0]+size[0] and origin[1]<=y<y+h<=origin[1]+size[1]):
                    raise ValueError("商店框超出游戏窗口，请重新标定。")
                rgb = view.grab((x,y,w,h))
                if (rgb is None or rgb.shape[:2] != (h,w) or not view.is_foreground(title)
                        or view.client_origin(title) != origin or view.client_size(title) != size):
                    raise ValueError("截图不完整或窗口已变化，请重新识别商店。")
            finally:
                self._restore_after_capture()
            if not self._closing:
                selection = model_picker.inspect_shop(self.root,rgb,client_width=size[0],mode=self.game_ui_mode.get())
                if selection:
                    shop_import.install(self,*selection)
        except Exception as exc:
            if not self._closing:
                self.ui.error("商店识别失败",str(exc))
        finally:
            self._bench_editing = False

    def _bind_model(self, idx, hint=""):
        import model_picker, prts_catalog
        if self._is_busy_ui() or self._closing or self._bench_editing or not 0 <= idx < len(self.template_paths):
            return
        self._cancel_countdown(quiet=True)
        self._bench_editing = True
        try:
            current=self._template_body_path(idx)
            previous=prts_catalog.model_index(current) if current and Path(current).is_file() else None
            dialog=model_picker.Picker(self.root,self.template_paths[idx],hint or self._template_name_full(idx),previous)
            self.root.wait_window(dialog)
            if dialog.result is None or self._closing:
                return
            i=dialog.result
            path=prts_catalog.export_body(i,self.templates_dir)
            self._set_template_body(idx,path,copy=False)
            if Path(self._template_body_path(idx))==path.resolve():
                entry=prts_catalog.entries()[i]
                if not self.template_names[idx] or (previous is not None and self.template_names[idx]==prts_catalog.entries()[previous]['name']):
                    self.template_names[idx]=entry['name']
                self._log(f"PRTS 本体已绑定：{entry['name']} · {entry['skin']}，三姿态复核。")
                self._refresh_template_tree()
                self._save_config_silent()
        except Exception as exc:
            if not self._closing:
                messagebox.showwarning("图鉴绑定失败",str(exc),parent=self.root)
        finally:
            self._bench_editing=False

    def _capture_body_template(self, idx: int) -> None:
        if self._is_busy_ui() or self._capture_overlay is not None:
            return
        if not (0 <= idx < len(self.template_paths)):
            return
        self._begin_capture(idx)

    def _choose_body_template(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title=f"选择「{self._template_name_full(idx)}」的干员本体图片",
            initialdir=str(self.templates_dir if self.templates_dir.exists() else self.base_dir),
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if path:
            self._set_template_body(idx, Path(path), copy=True)

    def _clear_template_body(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        self._ensure_template_lists()
        self.template_bodies[idx] = ""
        if self.template_auto_sell[idx]:
            self.template_auto_sell[idx] = False
        if self._is_template_elite_sell(idx):
            self.template_elite_sell[idx] = False
        if idx < len(self.template_use_coins):
            self.template_use_coins[idx] = False
        self._refresh_template_tree()
        self._log(f"已清除「{self._template_name_full(idx)}」的干员本体模板，并关闭买后立即卖 / 精锐后再卖 / 用金币。")
        self._save_config_silent()

    def _set_template_auto_sell(self, idx: int, enabled: bool) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        self._ensure_template_lists()
        if self._template_kind_at(idx) != "operator":
            messagebox.showinfo(
                "这是装备图像识别模板",
                "「买后立即卖」只用于干员图像识别；装备模板不参与卖干员。",
                parent=self.root,
            )
            return
        if enabled and self._is_template_elite_sell(idx):
            messagebox.showinfo(
                "先关闭精锐后再卖",
                "同一张模板不能同时开启「买后立即卖」和「精锐后再卖」。\n\n"
                "请在「设置」中关闭「精锐后再卖」，再开启「买后立即卖」。",
                parent=self.root,
            )
            return
        if enabled and not self._template_body_path(idx):
            messagebox.showinfo(
                "先设置干员本体模板",
                "这张模板还没有「干员本体」图片。\n\n请先点干员旁的「设置」→「选择 PRTS 正面模型…」或「截屏设置本体模板…」"
                "（在备战区里框住这个干员的角色本体，不要带等级数字或金币），"
                "然后再开启「买后立即卖」。",
                parent=self.root,
            )
            return
        self.template_auto_sell[idx] = bool(enabled)
        if not enabled and idx < len(self.template_use_coins):
            self.template_use_coins[idx] = False
        self._refresh_template_tree()
        self._log(("已开启" if enabled else "已关闭") + f"「{self._template_name_full(idx)}」的买后立即卖。")
        self._save_config_silent()

    def _set_template_elite_sell(self, idx: int, enabled: bool) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        self._ensure_template_lists()
        if self._template_kind_at(idx) != "operator":
            messagebox.showinfo(
                "这是装备图像识别模板",
                "「精锐后再卖」只用于干员图像识别；装备模板不参与卖干员。",
                parent=self.root,
            )
            return
        if enabled and self._is_template_auto_sell(idx):
            messagebox.showinfo(
                "先关闭买后立即卖",
                "同一张模板不能同时开启「买后立即卖」和「精锐后再卖」。\n\n"
                "请在「设置」中关闭「买后立即卖」（金币选项也会一起关闭），再开启「精锐后再卖」。",
                parent=self.root,
            )
            return
        if enabled and not self._template_body_path(idx):
            messagebox.showinfo(
                "先设置干员本体模板",
                "这张模板还没有「干员本体」图片。\n\n"
                "请先点干员旁的「设置」→「选择 PRTS 正面模型…」或「截屏设置本体模板…」或「选择本体图片…」，"
                "再开启「精锐后再卖」。",
                parent=self.root,
            )
            return
        self.template_elite_sell[idx] = bool(enabled)
        if not enabled and idx < len(self.template_use_coins):
            self.template_use_coins[idx] = False
        self._refresh_template_tree()
        self._log(("已开启" if enabled else "已关闭") + f"「{self._template_name_full(idx)}」的精锐后再卖。")
        if enabled:
            self._log("提示：精锐后再卖需要「自动处理精锐晋升奖励」开启；买第一、二张先不卖，领完精锐奖励后卖精锐。")
        self._save_config_silent()

    def _set_template_use_coins(self, idx: int, enabled: bool) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        self._ensure_template_lists()
        if self._template_kind_at(idx) != "operator":
            messagebox.showinfo(
                "这是装备图像识别模板",
                "「买后自动用金币」只用于干员图像识别；装备模板不会执行卖牌或用金币。",
                parent=self.root,
            )
            return
        if enabled and not (self._is_template_auto_sell(idx) or self._is_template_elite_sell(idx)):
            messagebox.showinfo(
                "先开启卖干员策略",
                "自动用金币会接在卖干员流程里：\n"
                "·「买后立即卖」：买下干员 → 用金币 → 卖干员。\n"
                "·「精锐后再卖」：买满三张合成精锐、领完精锐奖励 → 用金币 → 卖精锐。\n\n"
                "请先给这张模板设置本体模板并开启其中一种卖法，再开启「买后自动用金币」。",
                parent=self.root,
            )
            return
        self.template_use_coins[idx] = bool(enabled)
        self._refresh_template_tree()
        self._log(("已开启" if enabled else "已关闭") + f"「{self._template_name_full(idx)}」的买后自动用金币。")
        if enabled and self.var_coin_region.get().strip() == "":
            self._log("提醒：还没有标定「装备槽区域」，标定后才能真正使用金币。")
        self._save_config_silent()

    def _set_template_min_fund(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.template_paths)):
            return
        self._ensure_template_lists()
        current = self._template_min_fund(idx)
        raw = simpledialog.askstring(
            "最低资金条件",
            f"「{self._template_name_full(idx)}」要求当前资金至少多少才买？\n"
            "填 0 或留空 = 不限制（始终可买）；例如填 20 = 资金 ≥20 才抓。",
            initialvalue=str(current), parent=self.root,
        )
        if raw is None:
            return
        text = str(raw).strip()
        if text == "":
            new_value = 0
        else:
            try:
                new_value = int(text)
            except ValueError:
                messagebox.showwarning("最低资金条件", "请输入整数，例如 0、15、20。", parent=self.root)
                return
            if new_value < 0:
                messagebox.showwarning("最低资金条件", "最低资金不能小于 0。", parent=self.root)
                return
        self.template_min_funds[idx] = new_value
        self._refresh_template_tree()
        if new_value == 0:
            self._log(f"「{self._template_name_full(idx)}」已取消最低资金限制。")
        else:
            self._log(f"「{self._template_name_full(idx)}」最低资金已设为 ≥{new_value}。")
            if self.var_money_region.get().strip() == "":
                self._log("提醒：还没有标定「资金数字区域」，设置最低资金后需要先标定才能运行。")
        self._save_config_silent()

    def _show_template_menu(self, idx: int, event) -> None:
        """右键菜单：改名 / 本体模板 / 卖牌策略（立即卖或精锐后再卖）/ 用金币 / 移除。"""
        if self._is_busy_ui():
            return
        if not (0 <= idx < len(self.template_paths)):
            return
        is_equipment = self._template_kind_at(idx) == "equipment"
        auto_sell = (not is_equipment) and self._is_template_auto_sell(idx)
        elite_sell = (not is_equipment) and self._is_template_elite_sell(idx)
        use_coins = (not is_equipment) and self._is_template_use_coins(idx)
        min_fund = self._template_min_fund(idx)
        has_body = bool(self._template_body_path(idx))
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="重命名…", command=lambda: self._rename_template(idx))
        menu.add_separator()
        if is_equipment:
            menu.add_command(
                label=(f"修改最低资金（当前 ≥{min_fund}）…" if min_fund > 0
                       else "设置最低资金（默认不限制）…"),
                command=lambda: self._set_template_min_fund(idx),
            )
        else:
            menu.add_command(label="资金切换和干员分组…",command=self._fund_roster)
            menu.add_command(label="选择 PRTS 正面模型…", command=lambda: self._bind_model(idx))
            menu.add_command(label="截屏设置本体模板…", command=lambda: self._capture_body_template(idx))
            menu.add_command(label="选择本体图片…", command=lambda: self._choose_body_template(idx))
            if has_body:
                menu.add_command(label="清除本体模板", command=lambda: self._clear_template_body(idx))
            menu.add_command(
                label="关闭买后立即卖" if auto_sell else "开启买后立即卖",
                command=lambda: self._set_template_auto_sell(idx, not auto_sell),
            )
            menu.add_command(
                label="关闭精锐后再卖（买满3张）" if elite_sell else "开启精锐后再卖（买满3张）",
                command=lambda: self._set_template_elite_sell(idx, not elite_sell),
            )
            if self._coins_inactive(idx):
                menu.add_command(label="资金切换中仅经济组可用金币",state="disabled")
            else:
                menu.add_command(
                    label="关闭买后自动用金币" if use_coins else "开启买后自动用金币（盟约之币）",
                    command=lambda: self._set_template_use_coins(idx, not use_coins),
                )
            menu.add_command(
                label=(f"修改最低资金（当前 ≥{min_fund}）…" if min_fund > 0
                       else "设置最低资金（默认不限制）…"),
                command=lambda: self._set_template_min_fund(idx),
            )
        menu.add_separator()
        menu.add_command(label="移除这张模板", command=lambda: self._remove_template_at(idx))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _remove_template_at(self, idx: int) -> None:
        if self._is_busy_ui():
            return
        if not (0 <= idx < len(self.template_paths)):
            return
        removed = self.template_paths.pop(idx)
        if idx < len(self.template_enabled):
            self.template_enabled.pop(idx)
        if idx < len(self.template_names):
            self.template_names.pop(idx)
        if idx < len(self.template_kind):
            self.template_kind.pop(idx)
        if idx < len(self.template_bodies):
            self.template_bodies.pop(idx)
        if idx < len(self.template_auto_sell):
            self.template_auto_sell.pop(idx)
        if idx < len(self.template_elite_sell):
            self.template_elite_sell.pop(idx)
        if idx < len(self.template_use_coins):
            self.template_use_coins.pop(idx)
        if idx < len(self.template_roles):
            self.template_roles.pop(idx)
        if idx < len(self.template_min_funds):
            self.template_min_funds.pop(idx)
        self._refresh_template_tree()
        self._log(f"已移除识别图像：{removed.name}（剩余 {len(self.template_paths)} 张）")
        self._save_config_silent()

    def _copy_template_into_dir(self, src: Path) -> Path:
        src = src.resolve()
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        try:
            if src.parent.resolve() == self.templates_dir.resolve():
                return src
        except OSError:
            pass
        dest = self.templates_dir / src.name
        i = 2
        while dest.exists():
            try:
                if dest.resolve() == src:
                    return dest
            except OSError:
                pass
            dest = self.templates_dir / f"{src.stem}_{i}{src.suffix}"
            i += 1
        shutil.copy2(src, dest)
        return dest

    def _add_template_paths(self, paths: list[Path], *, copy: bool = True,
                            kind: str = "operator", hint: str = "") -> int:
        kind = "equipment" if kind == "equipment" else "operator"
        added = 0
        for src in paths:
            try:
                src = Path(src)
                core.load_template(src)  # 校验通过后再写入模板目录
                dest = self._copy_template_into_dir(src) if copy else src
                rp = dest.resolve()
                if rp not in [p.resolve() for p in self.template_paths]:
                    self.template_paths.append(rp)
                    self.template_enabled.append(True)   # 新加入的模板默认参与识别
                    self.template_names.append("")
                    self.template_kind.append(kind)
                    self.template_bodies.append("")
                    self.template_auto_sell.append(False)
                    self.template_elite_sell.append(False)
                    self.template_use_coins.append(False)
                    self.template_min_funds.append(0)
                    self.template_roles.append("none")
                    added += 1
            except Exception as exc:
                messagebox.showwarning("无法添加识别图像", f"{Path(src).name}：\n{exc}", parent=self.root)
        if added:
            self._refresh_template_tree()
            kind_label = "装备图像识别" if kind == "equipment" else "干员图像识别"
            self._log(f"已添加 {added} 张{kind_label}图像（共 {len(self.template_paths)} 张）")
            self._save_config_silent()
            if kind == "operator":
                if added == 1:
                    idx = len(self.template_paths)-1
                    self.root.after_idle(lambda: self._bind_model(idx,hint))
                else:
                    self._log("批量导入的卡片可右键选择 PRTS 正面模型。")
        return added

    def _add_templates_via_dialog(self, kind: str = "operator") -> None:
        if self._is_busy_ui():
            return
        kind = "equipment" if kind == "equipment" else "operator"
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="添加装备图像识别" if kind == "equipment" else "添加干员图像识别",
            initialdir=str(self.templates_dir if self.templates_dir.exists() else self.base_dir),
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if not paths:
            return
        self._add_template_paths([Path(p) for p in paths], copy=True, kind=kind)

    # ------------------------------------------------------------------
    # 领奖排除名单：独立的干员模板列表，不改买牌模板
    # ------------------------------------------------------------------
    def _add_reward_exclude_paths(self, paths: list[Path], *, copy: bool = True) -> int:
        added = 0
        for src in paths:
            try:
                src = Path(src)
                core.load_template(src)  # 校验通过后再写入模板目录
                dest = self._copy_template_into_dir(src) if copy else src
                rp = dest.resolve()
                if rp not in [p.resolve() for p in self.reward_exclude_paths]:
                    self.reward_exclude_paths.append(rp)
                    self.reward_exclude_enabled.append(True)
                    self.reward_exclude_names.append("")
                    added += 1
            except Exception as exc:
                messagebox.showwarning(
                    "无法添加领奖排除干员",
                    f"{Path(src).name}：\n{exc}\n\n请截取干员卡片的头像/名字区域，不要带会变化的数字或高亮背景。",
                    parent=self.root,
                )
        if added:
            self._refresh_template_tree()
            self._log(f"已添加 {added} 张领奖排除干员模板（共 {len(self.reward_exclude_paths)} 张）")
            self._save_config_silent()
        return added

    def _add_reward_exclude_via_dialog(self) -> None:
        if self._is_busy_ui():
            return
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="添加领奖时排除的干员模板",
            initialdir=str(self.templates_dir if self.templates_dir.exists() else self.base_dir),
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if paths:
            self._add_reward_exclude_paths([Path(p) for p in paths], copy=True)

    def _toggle_reward_exclude_at(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.reward_exclude_paths)):
            return
        while len(self.reward_exclude_enabled) < len(self.reward_exclude_paths):
            self.reward_exclude_enabled.append(True)
        self.reward_exclude_enabled[idx] = not self.reward_exclude_enabled[idx]
        enabled = self._is_reward_exclude_enabled(idx)
        self._refresh_template_tree()
        self._log(("已启用领奖排除" if enabled else "已停用领奖排除")
                  + f"：{self._reward_exclude_name(idx)}")
        self._save_config_silent()

    def _rename_reward_exclude(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.reward_exclude_paths)):
            return
        current = self.reward_exclude_names[idx] if idx < len(self.reward_exclude_names) else ""
        new_name = simpledialog.askstring(
            "重命名排除干员",
            f"给要排除的「{self.reward_exclude_paths[idx].stem}」起个方便看的名（留空恢复文件名）：",
            initialvalue=current, parent=self.root,
        )
        if new_name is None:
            return
        while len(self.reward_exclude_names) < len(self.reward_exclude_paths):
            self.reward_exclude_names.append("")
        self.reward_exclude_names[idx] = " ".join(str(new_name).split())
        self._refresh_template_tree()
        self._save_config_silent()

    def _remove_reward_exclude_at(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.reward_exclude_paths)):
            return
        removed = self.reward_exclude_paths.pop(idx)
        if idx < len(self.reward_exclude_enabled):
            self.reward_exclude_enabled.pop(idx)
        if idx < len(self.reward_exclude_names):
            self.reward_exclude_names.pop(idx)
        self._refresh_template_tree()
        self._log(f"已移除领奖排除干员：{removed.name}（剩余 {len(self.reward_exclude_paths)} 张）")
        self._save_config_silent()

    def _show_reward_exclude_menu(self, idx: int, event) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.reward_exclude_paths)):
            return
        enabled = self._is_reward_exclude_enabled(idx)
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="重命名…", command=lambda: self._rename_reward_exclude(idx))
        menu.add_command(label="停用这项排除" if enabled else "启用这项排除",
                         command=lambda: self._toggle_reward_exclude_at(idx))
        menu.add_separator()
        menu.add_command(label="移除这张排除模板", command=lambda: self._remove_reward_exclude_at(idx))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    # ------------------------------------------------------------------
    # 金币识别模板：自定义覆盖内置，内置作为默认兜底
    # ------------------------------------------------------------------
    def _add_coin_template_paths(self, paths: list[Path], *, copy: bool = True) -> int:
        added = 0
        for src in paths:
            try:
                src = Path(src)
                tpl = core.load_template(src)
                if tpl.width < 16 or tpl.height < 16 or tpl.width > 180 or tpl.height > 180:
                    raise ValueError(
                        f"金币模板只有 {tpl.width}×{tpl.height}，尺寸不合适。请只框金币本体（约40~70像素见方，别框整片装备槽）"
                    )
                dest = self._copy_template_into_dir(src) if copy else src
                rp = dest.resolve()
                if rp not in [p.resolve() for p in self.coin_custom_paths]:
                    self.coin_custom_paths.append(rp)
                    added += 1
            except Exception as exc:
                messagebox.showwarning(
                    "无法添加金币模板",
                    f"{Path(src).name}：\n{exc}\n\n请截取当前分辨率/窗口大小下的盟约之币图标本体。",
                    parent=self.root,
                )
        if added:
            self._refresh_template_tree()
            self._log(
                f"已添加 {added} 张自定义金币模板（共 {len(self.coin_custom_paths)} 张）；"
                "此后只用自定义金币模板，不再使用内置模板。"
            )
            self._save_config_silent()
        return added

    def _add_coin_templates_via_dialog(self) -> None:
        if self._is_busy_ui():
            return
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="添加金币模板（盟约之币）",
            initialdir=str(self.templates_dir if self.templates_dir.exists() else self.base_dir),
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if paths:
            self._add_coin_template_paths([Path(p) for p in paths], copy=True)

    def _remove_coin_template_at(self, idx: int) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.coin_custom_paths)):
            return
        removed = self.coin_custom_paths.pop(idx)
        self._refresh_template_tree()
        self._log(f"已移除自定义金币模板：{removed.name}（剩余 {len(self.coin_custom_paths)} 张）")
        self._save_config_silent()

    def _use_builtin_coin_templates(self) -> None:
        if self._is_busy_ui():
            return
        if not self.coin_custom_paths:
            return
        self.coin_custom_paths.clear()
        self._refresh_template_tree()
        self._log(f"已恢复使用内置金币模板（{len(builtin_coin_template_paths())} 张）")
        self._save_config_silent()

    def _show_coin_template_menu(self, idx: int, event) -> None:
        if self._is_busy_ui() or not (0 <= idx < len(self.coin_custom_paths)):
            return
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="移除这张金币模板", command=lambda: self._remove_coin_template_at(idx))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    # ------------------------------------------------------------------
    # 热键
    # ------------------------------------------------------------------
    def _refresh_hotkey_labels(self) -> None:
        s = winapi.normalize_hotkey_text(self.var_hotkey_start.get())
        t = winapi.normalize_hotkey_text(self.var_hotkey_stop.get())
        self.var_hotkey_start_label.set(f"开始 · {s}" if s else "开始 · 未设置")
        self.var_hotkey_stop_label.set(f"停止 · {t}" if t else "停止 · 未设置")

    def _setup_hotkeys(self) -> None:
        # 非法值回退到默认值，避免配置写坏后无法启动
        for var, default in ((self.var_hotkey_start, "F8"), (self.var_hotkey_stop, "F9")):
            try:
                winapi.parse_hotkey(var.get())
            except Exception:
                var.set(default)
        self._refresh_hotkey_labels()
        self._hotkey_monitor = winapi.HotkeyMonitor(self._enqueue_hotkey)
        try:
            self._hotkey_monitor.set_hotkeys(self.var_hotkey_start.get(), self.var_hotkey_stop.get())
        except Exception:
            self.var_hotkey_start.set("F8")
            self.var_hotkey_stop.set("F9")
            self._refresh_hotkey_labels()
            self._hotkey_monitor.set_hotkeys("F8", "F9")
        self._hotkey_monitor.start()

    def _enqueue_hotkey(self, kind: str) -> None:
        # This callback runs off the UI thread. Never invoke Tk from here.
        if kind=="stop":
            engine=self.engine
            if engine is not None:
                engine.request_stop("全局热键停止")
        if kind=="start" and (self.ui.pending or self.ui.warming or not self.ui.ready or
                              self._screen_panel is not None or self._bench_editing or
                              getattr(self,'_video_panel',None) is not None or getattr(self,'_offline_dialog',False) or
                              self._capture_overlay is not None or self._hotkey_capture):
            self.events.put(("blocked_start",None))
            return
        self.events.put(("hotkey", kind))

    def _begin_hotkey_capture(self, which: str) -> None:
        if self._is_busy_ui():
            return
        if self._hotkey_capture is not None:
            return
        self._hotkey_capture = which
        if which == "start":
            self.var_hotkey_start_label.set("请按下新按键…")
        else:
            self.var_hotkey_stop_label.set("请按下新按键…")
        self._set_tip("正在设置热键：请按下新按键（支持组合键）；Esc 取消")
        if self._hotkey_monitor:
            # 录制期间暂停全局热键，避免按到旧热键就把自己启动了
            self._hotkey_monitor.enabled = False

    def _cancel_hotkey_capture(self) -> None:
        self._hotkey_capture = None
        self._set_tip("")
        if self._hotkey_monitor:
            self._hotkey_monitor.enabled = True
        self._refresh_hotkey_labels()

    def _handle_hotkey_capture_key(self, event) -> bool:
        which = self._hotkey_capture
        if which is None:
            return False
        if event.keysym == "Escape":
            self._log("已取消设置热键。")
            self._cancel_hotkey_capture()
            return True
        vk = int(getattr(event, "keycode", 0) or 0)
        mod_vks = set(winapi._MOD_VKS["ctrl"] + winapi._MOD_VKS["alt"] +
                      winapi._MOD_VKS["shift"] + winapi._MOD_VKS["win"])
        if vk in mod_vks or vk == 0:
            return True  # 只按了修饰键，继续等主键
        mods = winapi.current_modifiers()
        try:
            text = winapi.hotkey_from_vk(vk, mods)
            winapi.parse_hotkey(text)  # 再确认一次可以解析
        except Exception as exc:
            messagebox.showwarning("热键无效", str(exc), parent=self.root)
            return True
        start=text if which=="start" else self.var_hotkey_start.get()
        stop=text if which=="stop" else self.var_hotkey_stop.get()
        try:
            if winapi.parse_hotkey(start)==winapi.parse_hotkey(stop):
                raise ValueError("开始和停止必须使用不同的快捷键。")
            if self._hotkey_monitor:
                self._hotkey_monitor.set_hotkeys(start,stop)
        except Exception as exc:
            self._cancel_hotkey_capture()
            self.ui.error("热键无效",str(exc))
            return True
        self.var_hotkey_start.set(start)
        self.var_hotkey_stop.set(stop)
        self._hotkey_capture = None
        if self._hotkey_monitor:
            self._hotkey_monitor.enabled = True
        self._refresh_hotkey_labels()
        self._set_tip("")
        self._log(f"{'开始' if which == 'start' else '停止'}热键已设置为 {text}。")
        self._save_config_silent()
        return True

    # ------------------------------------------------------------------
    # 用户输入：选窗口、坐标、区域
    # ------------------------------------------------------------------
    def _is_busy_ui(self) -> bool:
        return ((self.engine is not None and self.engine.is_alive())
                or getattr(self, '_video_panel', None) is not None)

    def _get_origin_or_zero(self, *, warn_missing: bool = True) -> Optional[tuple[int, int]]:
        if not self.var_relative.get():
            return (0, 0)
        title = self.var_target.get().strip()
        origin = winapi.get_client_origin(title) if title else None
        if origin is None and warn_missing:
            messagebox.showwarning(
                "找不到目标窗口",
                f"找不到标题包含「{title}」的可见窗口。\n\n"
                "请先打开游戏窗口，或者在「目标窗口」里填写正确的窗口标题。",
                parent=self.root,
            )
        return origin

    def _show_window_menu(self,anchor=None) -> None:
        if self._is_busy_ui():
            return
        titles = [t for t in winapi.window_titles()
                  if t != self.root.title()
                  and not t.startswith("自动连点 · 图像识别")
                  and not t.startswith(core.APP_NAME)]
        menu = tk.Menu(self.root, tearoff=0)
        if not titles:
            menu.add_command(label="（没有找到可见窗口）", state="disabled")
        else:
            for title in titles:
                label = title
                menu.add_command(label=label, command=lambda t=title: self._set_target_window(t))
        try:
            button=anchor or self.btn_choose_window
            x = button.winfo_rootx()
            y = button.winfo_rooty() + button.winfo_height()
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()

    def _set_target_window(self, title: str) -> None:
        self.var_target.set(title)
        self._log(f"目标窗口已设为：{title}")
        self._save_config_silent()

    def _on_toggle_relative(self) -> None:
        """在“屏幕坐标”和“窗口相对坐标”间切换时，保持实际物理位置不变。"""
        if self._is_busy_ui():
            self.var_relative.set(not self.var_relative.get())
            return
        new_relative = bool(self.var_relative.get())
        origin = winapi.get_client_origin(self.var_target.get().strip())
        if origin is None:
            messagebox.showwarning(
                "找不到目标窗口",
                f"找不到标题包含「{self.var_target.get().strip()}」的可见窗口，无法换算坐标。\n"
                "请先打开游戏窗口，或直接从下拉里选择窗口标题。",
                parent=self.root,
            )
            self.var_relative.set(not new_relative)
            return
        ox, oy = origin
        old_size = self.refresh_box_size
        new_size = old_size
        changes = []
        try:
            view = None
            if self.calibration_size:
                view = viewport.Scaled(self.backend,self.var_target.get().strip(),tuple(self.calibration_size))
                if view.origin != origin:
                    raise ValueError("坐标换算时窗口已移动，请重试。")

            def point(x,y):
                if new_relative:
                    if view:
                        x,y = view.logical(x,y)
                    return x-ox,y-oy
                return view.physical(x+ox,y+oy) if view else (x+ox,y+oy)

            def rectangle(x,y,w,h):
                left,top = point(x,y)
                right,bottom = point(x+w,y+h)
                if right<=left or bottom<=top:
                    raise ValueError("换算后的区域太小，请先校正五区。")
                return left,top,right-left,bottom-top

            x = self._parse_optional_int(self.var_click_x.get(), "连点位置 X")
            y = self._parse_optional_int(self.var_click_y.get(), "连点位置 Y")
            if x is not None and y is not None:
                if old_size and view:
                    w,h = old_size
                    new_size = list(rectangle(x-w//2,y-h//2,w,h)[2:])
                if not view:
                    px,py = point(x,y)
                elif new_relative:
                    px,py = viewport.map_pixel(x-ox,y-oy,view.actual,view.reference)
                else:
                    u,v = viewport.map_pixel(x,y,view.reference,view.actual)
                    px,py = ox+u,oy+v
                changes.extend(((self.var_click_x,self.var_click_x.get(),str(px)),
                                (self.var_click_y,self.var_click_y.get(),str(py))))
            for field in (self.var_region,self.var_bench_region,self.var_coin_region,self.var_money_region):
                old = field.get()
                if old.strip():
                    mapped = rectangle(*core.parse_region_text(old))
                    changes.append((field,old,core.format_region_text(*mapped)))
        except Exception as exc:
            self.var_relative.set(not new_relative)
            messagebox.showwarning("坐标换算失败", str(exc), parent=self.root)
            return
        # 全部算好后再写回，避免换算中途失败留下只改了一半的坐标
        for field,_,value in changes:
            field.set(value)
        self.refresh_box_size = new_size
        if not self._save_config_silent():
            self.var_relative.set(not new_relative)
            for field,old,_ in changes:
                field.set(old)
            self.refresh_box_size = old_size
            return
        self._log("已切换为" + ("窗口相对坐标（客户区左上角为原点）。" if new_relative else "屏幕坐标。"))

    # ---- 倒计时小工具 ----
    def _set_tip(self, text: str) -> None:
        self.var_tip.set(text)

    def _start_countdown(self, prefix: str, action: str, seconds: int, on_done) -> None:
        self._cancel_countdown(quiet=True)
        self._countdown = {"prefix": prefix, "action": action, "left": int(seconds), "on_done": on_done}
        text = self._countdown_text()
        self._set_tip(text)
        self._log(text)
        self._countdown_job = self.root.after(1000, self._countdown_tick)

    def _countdown_text(self) -> str:
        if not self._countdown:
            return ""
        c = self._countdown
        return f"{c['prefix']} · {c['left']} 秒后{c['action']}"

    def _countdown_tick(self) -> None:
        self._countdown_job = None
        if not self._countdown:
            return
        self._countdown["left"] -= 1
        if self._countdown["left"] <= 0:
            self._log(f"{self._countdown['prefix']}：时间到，{self._countdown['action']}。")
            cb = self._countdown["on_done"]
            self._countdown = None
            self._set_tip("")
            try:
                cb()
            except Exception as exc:
                messagebox.showwarning("操作失败", str(exc), parent=self.root)
            return
        text = self._countdown_text()
        self._set_tip(text)
        self._log(text)
        self._countdown_job = self.root.after(1000, self._countdown_tick)

    def _cancel_countdown(self, quiet: bool = False) -> None:
        if self._countdown_job is not None:
            try:
                self.root.after_cancel(self._countdown_job)
            except Exception:
                pass
            self._countdown_job = None
        if self._countdown is not None:
            self._countdown = None
            self._set_tip("")
            if not quiet:
                self._log("已取消。")

    def _pick_click_point(self) -> None:
        if self._is_busy_ui():
            return
        self._log("开始拾取连点位置：3 秒内把鼠标放到要连点的位置…")
        self._start_countdown("拾取连点位置", "记录鼠标位置", 3, self._finish_pick_click_point)

    def _finish_pick_click_point(self) -> None:
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None:
            return
        pos = self._logical_cursor()
        if pos is None: return
        cx, cy = pos
        x, y = cx - origin[0], cy - origin[1]
        self.var_click_x.set(str(x))
        self.var_click_y.set(str(y))
        frame = "窗口相对坐标" if self.var_relative.get() else "屏幕坐标"
        self._log(f"已拾取连点位置：({x}, {y})（{frame}）")
        self._save_config_silent()

    def _calibrate_region(self) -> None:
        if self._is_busy_ui():
            return
        self._log("标定检测区域：3 秒内把鼠标停在识别区域的一个角…")
        self._start_countdown("检测区域 1/2", "记录第 1 个角", 3, self._calibrate_first_corner)

    def _calibrate_first_corner(self) -> None:
        self._calib_first = self._logical_cursor()
        if self._calib_first is None: return
        self._log(f"已记录检测区域第 1 个角：屏幕 ({self._calib_first[0]}, {self._calib_first[1]})。")
        self._set_tip("检测区域 2/2 · 3 秒后记录对角")
        self._start_countdown("检测区域 2/2", "记录对角", 3, self._calibrate_second_corner)

    def _calibrate_second_corner(self) -> None:
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None:
            return
        x1, y1 = self._calib_first
        pos = self._logical_cursor()
        if pos is None: return
        x2, y2 = pos
        l, t, w, h = core.normalize_rect(x1 - origin[0], y1 - origin[1],
                                         x2 - origin[0], y2 - origin[1])
        if w < 4 or h < 4:
            messagebox.showwarning("检测区域太小", "两次记录的点太靠近，请重新标定。", parent=self.root)
            return
        self._show_region_preview_confirm(
            "检测区域", self.var_region, (l, t, w, h), origin, self._calibrate_region,
        )

    def _clear_region(self) -> None:
        if self._is_busy_ui():
            return
        self.var_region.set("")
        self._log("已清除检测区域。")
        self._save_config_silent()

    def _calibrate_bench_region(self) -> None:
        if self._is_busy_ui():
            return
        self._log("标定备战区区域：3 秒内把鼠标停在备战区的一个角…")
        self._start_countdown("备战区区域 1/2", "记录第 1 个角", 3, self._calibrate_bench_first_corner)

    def _calibrate_bench_first_corner(self) -> None:
        self._bench_calib_first = self._logical_cursor()
        if self._bench_calib_first is None: return
        self._log(f"已记录备战区区域第 1 个角：屏幕 ({self._bench_calib_first[0]}, {self._bench_calib_first[1]})。")
        self._set_tip("备战区区域 2/2 · 3 秒后记录对角")
        self._start_countdown("备战区区域 2/2", "记录对角", 3, self._calibrate_bench_second_corner)

    def _calibrate_bench_second_corner(self) -> None:
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None:
            return
        if self._bench_calib_first is None:
            return
        x1, y1 = self._bench_calib_first
        pos = self._logical_cursor()
        if pos is None: return
        x2, y2 = pos
        l, t, w, h = core.normalize_rect(x1 - origin[0], y1 - origin[1],
                                         x2 - origin[0], y2 - origin[1])
        if w < 4 or h < 4:
            messagebox.showwarning("备战区区域太小", "两次记录的点太靠近，请重新标定。", parent=self.root)
            return
        self._show_region_preview_confirm(
            "备战区区域", self.var_bench_region, (l, t, w, h), origin, self._calibrate_bench_region,
        )

    def _clear_bench_region(self) -> None:
        if self._is_busy_ui():
            return
        self.var_bench_region.set("")
        self._log("已清除备战区区域。")
        self._save_config_silent()

    def _calibrate_coin_region(self) -> None:
        if self._is_busy_ui():
            return
        self._log("标定装备槽区域：3 秒内把鼠标停在装备槽（5 个金币位置）的一个角…")
        self._start_countdown("装备槽区域 1/2", "记录第 1 个角", 3, self._calibrate_coin_first_corner)

    def _calibrate_coin_first_corner(self) -> None:
        self._coin_calib_first = self._logical_cursor()
        if self._coin_calib_first is None: return
        self._log(f"已记录装备槽区域第 1 个角：屏幕 ({self._coin_calib_first[0]}, {self._coin_calib_first[1]})。")
        self._set_tip("装备槽区域 2/2 · 3 秒后记录对角")
        self._start_countdown("装备槽区域 2/2", "记录对角", 3, self._calibrate_coin_second_corner)

    def _calibrate_coin_second_corner(self) -> None:
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None or self._coin_calib_first is None:
            return
        x1, y1 = self._coin_calib_first
        pos = self._logical_cursor()
        if pos is None: return
        x2, y2 = pos
        l, t, w, h = core.normalize_rect(x1 - origin[0], y1 - origin[1],
                                         x2 - origin[0], y2 - origin[1])
        if w < 4 or h < 4:
            messagebox.showwarning("装备槽区域太小", "两次记录的点太靠近，请重新标定。", parent=self.root)
            return
        self._show_region_preview_confirm(
            "装备槽区域", self.var_coin_region, (l, t, w, h), origin, self._calibrate_coin_region,
        )

    def _clear_coin_region(self) -> None:
        if self._is_busy_ui():
            return
        self.var_coin_region.set("")
        self._log("已清除装备槽区域。")
        self._save_config_silent()

    def _preview_detection_region(self) -> None:
        self._preview_region_field("检测区域", self.var_region, self._calibrate_region)

    def _show_reports(self):
        def latest():
            return self.engine.latest_report if self.engine is not None else self._latest_report
        if self._report_view is not None and self._report_view.winfo_exists():
            self._report_view.lift()
            self._report_view.refresh()
            return
        self._report_view = diagnostics.show(self.root, self.base_dir, latest)

    def _view_backend(self):
        size = self.calibration_size if self.var_relative.get() else []
        return viewport.for_window(self.backend, self.var_target.get().strip(), size, lock=False)

    def _logical_cursor(self):
        x,y = winapi.get_cursor_pos()
        try:
            view = self._view_backend()
            return view.logical(x,y) if isinstance(view, viewport.Scaled) else (x,y)
        except (RuntimeError,ValueError) as exc:
            self._log(f"坐标换算失败：{exc}")
            messagebox.showwarning("坐标换算失败",str(exc),parent=self.root)
            return None

    def _edit_reward_bench(self, automatic, all_regions=False):
        if self._is_busy_ui() or self._bench_editing or self._capture_overlay is not None:
            return
        self._cancel_countdown(quiet=True)
        self._bench_editing = True
        self.root.withdraw()
        self.root.after(450, lambda: self._show_bench_editor(automatic, all_regions))

    def _show_bench_editor(self, automatic, all_regions=False):
        def finish():
            self._bench_editing = False
            self._restore_after_capture()

        try:
            title = self.var_target.get().strip()
            view = self._view_backend()
            origin = view.client_origin(title) if title else None
            size = view.client_size(title) if title else None
            if not origin or not size or not view.is_foreground(title):
                raise ValueError("请让游戏位于助手下方并保持可见，关闭其他遮挡窗口后重试。")
            if abs(size[0]/max(size[1],1)-16/9) > .025:
                raise ValueError("当前标定适用于 16:9 游戏窗口，请使用 16:9 客户区。")
            rgb = view.grab((*origin, *size))
            if (not view.is_foreground(title) or view.client_origin(title) != origin
                    or view.client_size(title) != size):
                raise ValueError("抓图期间窗口变化，请重试。")
            if all_regions:
                self._show_region_editor(rgb, automatic, origin, size, finish)
                return
            self._show_ten_editor(rgb,automatic,origin,size,finish)
        except Exception as exc:
            finish()
            self.ui.error("标定失败",str(exc))

    def _show_ten_editor(self,rgb,automatic,origin,size,finish,*,saved=None):
        labels = {}
        if automatic:
            initial, hits = bench_editor.detect(rgb, resource_dir() / "assets" / "bench_yolo.onnx")
            import materials
            library = materials.library(front_library.load(),self._read_config_from_ui())
            if library:
                # 在同一帧上识别，防止识别过程中游戏切换或窗口移动。
                class FrozenFrame:
                    def grab(self, rect):
                        x,y,w,h=rect
                        return rgb[y:y+h,x:x+w]
                frozen=reward_bench.Layout((0,0),size,tuple(initial))
                snapshot=frozen.capture(FrozenFrame()).recognize(library)
                labels={i:m.label for i,m in snapshot.hits.items()}
                self._log("正面库识别：" + (snapshot.identities() or "本帧没有可靠匹配"))
            self._log(f"YOLO 备战区：抓取 {size[0]}×{size[1]}，识别到 {len(hits)} 名干员，等待确认。")
        else:
            initial, hits = self.reward_boxes or reward_bench.DEFAULT_BOXES, None

        def save(boxes):
            prev, old_region = self.reward_boxes, self.var_bench_region.get()
            self.reward_boxes = [list(box) for box in boxes]
            # 原备战区已标定时保持原值，只保存奖励专用格位。
            if not old_region.strip():
                # Relative regions gain the window origin only at capture time.
                # A local screenshot can differ from the saved five-region scale.
                relative = self.var_relative.get()
                reference = tuple(self.calibration_size or size) if relative else size
                layout = reward_bench.Layout((0,0) if relative else origin, reference, tuple(boxes))
                self.var_bench_region.set(core.format_region_text(*layout.bounds()))
            if not self._save_config_silent():
                self.reward_boxes = prev
                self.var_bench_region.set(old_region)
                raise ValueError("配置保存失败，请检查其他设置和目录写入权限。")
            self.bench_status.set("奖励区 · 已校正")
            if saved:saved()
            self._log("已保存奖励区十格。后续按格位对比领奖前后的干员，原买牌识别不变。")
        self._capture_overlay = bench_editor.Editor(self.root, rgb, initial, hits, save, finish, labels)

    def _show_region_editor(self, rgb, automatic, origin, size, finish, *, from_image=False, saved=None):
        variables = [self.var_region,self.var_bench_region,self.var_coin_region,
                     self.var_click_x,self.var_click_y,self.var_money_region]
        ox,oy = (0,0) if self.var_relative.get() else origin
        if automatic:
            boxes,scores = regions.detect(rgb,resource_dir() / "assets" / "regions_yolo.onnx")
            self._log(f"YOLO 五区标定：检出 {sum(b is not None for b in boxes)} / 5，等待确认。")
        else:
            boxes,scores = [],None
            for i,field in enumerate(variables[:3]+[None, self.var_money_region]):
                try:
                    if i==3:
                        w,h=self.refresh_box_size or (round(size[0]*.101),round(size[1]*.058))
                        x,y=int(self.var_click_x.get())-w//2,int(self.var_click_y.get())-h//2
                    else:
                        x,y,w,h=core.parse_region_text(field.get())
                    x,y=x-ox,y-oy
                    if not (0<=x<x+w<=size[0] and int(.38*size[1])<=y<y+h<=size[1]):
                        raise ValueError
                    boxes.append((x,y,x+w,y+h))
                except (TypeError,ValueError):
                    boxes.append(None)

        def save(rects):
            title=self.var_target.get().strip()
            if from_image:
                if not self.var_relative.get():
                    raise ValueError("使用本地截图标定需要先开启窗口相对坐标。")
            else:
                view=self._view_backend()
                if (view.client_size(title)!=size
                        or (not self.var_relative.get() and view.client_origin(title)!=origin)):
                    raise ValueError("窗口尺寸或屏幕位置已变化，请取消后重新截图。")
            old=[field.get() for field in variables]
            old_reference=self.calibration_size
            if self.var_relative.get():
                self.calibration_size=list(size)
            old_size,old_follow=self.refresh_box_size,self.follow_money_digits
            for i,(l,t,r,b) in enumerate(rects):
                if i==3:
                    self.var_click_x.set(str(ox+(l+r)//2))
                    self.var_click_y.set(str(oy+(t+b)//2))
                    self.refresh_box_size=[r-l,b-t]
                else:
                    variables[i if i<3 else 5].set(core.format_region_text(l+ox,t+oy,r-l,b-t))
            self.follow_money_digits=True
            if not self._save_config_silent():
                self.calibration_size=old_reference
                self.refresh_box_size,self.follow_money_digits=old_size,old_follow
                for field,value in zip(variables,old):
                    field.set(value)
                raise ValueError("保存失败，原设置已保留。请检查配置与目录权限。")
            self._log(f"已保存五区标定。刷新点 ({self.var_click_x.get()}, {self.var_click_y.get()})，"
                      f"资金数字区域 {self.var_money_region.get()}。窗口相对坐标会按标定分辨率换算。")
            if saved:saved()
        self._capture_overlay=region_editor.RegionEditor(self.root,rgb,boxes,scores,save,finish)

    def _preview_bench_region(self) -> None:
        self._preview_region_field("备战区区域", self.var_bench_region, self._calibrate_bench_region)

    def _preview_coin_region(self) -> None:
        self._preview_region_field("装备槽区域", self.var_coin_region, self._calibrate_coin_region)

    def _calibrate_money_region(self) -> None:
        if self._is_busy_ui():
            return
        self._log("标定资金数字区域：3 秒内把鼠标停在右下角金色数字（如 47）的一个角…（只框数字，不要框左边的菱形图标）")
        self._start_countdown("资金数字区域 1/2", "记录第 1 个角", 3, self._calibrate_money_first_corner)

    def _calibrate_money_first_corner(self) -> None:
        self._money_calib_first = self._logical_cursor()
        if self._money_calib_first is None: return
        self._log(f"已记录资金数字区域第 1 个角：屏幕 ({self._money_calib_first[0]}, {self._money_calib_first[1]})。")
        self._set_tip("资金数字区域 2/2 · 3 秒后记录对角")
        self._start_countdown("资金数字区域 2/2", "记录对角", 3, self._calibrate_money_second_corner)

    def _calibrate_money_second_corner(self) -> None:
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None or self._money_calib_first is None:
            return
        x1, y1 = self._money_calib_first
        pos = self._logical_cursor()
        if pos is None: return
        x2, y2 = pos
        l, t, w, h = core.normalize_rect(x1 - origin[0], y1 - origin[1],
                                         x2 - origin[0], y2 - origin[1])
        if w < 4 or h < 4:
            messagebox.showwarning("资金数字区域太小", "两次记录的点太靠近，请重新标定。", parent=self.root)
            return
        self._show_region_preview_confirm(
            "资金数字区域", self.var_money_region, (l, t, w, h), origin, self._calibrate_money_region,
        )

    def _clear_money_region(self) -> None:
        if self._is_busy_ui():
            return
        self.var_money_region.set("")
        self._log("已清除资金数字区域。")
        self.follow_money_digits = False
        self._save_config_silent()

    def _preview_money_region(self) -> None:
        self._preview_region_field("资金数字区域", self.var_money_region, self._calibrate_money_region)

    def _test_money_reading(self) -> None:
        if self._is_busy_ui():
            return
        text = self.var_money_region.get().strip()
        if not text:
            messagebox.showinfo("还没有标定", "还没有资金数字区域，请先点「标定」。", parent=self.root)
            return
        try:
            l, t, w, h = core.parse_region_text(text)
        except Exception as exc:
            messagebox.showwarning("区域格式不对", str(exc), parent=self.root)
            return
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None:
            return
        try:
            bbox = (origin[0]+l, origin[1]+t, w,h)
            regions.validate_money_width(bbox, self.follow_money_digits,
                                         self.calibration_size if self.var_relative.get() else ())
            view=self._view_backend()
            templates = core.load_money_digit_templates(builtin_money_template_paths())
            res = core.read_funds(view,bbox,self.follow_money_digits,templates,float(self._money_digit_threshold))
        except Exception as exc:
            messagebox.showwarning("资金读数失败", str(exc), parent=self.root)
            return
        if res is None:
            self._log("测试读资金：未能确认金额。请在商店画面稳定时预览，检查数字是否完整。")
            messagebox.showinfo(
                "没读到资金",
                "没有识别到资金数字。请检查：\n"
                "1) 金色数字完整居中，给两位数留足宽度，避开菱形和边框；\n"
                "2) 请等商店画面稳定，确保资金数字没有被遮挡；\n"
                "3) 可以点「预览」确认框到的截图。",
                parent=self.root,
            )
            return
        self._log(f"测试读资金：读到 {res[0]}（数字最低匹配分 {res[1]:.2f}）")
        messagebox.showinfo("资金读数测试", f"读到资金：{res[0]}", parent=self.root)

    def _preview_region_field(self, label: str, var: tk.StringVar, redo) -> None:
        if self._is_busy_ui():
            return
        text = var.get().strip()
        if not text:
            messagebox.showinfo("还没有标定", f"还没有{label}，请先点「标定」。", parent=self.root)
            return
        try:
            rect = core.parse_region_text(text)
        except Exception as exc:
            messagebox.showwarning("区域格式不对", str(exc), parent=self.root)
            return
        origin = self._get_origin_or_zero(warn_missing=True)
        if origin is None:
            return
        self._show_region_preview_confirm(label, var, rect, origin, redo)

    def _show_region_preview_confirm(self, label: str, var: tk.StringVar,
                                     rect: tuple[int, int, int, int],
                                     origin: tuple[int, int], redo_callback) -> None:
        """标定出两个角后，先显示这个区域的截图；确认正确才写入设置。"""
        l, t, w, h = rect
        frame = "窗口相对坐标" if self.var_relative.get() else "屏幕坐标"
        left, top_abs = origin[0] + l, origin[1] + t
        try:
            view = self._view_backend()
            money_hint = None
            if var is self.var_money_region:
                regions.validate_money_width(rect, False,
                                             self.calibration_size if self.var_relative.get() else ())
                # Read and preview the same capture, including the small vertical safety margin.
                full = view.grab(regions.money_capture_box((left,top_abs,w,h),False))
                top = (full.shape[0]-h)//2
                shot = Image.fromarray(full[top:top+h])
                templates = core.load_money_digit_templates(builtin_money_template_paths())
                money_hint = core.read_money_amount(full,templates,float(self._money_digit_threshold))
            else:
                shot = Image.fromarray(view.grab((left,top_abs,w,h)))
            display = shot.copy()
            max_w, max_h = self.px(640), self.px(260)
            scale = min(1.0, max_w / max(1, display.width), max_h / max(1, display.height))
            if scale < 1.0:
                display = display.resize(
                    (max(1, int(display.width * scale)), max(1, int(display.height * scale))),
                    Image.LANCZOS,
                )
        except Exception as exc:
            messagebox.showwarning(
                "无法预览区域", f"未使用本次标定结果。\n{exc}", parent=self.root,
            )
            return

        win = tk.Toplevel(self.root)
        win.title(f"{label}预览")
        win.configure(bg=BG)
        win.attributes("-topmost", True)
        try:
            win.transient(self.root)
        except Exception:
            pass
        tk.Label(
            win, text=f"{label}预览（{frame}）", bg=BG, fg=TEXT,
            font=self.f_body_bold, anchor="w",
        ).pack(fill="x", padx=self.px(12), pady=(self.px(10), self.px(2)))
        tk.Label(
            win, text=f"left={l}, top={t}, width={w}, height={h}", bg=BG, fg=MUTED,
            font=self.f_small, anchor="w",
        ).pack(fill="x", padx=self.px(12), pady=(0, self.px(6)))
        photo = ImageTk.PhotoImage(display)
        win._preview_photo = photo   # 防止 PhotoImage 被回收
        tk.Label(win, image=photo, bg="#111111", borderwidth=1, relief="solid").pack(
            padx=self.px(12), pady=(0, self.px(8)),
        )
        if var is self.var_money_region:
            message = (f"当前读数  {money_hint[0]}    请与游戏金额核对" if money_hint else
                       "暂时无法确认金额，请等金光消失或检查数字是否完整。")
            tk.Label(win,text=message,font=self.f_body_bold,bg=BG,
                     fg="#007e8a" if money_hint else "#ac4700").pack(pady=(0,self.px(6)))
        tk.Label(
            win, text="上面的截图就是当前框出的区域；确认正确再使用，否则重新标定。",
            bg=BG, fg=MUTED, font=self.f_small, anchor="w",
        ).pack(fill="x", padx=self.px(12), pady=(0, self.px(8)))

        buttons = tk.Frame(win, bg=BG)
        buttons.pack(fill="x", padx=self.px(12), pady=(0, self.px(12)))
        choice = {"value": "cancel"}

        def pick(value: str) -> None:
            choice["value"] = value
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        self._button(buttons, "重新标定", lambda: pick("redo"), small=True, padx=10, pady=4).pack(
            side="right", padx=(self.px(6), 0),
        )
        self._button(buttons, "取消", lambda: pick("cancel"), small=True, padx=10, pady=4).pack(
            side="right", padx=(self.px(6), 0),
        )
        self._button(buttons, "✓ 使用此区域", lambda: pick("use"), kind="primary", small=True,
                     padx=12, pady=4).pack(side="right")
        win.protocol("WM_DELETE_WINDOW", lambda: pick("cancel"))
        win.update_idletasks()
        ww, wh = win.winfo_reqwidth(), win.winfo_reqheight()
        tx = max(0, (win.winfo_screenwidth() - ww) // 2)
        ty = max(0, (win.winfo_screenheight() - wh) // 2 - self.px(30))
        win.geometry(f"+{tx}+{ty}")
        try:
            win.grab_set()
            win.focus_force()
        except Exception:
            pass
        win.wait_window()

        if choice["value"] == "use":
            if var is self.var_money_region:
                self.follow_money_digits = False
            var.set(core.format_region_text(l, t, w, h))
            self._log(f"已确认{label}（{frame}）：left={l}, top={t}, width={w}, height={h}")
            self._save_config_silent()
        elif choice["value"] == "redo":
            self._log(f"重新标定{label}。")
            redo_callback()
        else:
            self._log(f"未采用本次{label}标定结果，保留原设置。")

    # ------------------------------------------------------------------
    # 交互式截屏添加模板
    # ------------------------------------------------------------------
    def _capture_template(self, kind: str = "operator") -> None:
        self._begin_capture(None, kind=kind)

    def _begin_capture(self, body_index: Optional[int], kind: str = "operator") -> None:
        if self._is_busy_ui() or self._capture_overlay is not None:
            return
        self._capture_body_index = body_index
        self._capture_kind = (kind if kind in ("operator", "equipment", "reward_exclude", "coin")
                              else "operator")
        self._cancel_countdown(quiet=True)
        self.root.withdraw()
        self.root.after(350, self._show_capture_overlay)

    def _show_capture_overlay(self) -> None:
        try:
            left, top, w, h = winapi.get_virtual_screen_rect()
            self._capture_origin = (left, top)
            shot = ImageGrab.grab(bbox=(left, top, left + w, top + h), all_screens=True)
            self._capture_shot = shot
            overlay = tk.Toplevel(self.root)
            self._capture_overlay = overlay
            overlay.overrideredirect(True)
            overlay.attributes("-topmost", True)
            overlay.geometry(f"{shot.width}x{shot.height}+{left}+{top}")
            overlay.configure(bg="black")
            canvas = tk.Canvas(overlay, width=shot.width, height=shot.height,
                               highlightthickness=0, bd=0, cursor="crosshair")
            canvas.pack(fill="both", expand=True)
            self._capture_photo = ImageTk.PhotoImage(shot)
            self._capture_canvas = canvas
            canvas.create_image(0, 0, anchor="nw", image=self._capture_photo)

            # 顶部操作提示
            if self._capture_body_index is None and self._capture_kind == "equipment":
                hint = "拖动框选装备图像（例如商店最左边的驮兽储蓄罐卡片）    松开保存    Esc 取消"
            elif self._capture_body_index is None and self._capture_kind == "reward_exclude":
                hint = "拖动框选领奖时要排除的干员（框干员头像/名字一带，别带数字）    松开保存    Esc 取消"
            elif self._capture_body_index is None and self._capture_kind == "coin":
                hint = "拖动框选装备槽里的盟约之币图标（只框金币本体；建议再截另一帧作备用）    Esc 取消"
            elif self._capture_body_index is None:
                hint = "框选商店卡片下部，包含全部盟约、职业图标和名字，避开头像与价格    松开保存    Esc 取消"
            else:
                hint = ("拖动框选干员本体（备战区里的角色，尽量框上身上半部分；"
                        "不要带等级数字/金币）    松开保存    Esc 取消")
            try:
                tw = self.px(520)
                th = self.px(32)
                cx = max(0, (shot.width - tw) // 2)
                canvas.create_rectangle(cx, self.px(10), cx + tw, self.px(10) + th,
                                        fill="#0f172a", outline="#ffffff", width=1, tags="__hint")
                canvas.create_text(cx + tw // 2, self.px(10) + th // 2, text=hint,
                                   fill="#ffffff", font=self.f_body, tags="__hint")
            except Exception:
                pass

            self._capture_start = None
            self._capture_rect_id = None
            self._capture_size_id = None
            canvas.bind("<ButtonPress-1>", self._capture_press)
            canvas.bind("<B1-Motion>", self._capture_drag)
            canvas.bind("<ButtonRelease-1>", self._capture_release)
            overlay.bind("<Escape>", lambda _e: self._cancel_capture_overlay())
            overlay.bind("<ButtonRelease-3>", lambda _e: self._cancel_capture_overlay())
            overlay.update_idletasks()
            overlay.focus_force()
            overlay.lift()
            try:
                overlay.grab_set()
            except Exception:
                pass
        except Exception as exc:
            self._restore_after_capture()
            messagebox.showwarning("截屏失败", f"无法截取屏幕：\n{exc}", parent=self.root)

    def _capture_press(self, event) -> None:
        canvas = self._capture_canvas
        self._capture_start = (int(event.x), int(event.y))
        if self._capture_rect_id is not None:
            canvas.delete(self._capture_rect_id)
        if self._capture_size_id is not None:
            canvas.delete(self._capture_size_id)
        self._capture_rect_id = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#5aa2ff", width=max(2, self.px(2))
        )
        self._capture_size_id = canvas.create_text(
            event.x + self.px(6), event.y + self.px(16), anchor="w",
            text="", fill="#ffffff", font=self.f_small,
        )
        canvas.tag_raise(self._capture_size_id)

    def _capture_drag(self, event) -> None:
        if self._capture_start is None or self._capture_rect_id is None:
            return
        x0, y0 = self._capture_start
        canvas = self._capture_canvas
        canvas.coords(self._capture_rect_id, x0, y0, event.x, event.y)
        w, h = abs(event.x - x0), abs(event.y - y0)
        if self._capture_size_id is not None:
            canvas.coords(self._capture_size_id, min(x0, event.x) + self.px(4), min(y0, event.y) + self.px(12))
            canvas.itemconfigure(self._capture_size_id, text=f"{w} × {h}")

    def _capture_release(self, event) -> None:
        if self._capture_start is None:
            return
        x0, y0 = self._capture_start
        x1, y1 = int(event.x), int(event.y)
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        w, h = right - left, bottom - top
        if w < 6 or h < 6:
            return
        shot = self._capture_shot
        if shot is None:
            return
        try:
            crop = shot.crop((left, top, right, bottom))
            if self.var_relative.get() and self.calibration_size:
                view = self._view_backend()
                if isinstance(view,viewport.Scaled):
                    x,y = self._capture_origin
                    a,b = view.origin
                    if a<=x+left<x+right<=a+view.actual[0] and b<=y+top<y+bottom<=b+view.actual[1]:
                        crop = crop.resize((max(1, round(w/view.sx)), max(1, round(h/view.sy))), Image.LANCZOS)
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            name = f"模板_{time.strftime('%Y%m%d_%H%M%S')}.png"
            dest = self.templates_dir / name
            i = 2
            while dest.exists():
                dest = self.templates_dir / f"模板_{time.strftime('%Y%m%d_%H%M%S')}_{i}.png"
                i += 1
            crop.save(dest, format="PNG")
        except Exception as exc:
            self._capture_body_index = None
            self._capture_kind = "operator"
            self._restore_after_capture()
            messagebox.showwarning("保存模板失败", str(exc), parent=self.root)
            return
        body_index = self._capture_body_index
        capture_kind = self._capture_kind
        self._capture_body_index = None
        self._capture_kind = "operator"
        self._restore_after_capture()
        if body_index is None:
            if capture_kind == "coin":
                self._add_coin_template_paths([dest], copy=False)
            elif capture_kind == "reward_exclude":
                self._add_reward_exclude_paths([dest], copy=False)
            else:
                self._add_template_paths([dest], copy=False, kind=capture_kind)
        else:
            self._set_template_body(body_index, dest, copy=False)

    def _cancel_capture_overlay(self) -> None:
        self._capture_body_index = None
        self._capture_kind = "operator"
        self._restore_after_capture()
        self._log("已取消截屏。")

    def _restore_after_capture(self) -> None:
        overlay = self._capture_overlay
        self._capture_overlay = None
        if overlay is not None:
            try:
                overlay.grab_release()
            except Exception:
                pass
            try:
                overlay.destroy()
            except Exception:
                pass
        self._capture_photo = None
        self._capture_shot = None
        try:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 启动 / 停止
    # ------------------------------------------------------------------
    def _start_clicking(self) -> None:
        if (self._closing or self._bench_editing or self._screen_panel is not None
                or getattr(self,'_video_panel',None) is not None or getattr(self,'_offline_dialog',False)):
            return
        if self.engine is not None and self.engine.is_alive():
            return
        if self._capture_overlay is not None or not self.ui.start_allowed():
            return
        self._cancel_countdown(quiet=True)
        if self._hotkey_capture is not None:
            self._cancel_hotkey_capture()
        try:
            cfg = self._read_config_from_ui()
            workspace_ui.verify(cfg)
        except Exception as exc:
            self.ui.error("启动失败",str(exc))
            return
        if cfg.relative_to_window:
            origin = winapi.get_client_origin(cfg.target_window)
            if origin is None:
                msg = (f"找不到标题包含「{cfg.target_window}」的窗口。\n\n"
                       "请打开游戏后选择正确的目标窗口。")
                self.ui.error("启动失败",msg)
                return
        if cfg.foreground_only and cfg.target_window.strip():
            if not winapi.is_foreground(cfg.target_window):
                # 这不是错误：引擎会等待窗口切到前台。这里只提醒一下。
                self._log(f"提示：目标窗口「{cfg.target_window}」当前不在前台，运行后会等待它激活。")

        if not self._save_config_silent():
            return
        self._set_running_ui(True)
        self._last_finished_state = None
        self._latest_report = None
        self._stop_requested = False
        self._engine_generation += 1
        gen = self._engine_generation
        self.engine = Engine(
            cfg, self.backend,
            log_callback=lambda line: self.events.put(("log", line)),
            finished_callback=lambda: self.events.put(("finished", gen)),
            name=f"auto-clicker-engine-{gen}",
        )
        self.engine.diagnostic_root = self.base_dir
        self.engine.start()

    def _stop_clicking(self, reason: str = "用户停止") -> None:
        eng = self.engine
        if eng is None or not eng.is_alive():
            return
        if self._stop_requested:
            return
        self._stop_requested = True
        eng.request_stop(reason)
        self._log("正在停止…")
        try:
            self.btn_stop.configure(state="disabled")
        except Exception:
            pass

    def _set_running_ui(self, running: bool) -> None:
        self.btn_start.configure(state="disabled" if running else "normal",
                                 bg=ACCENT if not running else "#9eb9f7")
        self.btn_stop.configure(state="normal" if running else "disabled")
        for w in self._config_widgets:
            try:
                w.configure(state="disabled" if running else "normal")
            except Exception:
                pass
        if self._hotkey_monitor:
            self._hotkey_monitor.enabled = True  # 热键不能停用，否则没法用热键停止
        self.ui.running(running)

    def _on_engine_finished(self, generation: int) -> None:
        if generation != self._engine_generation:
            return
        eng = self.engine
        if eng is not None:
            try:
                eng.join(timeout=0.2)
            except Exception:
                pass
            self._last_finished_state = eng.snapshot()
            self.last_engine215=eng
            self._latest_report = eng.latest_report
        self.engine = None
        self._stop_requested = False
        self._set_running_ui(False)
        if self._last_finished_state and self._last_finished_state.last_error:
            msg=self._last_finished_state.last_error
            logged=any(msg in s and k=='error' for s,k in self.ui.recent[-8:])
            self.ui.error('运行已停止',msg,log=not logged)

    # ------------------------------------------------------------------
    # 事件循环
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self._closing:
            return
        try:
            if self._hotkey_capture is not None and winapi.foreground_pid() != os.getpid():
                self._log("焦点已离开本窗口，已取消设置热键。")
                self._cancel_hotkey_capture()
            self._drain_events()
            self._update_status()
        except Exception:
            if self.engine is not None and self.engine.is_alive():
                self.engine.request_stop("界面状态更新失败，已暂停自动操作")
            if not self._closing:self.ui.error("界面异常",str(sys.exc_info()[1]))
            try:
                (self.base_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            except Exception:
                pass
        finally:
            if not self._closing:
                self._tick_job = self.root.after(60, self._tick)

    def _drain_events(self) -> None:
        # 日志只批量刷新一次。停止热键已在监听线程直接通知引擎。
        for _ in range(4):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "finished":
                self._on_engine_finished(int(payload))  # type: ignore[arg-type]
            elif kind == "blocked_start":
                if (self._screen_panel is None and self._capture_overlay is None
                        and not getattr(self,'_offline_dialog',False) and getattr(self,'_video_panel',None) is None):
                    self.ui.start_allowed()
            elif kind == "hotkey":
                self._handle_hotkey(str(payload))
        self._present_logs()

    def _handle_hotkey(self, kind: str) -> None:
        if kind == "stop":
            self._stop_clicking("全局热键停止")
            return
        if (self._screen_panel is not None or self.root.grab_current() is not None or
                getattr(self,'_video_panel',None) is not None or getattr(self,'_offline_dialog',False) or
                self._capture_overlay is not None or self._hotkey_capture is not None or self._countdown_job):
            return
        if kind=="start" and self.engine is None:
            self._start_clicking()

    def _update_status(self):
        self.ui.update()

    @property
    def _log_history(self):
        return [s for s, _ in self.ui.recent]

    def _present_logs(self):
        self.ui.refresh_log()
        alert = self.events.take_alert()
        if alert:
            # 已显示本轮终止原因时，保留带有停止状态的横幅。
            current = self.ui.message
            if current and current[0] == '运行已停止' and current[1] in alert and not self.ui.dismissed:
                return
            self.ui.error('运行出错', alert, log=False)

    def _append_log(self,line,*,level=None,alert=True):
        self.events.record(line,level,alert)
        self._present_logs()

    def _log(self, message: str) -> None:
        self._append_log(message)

    def _export_log(self) -> None:
        """把本次启动以来的完整运行日志另存为 UTF-8 文本，方便反馈问题。"""
        default_name = f"卫戍自动倒转助手_运行日志_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        initial_dir = self.base_dir / "logs"
        try:
            initial_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            initial_dir = self.base_dir
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="导出运行日志",
            initialdir=str(initial_dir),
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            with Path(path).open('wb') as output:
                count, warning = self.events.export(output)
        except Exception as exc:  # noqa: BLE001 - show the real filesystem error to the user
            self._log(f"导出运行日志失败：{exc}")
            messagebox.showerror("导出日志失败", f"没能保存日志文件：\n{exc}", parent=self.root)
            return
        self._log(f"运行日志已导出（{count} 行）：{path}")
        if warning:
            messagebox.showwarning("日志可能不完整", f"{warning}\n已导出 {count} 行：\n{path}", parent=self.root)
        else:
            messagebox.showinfo("日志已导出", f"已导出 {count} 行运行日志：\n{path}", parent=self.root)

    # ------------------------------------------------------------------
    # 键盘 / 事件绑定 / 配置更新事件
    # ------------------------------------------------------------------
    def _setup_bindings(self) -> None:
        self.root.bind_all("<KeyPress>", self._on_global_key_press, add="+")
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-1>", self._on_any_click, add="+")
        # 用户在输入框里改完参数、点别处时顺手保存
        for var in (self.var_click_x, self.var_click_y, self.var_click_interval,
                    self.var_detect_interval, self.var_after_trigger,
                    self.var_hit_clicks, self.var_verify_delay,
                    self.var_offset_x, self.var_offset_y, self.var_region,
                    self.var_bench_region, self.var_coin_region, self.var_sell_key,
                    self.var_target, self.var_money_region, self.var_threshold):
            watch_write(self.root, var, self._schedule_save)
        for var in (self.var_relative, self.var_foreground_only, self.var_corner_stop,
                    self.var_single_trigger, self.var_verify_click, self.var_stop_on_error,
                  self.var_coin_fast, self.var_coin_click_verify, self.var_coin_sell_use_drag, self.var_reward_enabled, self.var_reward_auto_sell):
            watch_write(self.root, var, self._schedule_save)

    def _schedule_save(self, *_args) -> None:
        # 防抖：不要每输入一个字符就写一次磁盘
        if getattr(self, "_save_job", None):
            try:
                self.root.after_cancel(self._save_job)
            except Exception:
                pass
        try:
            self._save_job = self.root.after(500, self._flush_scheduled_save)
        except Exception:
            self._save_job = None

    def _flush_scheduled_save(self) -> None:
        self._save_job = None
        if not self._closing:
            self._save_config_silent()

    def _on_any_click(self, event):
        if self._hotkey_capture is not None:
            expected = self.btn_hotkey_start if self._hotkey_capture == "start" else self.btn_hotkey_stop
            if event.widget is not expected:
                self._log("已取消设置热键。")
                self._cancel_hotkey_capture()
        return None

    def _on_global_key_press(self, event):
        if self._hotkey_capture is not None:
            if self._handle_hotkey_capture_key(event):
                return "break"
            return None
        if event.keysym == "Escape" and (self._countdown is not None):
            self._cancel_countdown()
            return "break"
        return None

    def _on_mousewheel(self,event):
        self.ui.wheel(event)

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if getattr(self, '_video_panel', None) is not None:
            self._video_panel.shutdown()
        # 写磁盘或更新界面都可能失败，先让运行线程停止操作。
        eng = self.engine
        if eng is not None and eng.is_alive():
            try:
                eng.request_stop("关闭程序")
                eng.join(timeout=1.5)
            except Exception:
                pass
        try:
            self._cancel_countdown(quiet=True)
        except Exception:
            pass
        try:
            if self._capture_overlay is not None:
                self._restore_after_capture()
        except Exception:
            pass
        try:
            unchanged = (self._config_snapshot is not None or self._config_load_error) and (
                self._saved_form == self._read_config_from_ui())
        except Exception:
            unchanged = False
        try:
            if not unchanged and not self._save_config_silent() and not self._close_save_failed:
                self._close_save_failed = True
                reason = self.ui.message[1] if self.ui.message else ""
                self.ui.error("配置未保存", "请修正后再保存。再次关闭将放弃未保存的修改。\n" + reason)
                self._closing = False
                return
        except Exception:
            # 即便界面本身已不可用，仍须停止热键线程并销毁窗口。
            try:
                (self.base_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            except OSError:
                pass
        try:
            if self._hotkey_monitor:
                self._hotkey_monitor.enabled = False
                self._hotkey_monitor.stop()
        except Exception:
            pass
        try:
            if self._hotkey_capture is not None:
                self._hotkey_capture = None
        except Exception:
            pass
        # after info 也包含子控件的回调。这里只撤销定时任务，由各控件
        # 在 destroy 时删除自己的 Tcl 命令，避免重复删除中断根窗口销毁。
        try:
            for job in self.root.tk.call("after", "info"):
                self.root.tk.call("after", "cancel", job)
        except (AttributeError, tk.TclError):
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        else:
            # 已销毁的控件仍可能通过循环引用持有 PhotoImage。立即在 Tk
            # 所在线程回收，避免后台预载触发析构时等待已退出的事件循环。
            gc.collect()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> int:
    winapi.enable_dpi_awareness()
    try:
        root = tk.Tk()
        app = AutoClickerApp(root)
        smoke_ms = os.environ.get("AUTO_CLICKER_SMOKE_TEST_MS")
        if smoke_ms:
            # 打包 / 自动化测试用：启动片刻后自行关闭
            root.after(int(smoke_ms), app._on_close)
        root.mainloop()
        return 0
    except Exception:
        err = traceback.format_exc()
        try:
            (app_dir() / "error.log").write_text(err, encoding="utf-8")
        except Exception:
            pass
        try:
            messagebox.showerror(f"{core.APP_NAME} · 启动失败", err[-1800:])
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
