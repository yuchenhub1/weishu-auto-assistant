"""卫戍自动倒转助手 —— 与界面无关的核心逻辑。

这个模块只负责三件事：
1. 保存/读取配置（ClickerConfig）。
2. 在截图里找模板（best_match / load_template）。
3. 识别 + 连点的调度引擎（Engine）。

Windows 的截图、鼠标、窗口操作由 winapi.WindowsBackend 提供，测试时
可以换成任意实现相同方法的假后端，所以核心逻辑可以完全离线测试。
"""
from __future__ import annotations

import json
import math
from collections import Counter
import re
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import cv2
import numpy as np
import reward_bench as bench
import front_library
import prts_catalog
import coin_vision
import shop_names
import shop_cursor
import shop_slots
import adaptive_speed
import runtime_metrics
import slot_protection
import safe_resume
import miss_tracker
import transaction_replay
import materials
import sale_wait
import game_ui
import coin_feedback
import coin_probe
import coin_decision
import coin_passive
import coin_credit
import shop_recovery
import stack_cards
import fund_cycle
import fund_guard
import fund_glare
import run_session
import shop_prices
import regions
import viewport
import reward_flow as flow

APP_NAME = "卫戍自动倒转助手"
VERSION = "2.12.1"


def _interval_summary(counts):
    """Full-session quantiles without retaining one object per refresh."""
    values=np.array(sorted(counts))
    cumulative=np.cumsum([counts[v] for v in values])
    ranks=np.array([.50,.95])*(cumulative[-1]-1)
    lo=np.floor(ranks)
    left=values[np.searchsorted(cumulative,lo,side='right')]
    right=values[np.searchsorted(cumulative,np.ceil(ranks),side='right')]
    return int(cumulative[-1]),*(left+(right-left)*(ranks-lo))

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class TemplateImage:
    """一张已经读入内存的模板图（RGB, uint8）。"""

    path: str
    rgb: np.ndarray
    stack_name: str = ""
    reduced: np.ndarray | None = None
    shop_text: str = ""

    def __post_init__(self):
        # Per-channel variance is required by TM_CCOEFF_NORMED. A spatially
        # constant RGB patch can otherwise score 1.0 at every screen position.
        self.has_signal = bool(self.rgb is not None and self.rgb.size
                               and cv2.meanStdDev(self.rgb)[1].max() >= 1.0)

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


@dataclass
class MatchResult:
    score: float = 0.0
    x: int = 0                 # 匹配区域的左上角（相对于截图）
    y: int = 0
    template_index: int = -1
    template_width: int = 0
    template_height: int = 0

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.template_width // 2, self.y + self.template_height // 2)


class RewardSaleInterrupted(RuntimeError):
    """选中后状态不明，必须终止本轮运行，禁止再刷新或出售。"""


class RewardOptionsExcluded(RuntimeError):
    """Reward screen was recognised, but every one of its three choices is excluded."""


@dataclass
class ClickerConfig:
    """全部可调参数。坐标的含义由 relative_to_window 决定。"""

    # ---- 连点 ----
    click_x: Optional[int] = None
    click_y: Optional[int] = None
    click_interval_ms: int = 150
    # 仅影响界面的字号倍率（不影响识别/点击）。旧配置没有该字段时按 1.0 处理。
    ui_font_scale: float = 1.0

    # ---- 识别 ----
    templates: list[str] = field(default_factory=list)
    # 与 templates 一一对应："operator"（干员图像识别）或 "equipment"（装备图像识别）。
    # 旧配置没有这个字段时，全部按干员模板处理。
    template_kind: list[str] = field(default_factory=list)
    # 与 templates 一一对应；缺省/长度不足时视为全部启用（兼容旧配置）。
    # 停用的模板仍保留在列表中，只是不参与匹配。
    template_enabled: list[bool] = field(default_factory=list)
    # 与 templates 一一对应的显示名（可自己重命名，留空则用原文件名）。
    template_names: list[str] = field(default_factory=list)
    threshold: float = 0.85
    detect_interval_ms: int = 80
    after_trigger_ms: int = 301
    hit_clicks: int = 2             # 命中后点几次匹配中心：2 = 选中卡片 + 确认购买
    offset_x: int = 0
    offset_y: int = 0

    # ---- 检测区域：left, top, width, height ----
    region_left: Optional[int] = None
    region_top: Optional[int] = None
    region_width: Optional[int] = None
    region_height: Optional[int] = None

    # ---- 高级设置 ----
    relative_to_window: bool = True
    target_window: str = "明日方舟"
    hotkey_start: str = "F8"
    hotkey_stop: str = "F9"
    foreground_only: bool = True     # 只有目标窗口在前台时才点击
    corner_stop: bool = True         # 鼠标移到屏幕左上角紧急停止
    single_trigger: bool = True      # 同一次出现只触发一次（分数回落后才重新允许）
    verify_click: bool = True        # 点击前先等待并复核画面，防止刷新瞬间点错牌
    verify_delay_ms: int = 250       # 复核前等待多久（让刷新后的商店画面稳定）
    stop_on_error: bool = False      # 买后处理出错时是否停止整轮；False=记录错误并继续刷新
    reward_enabled: bool = True      # 自动处理精锐后的晋升奖励弹窗
    reward_auto_sell: bool = False  # 兼容旧配置；只卖领奖后唯一新增的一格
    reward_boxes: list[list[int]] = field(default_factory=list)
    game_ui_mode: str = 'off'
    calibration_size: list[int] = field(default_factory=list)
    refresh_box_size: list[int] = field(default_factory=list)
    follow_money_digits: bool = False
    reward_match_threshold: float = 0.82  # 奖励选项里匹配"启用目标干员"的分数门槛
    reward_confirm_delay_ms: int = 800    # 先等画面停稳并复核，再决定选哪一个
    # ---- 领精锐奖励时主动避开的干员（独立于上面的买牌模板） ----
    reward_exclude_templates: list[str] = field(default_factory=list)
    reward_exclude_enabled: list[bool] = field(default_factory=list)
    reward_exclude_names: list[str] = field(default_factory=list)

    # ---- 买后立即卖 ----
    # 以下列表与 templates 一一对应，缺省/长度不足时按“无/未启用”处理。
    template_bodies: list[str] = field(default_factory=list)   # 干员本体模板（在备战区里找）
    template_auto_sell: list[bool] = field(default_factory=list)  # 买后是否立即卖
    # 是否「精锐后再卖」：先留着，累计三张合成精锐；领完精锐奖励后在备战区卖掉这张精锐。
    template_elite_sell: list[bool] = field(default_factory=list)
    template_use_coins: list[bool] = field(default_factory=list)  # 买后是否自动用装备槽里的金币
    bench_region_left: Optional[int] = None
    bench_region_top: Optional[int] = None
    bench_region_width: Optional[int] = None
    bench_region_height: Optional[int] = None
    sell_key: str = "X"
    coin_click_verify: bool = True      # 兼容旧配置，单击核验现仅在经济转叠层时执行
    coin_sell_use_drag: bool = False    # 用完金币后是否拖到右下角出售；False=按X（默认，更稳定）
    sell_select_offset_y: int = 0       # 相对于格位本体中心的微调
    sell_min_inliers: int = 8           # 本体特征匹配的最少内点数
    sell_after_buy_ms: int = 500        # 购买后等多久再去备战区找本体
    sell_after_select_ms: int = 1000    # 点击本体后等多久再按出售键/拖拽（太短时无效）
    sell_after_key_ms: int = 250        # 按出售键后等多久再检查是否卖出去
    # ---- 买后自动用金币（备战区上方的装备槽） ----
    coin_region_left: Optional[int] = None
    coin_region_top: Optional[int] = None
    coin_region_width: Optional[int] = None
    coin_region_height: Optional[int] = None
    # 自定义金币模板；空列表表示使用随程序附带的内置金币模板。
    # 修改分辨率/窗口大小后内置模板可能不匹配，可在界面「金币识别模板」重新截取。
    coin_templates: list[str] = field(default_factory=list)
    coin_match_threshold: float = 0.70
    coin_fast_drag: bool = False       # 老配置保留原拖动速度，新成品通过配置启用
    coin_drag_hold_ms: int = 120        # 按住金币后先停多久再拖动
    coin_drag_steps: int = 12           # 分几步移动到干员
    coin_drag_step_ms: int = 20         # 每步之间间隔
    coin_after_drag_ms: int = 350       # 放开鼠标后等多久再检查金币是否消失
    coin_zoom_scale: float = 1.195      # 拿起装备时游戏会放大现场（视频实测约 1.195 倍）
    coin_drop_offset_y: int = 90        # 落点相对于本体 SIFT 中心的向下偏移（更靠近脚下位置）
    # ---- 自动读资金 / 每张模板的最低资金条件（v2.6.0） ----
    # 与 templates 一一对应；缺省/长度不足按 0 处理（0=不限制，始终可买）。
    template_min_funds: list[int] = field(default_factory=list)
    fund_cycle: bool = False
    fund_low: int = 20
    fund_high: int = 90
    template_roles: list[str] = field(default_factory=list)
    money_region_left: Optional[int] = None
    money_region_top: Optional[int] = None
    money_region_width: Optional[int] = None
    money_region_height: Optional[int] = None
    money_templates: list[str] = field(default_factory=list)  # 由界面用内置数字模板填充
    strategy: dict = field(default_factory=dict)
    money_digit_threshold: float = 0.80  # 单个数字与内置 0~9 模板的相关系数门槛

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "ClickerConfig":
        cfg = cls()
        if not isinstance(data, dict):
            return cfg
        valid = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in valid:
                continue
            try:
                if key in ("fund_low", "fund_high", "click_x", "click_y", "click_interval_ms", "detect_interval_ms",
                           "after_trigger_ms", "hit_clicks", "verify_delay_ms",
                           "offset_x", "offset_y", "region_left",
                           "region_top", "region_width", "region_height",
                           "bench_region_left", "bench_region_top", "bench_region_width",
                           "bench_region_height", "sell_min_inliers", "sell_after_buy_ms",
                           "sell_after_select_ms", "sell_after_key_ms",
                           "coin_region_left", "coin_region_top", "coin_region_width",
                           "coin_region_height", "coin_drag_hold_ms", "coin_drag_steps",
                           "coin_drag_step_ms", "coin_after_drag_ms", "coin_drop_offset_y",
                           "sell_select_offset_y", "reward_confirm_delay_ms",
                           "money_region_left", "money_region_top", "money_region_width",
                           "money_region_height"):
                    value = None if value is None else int(value)
                elif key in ("threshold", "coin_match_threshold", "coin_zoom_scale",
                             "reward_match_threshold", "money_digit_threshold",
                             "ui_font_scale"):
                    value = float(value)
                elif key == "game_ui_mode":
                    value = str(value) if str(value) in game_ui.MODES else "off"
                elif key == "strategy":
                    value=json.loads(json.dumps(value)) if isinstance(value,dict) else {}
                elif key == "templates":
                    value = [str(x) for x in (value or [])]
                elif key == "template_enabled":
                    value = [bool(x) for x in (value or [])]
                elif key == "template_names":
                    value = [str(x) for x in (value or [])]
                elif key == "template_kind":
                    value = ["equipment" if str(x).strip().lower() == "equipment" else "operator"
                             for x in (value or [])]
                elif key == "template_bodies":
                    value = [str(x) for x in (value or [])]
                elif key == "template_auto_sell":
                    value = [bool(x) for x in (value or [])]
                elif key == "template_elite_sell":
                    value = [bool(x) for x in (value or [])]
                elif key == "template_use_coins":
                    value = [bool(x) for x in (value or [])]
                elif key == "template_roles":
                    value = [str(r) if r in fund_cycle.ROLES else "none" for r in (value or [])]
                elif key == "template_min_funds":
                    value = [max(0, int(x)) for x in (value or [])]
                elif key == "coin_templates":
                    value = [str(x) for x in (value or [])]
                elif key == "money_templates":
                    value = [str(x) for x in (value or [])]
                elif key in ("refresh_box_size","calibration_size"):
                    value = [int(n) for n in value]
                elif key == "reward_boxes":
                    value = [[int(n) for n in rect] for rect in value]
                elif key == "reward_exclude_templates":
                    value = [str(x) for x in (value or [])]
                elif key == "reward_exclude_names":
                    value = [str(x) for x in (value or [])]
                elif key == "reward_exclude_enabled":
                    value = [bool(x) for x in (value or [])]
                elif key == "coin_fast_drag":
                    value = value is True
                elif key in ("fund_cycle", "relative_to_window", "foreground_only", "corner_stop", "single_trigger",
                             "verify_click", "coin_sell_use_drag", "coin_click_verify", "stop_on_error",
                             "reward_enabled", "reward_auto_sell", "follow_money_digits"):
                    value = bool(value)
                else:
                    value = str(value)
            except (TypeError, ValueError):
                continue
            setattr(cfg, key, value)
        return cfg

    def clone(self) -> "ClickerConfig":
        return ClickerConfig.from_dict(self.to_dict())

    def enabled_template_indices(self) -> list[int]:
        """返回参与识别的模板下标；旧配置没有 template_enabled 时默认全部启用。"""
        flags = self.template_enabled
        return [i for i in range(len(self.templates))
                if i >= len(flags) or bool(flags[i])]

    def template_kind_at(self, index: int) -> str:
        """返回模板属于「干员图像识别」还是「装备图像识别」。"""
        if 0 <= index < len(self.template_kind):
            raw = str(self.template_kind[index]).strip().lower()
            return "equipment" if raw == "equipment" else "operator"
        return "operator"

    def operator_template_indices(self) -> list[int]:
        return [i for i in range(len(self.templates))
                if self.template_kind_at(i) == "operator"]

    def equipment_template_indices(self) -> list[int]:
        return [i for i in range(len(self.templates))
                if self.template_kind_at(i) == "equipment"]

    def auto_sell_template_indices(self) -> list[int]:
        """返回参与运行且开启“买后立即卖”的模板下标；旧配置没有该列表时全部为关。"""
        flags = self.template_auto_sell
        return [i for i in self.enabled_template_indices() if i < len(flags) and bool(flags[i])]

    def elite_sell_template_indices(self) -> list[int]:
        """返回参与运行且开启“精锐后再卖”的模板下标；旧配置没有该列表时全部为关。"""
        flags = self.template_elite_sell
        return [i for i in self.enabled_template_indices() if i < len(flags) and bool(flags[i])]

    def use_coins_template_indices(self) -> list[int]:
        """生效的用币设置。保留原勾选，避免退出资金切换时丢失个人设置。"""
        flags = self.template_use_coins
        return [i for i in self.enabled_template_indices()
                if i < len(flags) and flags[i] and self.template_kind_at(i)=='operator'
                and (not self.fund_cycle or fund_cycle.role(self,i)==fund_cycle.ECON)]

    def enabled_reward_exclude_indices(self) -> list[int]:
        """返回领奖时要主动避开的干员模板下标；旧配置缺 enabled 列表时全部视为启用。"""
        return [i for i in range(len(self.reward_exclude_templates))
                if i >= len(self.reward_exclude_enabled) or bool(self.reward_exclude_enabled[i])]

    # ---- 校验 ----
    def region_tuple(self) -> Optional[tuple[int, int, int, int]]:
        if None in (self.region_left, self.region_top, self.region_width, self.region_height):
            return None
        return (int(self.region_left), int(self.region_top),
                int(self.region_width), int(self.region_height))

    def bench_region_tuple(self) -> Optional[tuple[int, int, int, int]]:
        if None in (self.bench_region_left, self.bench_region_top,
                    self.bench_region_width, self.bench_region_height):
            return None
        return (int(self.bench_region_left), int(self.bench_region_top),
                int(self.bench_region_width), int(self.bench_region_height))

    def bench_screen_region(self, origin):
        """Convert client-relative calibration to Layout coordinates exactly once.
        The scaled backend handles physical pixel conversion when capturing/clicking.
        """
        box = self.bench_region_tuple()
        if not box or not self.relative_to_window:
            return box
        x, y, w, h = box
        return x + origin[0], y + origin[1], w, h

    def coin_region_tuple(self) -> Optional[tuple[int, int, int, int]]:
        if None in (self.coin_region_left, self.coin_region_top,
                    self.coin_region_width, self.coin_region_height):
            return None
        return (int(self.coin_region_left), int(self.coin_region_top),
                int(self.coin_region_width), int(self.coin_region_height))

    def money_region_tuple(self) -> Optional[tuple[int, int, int, int]]:
        if None in (self.money_region_left, self.money_region_top,
                    self.money_region_width, self.money_region_height):
            return None
        return (int(self.money_region_left), int(self.money_region_top),
                int(self.money_region_width), int(self.money_region_height))

    def validate_parameters(self) -> None:
        """校验可独立保存的参数范围，允许尚未选择窗口、目标或标定区域。"""
        if not (10 <= self.click_interval_ms <= 60000):
            raise ValueError("「连点间隔」需要在 10 ~ 60000 毫秒之间。")
        if not (10 <= self.detect_interval_ms <= 60000):
            raise ValueError("「识别间隔」需要在 10 ~ 60000 毫秒之间。")
        if not (0 <= self.after_trigger_ms <= 60000):
            raise ValueError("「触发后等待」需要在 0 ~ 60000 毫秒之间。")
        if not (1 <= self.hit_clicks <= 10):
            raise ValueError("「命中后点击次数」需要在 1 ~ 10 之间（购买干员用 2 次）。")
        if not (0 <= self.verify_delay_ms <= 5000):
            raise ValueError("「复核等待」需要在 0 ~ 5000 毫秒之间。")
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("「匹配阈值」需要在 0.00 ~ 1.00 之间。")
        if not (0.0 < self.reward_match_threshold <= 1.0):
            raise ValueError("「晋升奖励目标匹配阈值」需要在 0.00 ~ 1.00 之间。")
        if not (0 <= self.reward_confirm_delay_ms <= 5000):
            raise ValueError("「晋升奖励复核等待」需要在 0 ~ 5000 毫秒之间。")
        if not (0.80 <= self.ui_font_scale <= 1.40):
            raise ValueError("「界面字号」需要在 0.80 ~ 1.40 之间。")

    def validate(self) -> None:
        """检查是否可以开始运行；不合法时抛出带中文说明的 ValueError。"""
        if self.click_x is None or self.click_y is None:
            raise ValueError("请先设置「连点位置」（可以点右侧的「拾取」）。")
        self.validate_parameters()
        if not self.templates:
            raise ValueError("请先添加至少一张「识别图像」。")
        enabled = set(self.enabled_template_indices())
        if not enabled:
            raise ValueError("「干员图像识别」和「装备图像识别」里还没有启用的模板，请至少启用一张。")
        for i in self.equipment_template_indices():
            if i not in enabled:
                continue
            name = (str(self.template_names[i]).strip()
                    if i < len(self.template_names) and str(self.template_names[i]).strip()
                    else Path(self.templates[i]).stem)
            if ((i < len(self.template_auto_sell) and self.template_auto_sell[i])
                    or (i < len(self.template_elite_sell) and self.template_elite_sell[i])):
                raise ValueError(f"模板「{name}」在「装备图像识别」里，不能开启卖干员策略。")
            if i < len(self.template_use_coins) and self.template_use_coins[i]:
                raise ValueError(f"模板「{name}」在「装备图像识别」里，不能开启「买后自动用金币」。")
        if self.region_tuple() is None:
            raise ValueError("请先标定「检测区域」（或者手动填入 左, 上, 宽, 高）。")
        r = self.region_tuple()
        assert r is not None
        if r[2] <= 0 or r[3] <= 0:
            raise ValueError("检测区域的宽和高必须大于 0。")
        auto_sell = self.auto_sell_template_indices()
        elite_sell = self.elite_sell_template_indices()
        for i in auto_sell:
            if i < len(self.template_elite_sell) and self.template_elite_sell[i]:
                raise ValueError(f"模板「{Path(self.templates[i]).name}」不能同时开启「买后立即卖」和「精锐后再卖」。")
        fund_cycle.validate(self)
        run_session.validate(self)
        if self.strategy.get('speed_mode','manual') not in tuple(adaptive_speed.MODES):
            raise ValueError('速度模式无效，请重新选择。')
        for key in ('replay','miss_tracking'):
            if key in self.strategy and type(self.strategy[key]) is not bool:
                raise ValueError('诊断开关必须是布尔值。')
        sell_like = sorted(set(auto_sell) | set(elite_sell))
        if self.reward_auto_sell and not (self.reward_enabled and self.target_window.strip()):
            raise ValueError("出售奖励干员需要开启自动处理精锐晋升奖励并设置目标窗口。")
        if self.calibration_size and (len(self.calibration_size)!=2 or min(self.calibration_size)<360
                                      or max(self.calibration_size)>8192):
            raise ValueError("标定分辨率无效，请重新保存五区标定。")
        if (sell_like or self.reward_auto_sell or self.fund_cycle) and self.reward_boxes:
            bench.validate_boxes(self.reward_boxes)
        if sell_like or self.reward_auto_sell or self.fund_cycle:
            if sell_like and self.hit_clicks != 2:
                raise ValueError("已开启卖干员策略时，「命中后点击」必须是 2 次（选中 + 确认购买）。")
            if self.bench_region_tuple() is None:
                raise ValueError("已开启卖干员策略，请先标定「备战区区域」（或者手动填入 左, 上, 宽, 高）。")
            b = self.bench_region_tuple()
            assert b is not None
            if b[2] <= 0 or b[3] <= 0:
                raise ValueError("备战区区域的宽和高必须大于 0。")
            if not (1 <= self.sell_min_inliers <= 100):
                raise ValueError("「本体识别匹配点」需要在 1 ~ 100 之间。")
            if not (0 <= self.sell_after_buy_ms <= 5000):
                raise ValueError("「买后等待」需要在 0 ~ 5000 毫秒之间。")
            if not (0 <= self.sell_after_select_ms <= 5000):
                raise ValueError("「选中后等待」需要在 0 ~ 5000 毫秒之间。")
            if not (0 <= self.sell_after_key_ms <= 5000):
                raise ValueError("「出售键后等待」需要在 0 ~ 5000 毫秒之间。")
            if not (-100 <= self.sell_select_offset_y <= 300):
                raise ValueError("「出售选中点偏移」需要在 -100 ~ 300 之间。")
            key = str(self.sell_key or "").strip().upper()
            if len(key) != 1 or not (key.isascii() and key.isalnum()):
                raise ValueError("「出售键」需要是单个字母或数字，例如 X。")
            if elite_sell and not self.reward_enabled:
                raise ValueError("已开启「精锐后再卖」，需要开启「自动处理精锐晋升奖励」（精锐奖励领完才算精锐）。")
            for i in sell_like:
                body = str(self.template_bodies[i]).strip() if i < len(self.template_bodies) else ""
                if not body:
                    how = "买后立即卖" if i in auto_sell else "精锐后再卖"
                    raise ValueError(f"模板「{Path(self.templates[i]).name}」已开启「{how}」，但还没设置干员本体模板。")
        use_coins = self.use_coins_template_indices()
        if use_coins:
            if self.coin_region_tuple() is None:
                raise ValueError("已开启「买后自动用金币」，请先标定「装备槽区域」（或者手动填入 左, 上, 宽, 高）。")
            cr = self.coin_region_tuple()
            assert cr is not None
            if cr[2] <= 0 or cr[3] <= 0:
                raise ValueError("装备槽区域的宽和高必须大于 0。")
            if not self.coin_templates:
                raise ValueError("没有可用的金币模板（请在「金币识别模板」截屏添加，或点「用内置」）。")
            if not (0.0 < self.coin_match_threshold <= 1.0):
                raise ValueError("金币匹配阈值需要在 0.00 ~ 1.00 之间。")
            if not (1 <= self.coin_drag_steps <= 200):
                raise ValueError("金币拖动步数需要在 1 ~ 200 之间。")
            if not (10 <= self.coin_drag_hold_ms <= 5000):
                raise ValueError("金币按住时间需要在 10 ~ 5000 毫秒之间。")
            if not (1 <= self.coin_drag_step_ms <= 1000):
                raise ValueError("金币拖动步间隔需要在 1 ~ 1000 毫秒之间。")
            if not (0 <= self.coin_after_drag_ms <= 5000):
                raise ValueError("金币拖完后等待需要在 0 ~ 5000 毫秒之间。")
            if not (0.8 <= self.coin_zoom_scale <= 1.5):
                raise ValueError("金币拖拽取景缩放系数需要在 0.80 ~ 1.50 之间。")
            if not (-100 <= self.coin_drop_offset_y <= 300):
                raise ValueError("金币落点向下偏移需要在 -100 ~ 300 之间。")
            for i in use_coins:
                auto_ok = i < len(self.template_auto_sell) and self.template_auto_sell[i]
                elite_ok = i < len(self.template_elite_sell) and self.template_elite_sell[i]
                if not (auto_ok or elite_ok):
                    raise ValueError(
                        f"模板「{Path(self.templates[i]).name}」已开启「买后自动用金币」，"
                        "请同时开启「买后立即卖」或「精锐后再卖」。"
                    )
        min_fund_indices = []
        for i in self.enabled_template_indices():
            amount = int(self.template_min_funds[i]) if i < len(self.template_min_funds) else 0
            if amount < 0:
                raise ValueError(f"模板「{Path(self.templates[i]).name}」的「最低资金」不能小于 0。")
            if amount > 0:
                min_fund_indices.append(i)
        if min_fund_indices or self.fund_cycle or self.strategy.get('reserve'):
            mr = self.money_region_tuple()
            if mr is None:
                raise ValueError("资金策略需要先在高级设置里标定「资金数字区域」。")
            if mr[2] <= 0 or mr[3] <= 0:
                raise ValueError("资金数字区域的宽和高必须大于 0。")
            regions.validate_money_width(mr, self.follow_money_digits,
                                         self.calibration_size if self.relative_to_window else ())
            if not (0.0 < self.money_digit_threshold <= 1.0):
                raise ValueError("「资金数字匹配阈值」需要在 0.00 ~ 1.00 之间。")
            if len(self.money_templates) < 10:
                raise ValueError("资金数字模板不完整（需要 0~9 共10张内置模板）。")
        if self.relative_to_window and not self.target_window.strip():
            raise ValueError("已勾选「坐标相对目标窗口」，请填写目标窗口标题（例如：明日方舟）。")
        if self.foreground_only and not self.target_window.strip():
            raise ValueError("已开启「仅当目标窗口在前台时点击」，请填写目标窗口标题。")


@dataclass
class EngineState:
    running: bool = False
    hits: int = 0
    started_at: float = 0.0
    elapsed: float = 0.0
    score: float = 0.0
    funds: Optional[int] = None      # 最近一次读到的资金；None=还没读过/当前不可用
    stop_reason: str = ""
    last_error: str = ""


# ---------------------------------------------------------------------------
# 文本 / 数值辅助函数
# ---------------------------------------------------------------------------

_REGION_SPLIT = re.compile(r"[,，;；\s]+")


def parse_region_text(text: str) -> tuple[int, int, int, int]:
    """把 “1078, 1159, 1569, 306” 这类的文本解析成 (left, top, width, height)。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("检测区域还没有设置。")
    parts = [p for p in _REGION_SPLIT.split(text) if p]
    if len(parts) != 4:
        raise ValueError("检测区域需要 4 个数字，用逗号分隔：左, 上, 宽, 高。")
    try:
        left, top, width, height = (int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("检测区域的 4 项都必须是整数。") from exc
    if width <= 0 or height <= 0:
        raise ValueError("检测区域的宽和高必须大于 0。")
    return left, top, width, height


def format_region_text(left: int, top: int, width: int, height: int) -> str:
    return f"{int(left)}, {int(top)}, {int(width)}, {int(height)}"


def normalize_rect(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """由鼠标两次记录的任意对角坐标得到规范化的 (left, top, width, height)。"""
    left, right = sorted((int(x1), int(x2)))
    top, bottom = sorted((int(y1), int(y2)))
    return left, top, right - left, bottom - top


def clamp_score(score: float) -> float:
    if not math.isfinite(score):
        return 0.0
    return max(0.0, min(1.0, float(score)))


# ---------------------------------------------------------------------------
# 模板读取 / 匹配
# ---------------------------------------------------------------------------


def load_template(path: str | Path) -> TemplateImage:
    """读取一张图片为 RGB 模板。

    - 带透明通道的 png（比如截图工具抠的图）会铺在深色底上再转 RGB；
    - 不存在 / 损坏 / 不支持的文件会抛出带说明的异常。
    """
    from PIL import Image, UnidentifiedImageError

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到模板图片：{p}")
    try:
        with Image.open(p) as im:
            im.load()
            preset=im.info.get("StackOperator","")
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (24, 24, 24, 255))
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            else:
                rgb = im.convert("RGB")
            arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except UnidentifiedImageError as exc:
        raise ValueError(f"不是可识别的图片：{p.name}") from exc
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"模板图片太小或格式异常：{p.name}")
    result=TemplateImage(path=str(p), rgb=arr)
    if not result.has_signal:
        raise ValueError(f"模板为纯色、全透明或几乎没有可辨特征：{p.name}。请重新截取包含文字或图案的区域。")
    if preset in stack_cards.NAMES:
        result.stack_name=preset
        result.reduced=stack_cards.coarse(arr)
    return result


def load_templates(paths: Sequence[str | Path]) -> list[TemplateImage]:
    return [load_template(p) for p in paths]


def match_one(screen_rgb: np.ndarray, template: TemplateImage) -> MatchResult:
    """用归一化互相关 (TM_CCOEFF_NORMED) 找一张模板的最佳位置。"""
    if screen_rgb is None or not getattr(template,'has_signal',True):
        return MatchResult()
    sh, sw = screen_rgb.shape[:2]
    th, tw = template.height, template.width
    if th > sh or tw > sw:
        return MatchResult()
    result = cv2.matchTemplate(screen_rgb, template.rgb, cv2.TM_CCOEFF_NORMED)
    _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(result)
    score = float(max_v)
    if not math.isfinite(score):
        score = 0.0
    return MatchResult(score=score, x=int(max_l[0]), y=int(max_l[1]),
                       template_width=tw, template_height=th)


def purchase_template(template: TemplateImage, economy=False) -> TemplateImage:
    """Bind name and alliance crops without changing user images or reward templates."""
    if template.shop_text:
        return template
    key = shop_names.key_for(template.stack_name, template.rgb, economy)
    if not key:
        return template
    return TemplateImage(template.path, shop_names.load()[key],
                         stack_name=template.stack_name, shop_text=key)


def match_purchase(shot, template: TemplateImage, prepared=None) -> MatchResult:
    if not template.shop_text:
        return match_one(shot, template)
    if prepared is None:
        prepared = shop_names.prepare(shot, single=True)
    score, x, y, w, h = shop_names.search(prepared, template.shop_text)
    return MatchResult(score, x, y, template_width=w, template_height=h)


def best_match(screen_rgb: np.ndarray,
               templates: Sequence[TemplateImage], prepared=None) -> MatchResult:
    """在所有模板中取分数最高的一个。"""
    best = MatchResult()
    # One ranking pass may inspect multiple priority / affordability tiers.
    # Never take a cached match from an earlier frame into click verification.
    if prepared is None:
        prepared = {}
    if prepared.get('image') is not screen_rgb:
        prepared.clear()
        prepared['image'] = screen_rgb
    small = prepared.get('small')
    words = prepared.get('words')
    for idx, template in enumerate(templates):
        if not getattr(template,'has_signal',True):
            continue
        if template.shop_text:
            if words is None:
                words = prepared['words'] = shop_names.prepare(screen_rgb, single=len(templates)==1)
            r = match_purchase(screen_rgb, template, words)
        elif template.reduced is not None and screen_rgb is not None and min(screen_rgb.shape[:2])>=6:
            if small is None:
                small=prepared['small']=stack_cards.coarse(screen_rgb)
            score,x,y=stack_cards.search(screen_rgb,small,template.rgb,template.reduced)
            r=MatchResult(score,x,y,idx,template.width,template.height)
        else:
            r = match_one(screen_rgb, template)
        if r.score > best.score:
            r.template_index = idx
            best = r
    return best


def find_template_matches(screen_rgb: np.ndarray,
                          templates: Sequence[TemplateImage],
                          threshold: float = 0.0,
                          max_results: int = 8,
                          nms_radius: int = 24) -> list[MatchResult]:
    """找出所有分数 ≥ threshold 的匹配位置（非极大值抑制后按分数从高到低）。

    金币一次可能掉多枚，装备槽也可能有多枚并存；`best_match()` 只返回最高分，
    不够用来判断“拖完一枚以后还剩几枚”。这里对每个模板分别取多个峰值再合并。
    """
    if screen_rgb is None or not templates:
        return []
    candidates: list[MatchResult] = []
    for idx, template in enumerate(templates):
        if not getattr(template,'has_signal',True):
            continue
        if template.height > screen_rgb.shape[0] or template.width > screen_rgb.shape[1]:
            continue
        try:
            heat = cv2.matchTemplate(screen_rgb, template.rgb, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        for _ in range(max_results):
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(heat)
            score = float(max_v)
            if not math.isfinite(score) or score < threshold:
                break
            candidates.append(MatchResult(
                score=score, x=int(max_l[0]), y=int(max_l[1]), template_index=idx,
                template_width=template.width, template_height=template.height,
            ))
            px, py = int(max_l[0]), int(max_l[1])
            heat[max(0, py - nms_radius):py + nms_radius + 1,
                 max(0, px - nms_radius):px + nms_radius + 1] = -1.0

    chosen: list[MatchResult] = []
    for candidate in sorted(candidates, key=lambda r: r.score, reverse=True):
        cx, cy = candidate.center
        if any((cx - old.center[0]) ** 2 + (cy - old.center[1]) ** 2
               < nms_radius * nms_radius for old in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) >= max_results:
            break
    return chosen


def find_reward_option_centers(shot: np.ndarray) -> list[tuple[int, int]]:
    """在商店区域截图里找「精锐晋升奖励」的三个免费选项（0 费徽章）。

    奖励界面长得像商店，但只有右半边三个选项，每个右上角都有青绿色的 0。
    先按颜色找这些青绿色小数字，再要求它们组成**真实的奖励页布局**：
    恰好 3 个、都在画面上部靠右、在同一行且左右等距。普通商店里成排的绿色
    等阶小标（III 等）曾经被旧版“≥3 个同一行”条件误认成奖励页，导致默认
    点击最左边而乱买牌/死循环，所以这里宁可认不出，也不能把普通画面当奖励。
    返回按 x 从左到右排序的圆心（相对于 shot）。
    """
    if shot is None or shot.ndim != 3 or shot.shape[0] < 50 or shot.shape[1] < 200:
        return []
    # Only the price strip can contain a legal row. Keep enough margin for
    # the full height of an adjacent component plus both row tolerances.
    h,w=shot.shape[:2]
    if (600<=w<1100 or w>=1900) and 120<=h and 3.9<=w/h<=6.4:
        # Preserve the reference badge size for native small or very large
        # calibrations. Only normalize the strip, then return native pixels.
        top=shot[:min(h,round(h*125/279))]
        ref=cv2.resize(top,(1312,125),interpolation=cv2.INTER_AREA if w>1312 else cv2.INTER_LINEAR)
        row=_strict_reward_row(ref,279)
        return [(round(x*w/1312),round(y*h/279)) for x,y in row]
    return _strict_reward_row(shot,h)


def _strict_reward_row(shot,full_height):
    try:
        hsv = cv2.cvtColor(shot[:int(full_height*.22)+60], cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(
            hsv, np.array([60, 80, 80], dtype=np.uint8),
            np.array([82, 255, 255], dtype=np.uint8),
        )
        # Every accepted component has area >=130, width <=42 and a
        # rounded centre at or beyond 55% of the shop. The rightmost
        # centre is at least 22% of the shop further to the right.
        width=shot.shape[1]
        if (cv2.countNonZero(mask[:,max(0,int(width*.55)-42):]) < 390 or
                cv2.countNonZero(mask[:,max(0,int(width*.77)-43):]) < 130):
            return []
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    except cv2.error:
        return []
    dots: list[tuple[int, int]] = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        width = int(stats[i, cv2.CC_STAT_WIDTH])
        height = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 130 <= area <= 500 and 15 <= width <= 42 and 18 <= height <= 38:
            dots.append((int(round(float(centroids[i][0]))),
                         int(round(float(centroids[i][1])))))
    if len(dots) < 3:
        return []
    h, w = full_height, shot.shape[1]
    # 用不同的 y 值各试一行；必须恰好3个。4个（或更多）不在奖励页，直接不认。
    for _x, y in sorted(set(dots), key=lambda p: (p[1], p[0])):
        row = sorted(p for p in dots if abs(p[1] - y) <= 10)
        if len(row) != 3:
            continue
        xs = [p[0] for p in row]
        # 真实奖励三选一在商店区域右侧、靠近顶部；普通商店的等阶标多在下方队伍里。
        if xs[0] < w * 0.55 or xs[-1] > w * 0.995:
            continue
        if sum(p[1] for p in row) / 3.0 > h * 0.22:
            continue
        # 三张奖励卡等宽等距，徽章圆心也应近似等距；三个随机绿点不能凑巧蒙混过关。
        gap1 = xs[1] - xs[0]
        gap2 = xs[2] - xs[1]
        if abs(gap1 - gap2) > max(4, int(round((gap1 + gap2) / 2.0 * 0.04))):
            continue
        span = xs[2] - xs[0]
        if not (w * 0.22 <= span <= w * 0.42):
            continue
        return row
    return []


def glowing_reward(shop):
    """A gold reveal flash turns the three turquoise zeroes yellow-green.

    Check the price strip for three hollow zeroes first. During the reveal,
    require gold rims and both outer zeroes even if the pointer hides the middle.
    """
    if not isinstance(shop,np.ndarray) or shop.ndim!=3 or shop.shape[2]!=3:
        return False
    h,w=shop.shape[:2]
    if w<600 or h<120 or not 3.9<=w/h<=6.4:
        return False
    top=shop[:max(1,round(62*h/279))]
    if (w,h)!=(1312,279):
        top=cv2.resize(top,(1312,62),interpolation=cv2.INTER_AREA if w>1312 else cv2.INTER_LINEAR)
    band=cv2.cvtColor(top,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(band,(38,55,90),(89,255,255))
    # Fewer than three minimum-area digits must take the same reveal
    # fallback. Do not bypass that check when the middle zero is hidden.
    stats=(cv2.connectedComponentsWithStats(mask,8)[2][1:]
           if cv2.countNonZero(mask)>=375 else ())
    digits=[]
    for x,y,w,h,area in stats:
        if not (14<=w<=24 and 17<=h<=26 and 125<=area<=320):
            continue
        cx,cy=x+w//2,y+h//2
        if 14<=cy<=46 and not mask[cy-2:cy+3,cx-2:cx+3].any():
            digits.append((cx,cy))
    if len(digits)>=3:
        return (len(digits)==3 and max(y for x,y in digits)-min(y for x,y in digits)<=4
                and all(abs(x-expected)<=12 for (x,y),expected in zip(sorted(digits),(760,979,1198))))

    # Rising cards start below the strip. A pointer may hide the middle zero.
    # This fallback can only delay action. It must never supply option centres.
    left=_reveal_badge(shop,760)
    if left is None:
        return False
    right=_reveal_badge(shop,1198)
    if right is None or abs(left-right)>4:
        return False
    middle=_reveal_badge(shop,979,round((left+right)/2))
    return (middle is not None and max(left,middle,right)-min(left,middle,right)<=4
            and all(_reveal_badge(shop,x) is None for x in (542,323,104)))


def _reveal_badge(shop,x,occluded_y=None):
    """Find one hollow zero with a gold rim. Only the centre may be obscured."""
    h,w=shop.shape[:2]
    patch=shop[:round(124*h/279),round((x-30)*w/1312):round((x+30)*w/1312)]
    if patch.shape[:2]!=(124,60):
        patch=cv2.resize(patch,(60,124),interpolation=cv2.INTER_AREA if w>1312 else cv2.INTER_LINEAR)
    hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
    green=cv2.inRange(hsv,(33,40,90),(89,255,255))
    if cv2.countNonZero(green)<125 and occluded_y is None:
        return None
    gold=cv2.inRange(hsv,(9,110,90),(32,255,255))
    _,_,stats,_=cv2.connectedComponentsWithStats(green,8)
    for l,t,bw,bh,area in stats[1:]:
        if not (14<=bw<=24 and 17<=bh<=26 and 125<=area<=320):
            continue
        cx,cy=l+bw//2,t+bh//2
        if abs(cx-30)>4 or not 14<=cy<=111 or green[cy-2:cy+3,cx-2:cx+3].any():
            continue
        if all(cv2.countNonZero(gold[cy-10:cy+10,u:u+10])>=50 for u in (cx-25,cx+15)):
            return int(cy)
    if occluded_y is not None:
        y=occluded_y
        pointer=hsv[y-12:y+12,18:42]
        if (cv2.countNonZero(gold[y-10:y+10,5:15])>=35
                and cv2.countNonZero(cv2.inRange(pointer,(0,0,200),(179,50,255)))>=50
                and cv2.countNonZero(cv2.inRange(pointer,(0,0,0),(179,55,150)))>=50):
            return y
    return None


def reward_pending(shot):
    """Conservative action veto. Never use the flash detector to select a card."""
    return bool(find_reward_option_centers(shot)) or glowing_reward(shot)


def match_reward_options(shot: np.ndarray,
                         templates: Sequence[TemplateImage],
                         centers: Sequence[tuple[int, int]]) -> list[MatchResult]:
    """按零费标记间距分卡匹配。重复出现的排除对象必须逐张检出。"""
    import reward_stability as rewards
    results = [MatchResult() for _ in centers]
    if shot is None or not templates or len(centers) != 3:
        return results
    pitch = rewards.spacing(centers)
    if pitch <= 0 or not centers[0][0] < centers[1][0] < centers[2][0]:
        return results
    areas = rewards.cards(shot, centers)
    for idx, template in enumerate(templates):
        if not getattr(template,'has_signal',True):
            continue
        for rgb in rewards.variants(template.rgb, pitch):
            h, w = rgb.shape[:2]
            for k, (left, top, right, bottom) in enumerate(areas):
                # Include both face and name crops. The zero itself is shared.
                top = max(top, centers[k][1] + round(.1 * pitch) - h // 2)
                if right - left < w or bottom - top < h:
                    continue
                scores = cv2.matchTemplate(shot[top:bottom, left:right], rgb,
                                           cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                score = rewards.confirm_name(shot, rgb, x+left, y+top, centers[k], pitch, score)
                if math.isfinite(score) and score > results[k].score:
                    results[k] = MatchResult(score, x + left, y + top, idx, w, h)
    return results


def verify_same_match(first: MatchResult, check: MatchResult, threshold: float) -> bool:
    """命中前复核：复核图里是否还是第一次看到的那张牌。

    不只是看模板下标：刷新后卡牌有高亮/渐暗的落位光效，匹配分数会短暂从
    0.93 左右掉到 0.84 左右再消失。只要仍是同一个模板，允许比识别阈值低
    0.10 分以内的下降；换成别的模板，或分数再低就不是同一张了。
    """
    if first.template_index < 0 or check.template_index != first.template_index:
        return False
    return check.score >= max(0.0, float(threshold) - 0.10)


MONEY_DIGIT_SIZE = (24, 34)       # (宽, 高) —— 与内置 money_digits 模板一致
MONEY_DIGIT_MIN_MARGIN = 0.05     # 第一候选要比第二候选高出的最小分差


def _normalized_money_glyph(mask: np.ndarray) -> np.ndarray:
    """把二值数字字形缩到固定大小并做 z-score，返回一维 float32。"""
    z = cv2.resize(np.asarray(mask, dtype=np.float32), MONEY_DIGIT_SIZE,
                   interpolation=cv2.INTER_AREA)
    # Reuse the centered pixels for the population standard deviation.
    # Keep both reductions in float32, as in ndarray.mean() and std().
    count = np.float32(z.size)
    z -= z.sum() / count
    z /= float(np.sqrt((z*z).sum() / count)) + 1e-6
    return z.reshape(-1)


def load_money_digit_templates(paths: Sequence[str | Path]) -> np.ndarray:
    """读取 0~9 十张内置资金数字模板，返回归一化的 (10, 24*34) 数组。"""
    paths = list(paths)
    if len(paths) < 10:
        raise ValueError("资金数字模板需要 0~9 共10张。")
    templates: list[np.ndarray] = []
    from PIL import Image
    for digit in range(10):
        p = Path(paths[digit])
        if not p.is_file():
            raise FileNotFoundError(f"找不到资金数字模板：{p}")
        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32).copy()
        h, w = gray.shape[:2]
        if (w, h) != MONEY_DIGIT_SIZE:
            raise ValueError(
                f"资金数字模板「{p.name}」大小应为 {MONEY_DIGIT_SIZE[0]}x"
                f"{MONEY_DIGIT_SIZE[1]}，实际 {w}x{h}。"
            )
        templates.append(_normalized_money_glyph(gray))
    return np.stack(templates)


def _money_pass(light, cut, templates, threshold, *, skip_rail=False, glyph_scores=None):
    """Segment a whole row. A partial component must not silently drop a digit."""
    mask = (light >= cut).view(np.uint8)
    height, width = mask.shape
    boxes = []
    # Typically only one or two components. Use Python ints for box arithmetic.
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask, 8)[2][1:].tolist():
        if area < max(6, .01 * height**2):
            continue
        # The HUD border can outshine dim digits. Only ignore a separate,
        # thin strip across the outer edge, never a stroke joined to a digit.
        # Vertical padding may pick up a border even on a dark HUD.
        # Without a second channel only a solid, full-width edge is safe.
        if ((y == 0 or y+h == height) and w >= 6*h
                and ((skip_rail and w >= .75*width and h <= .14*height)
                     or (w == width and h <= .07*height and area == w*h))):
            continue
        if (h < max(10, height * .46) or w < 3 or not .17 <= w/h <= 1.05
                or not .09 <= area/(w*h) <= .88):
            return None
        boxes.append((x,y,w,h))
    if not 1 <= len(boxes) <= 4:
        return None
    boxes.sort()
    left,top,_,size = boxes[0]
    right = boxes[-1][0]+boxes[-1][2]
    if abs((left+right-width)/2) > max(3, .34*size):
        return None
    digits = []
    scores = []
    last = left
    for x,y,w,h in boxes:
        if (abs(y-top) > .18*size or abs(h-size) > .20*size
                or x-last > .58*size or x<last):
            return None
        last = x+w
        # The cut only locates the box. Its anti-aliased pixels are identical
        # at every cut of this one channel, so score each box just once.
        box = (x, y, w, h)
        match = glyph_scores.get(box) if glyph_scores is not None else None
        if match is None:
            glyph = _normalized_money_glyph(light[y:y+h, x:x+w])
            sims = templates @ glyph / glyph.size
            best = int(sims.argmax())
            score = float(sims[best])
            sims[best] = -np.inf
            match = best, score, score-float(sims.max())
            if glyph_scores is not None:
                glyph_scores[box] = match
        best, score, margin = match
        if score < threshold or margin < MONEY_DIGIT_MIN_MARGIN:
            return None
        digits.append(str(best))
        scores.append(score)
    if len(digits)>1 and digits[0]=='0':
        return None
    return int(''.join(digits)), min(scores)


def read_money_amount(shot: np.ndarray, digit_templates: np.ndarray,
                      digit_threshold: float = 0.80) -> Optional[tuple[int, float]]:
    """Use independent stroke boundaries and require agreement on the complete amount."""
    if (shot is None or getattr(shot, "ndim", 0) != 3 or shot.shape[0] < 10
            or shot.shape[1] < shot.shape[0] or shot.shape[2] != 3):
        return None
    templates = np.asarray(digit_templates, dtype=np.float32)
    if templates.shape != (10, MONEY_DIGIT_SIZE[0]*MONEY_DIGIT_SIZE[1]):
        return None
    if shot.dtype != np.uint8:
        return None
    small = shot.shape[0] < 23
    if small:
        shot = cv2.resize(shot,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    hue,sat,value = cv2.split(cv2.cvtColor(shot,cv2.COLOR_RGB2HSV))
    peak = int(value.max())
    base = float(np.median(value))
    gold = (hue>=12) & (hue<=39) & (sat>=60)
    gold_share = float(gold.mean())
    if peak < 95 or gold_share < .04:
        return None

    upper_green_cut = False

    def consensus(light, fractions, *, dual_channel=False, evidence=None, green=False):
        nonlocal upper_green_cut
        contrast = float(light.max())
        if contrast < 40:
            return None
        glyph_scores = {}
        votes = []
        for fraction in fractions:
            result = _money_pass(light, contrast*fraction, templates, digit_threshold,
                                 skip_rail=dual_channel, glyph_scores=glyph_scores)
            if result is not None:
                if evidence is not None:
                    evidence.append(result)
                if green and fraction == fractions[-1]:
                    upper_green_cut = True
                if votes and result[0] != votes[0][0]:
                    return None
                votes.append(result)
                center = fraction
        # A gold flash or fade can put the usable contrast range between
        # cuts. Require BOTH flanking cuts, still 8% apart, to match the
        # sole original reading. No retry for missing or conflicting votes.
        if dual_channel and len(votes) == 1:
            for fraction in (center - .04, center + .04):
                result = _money_pass(light, contrast*fraction, templates, digit_threshold,
                                     skip_rail=True, glyph_scores=glyph_scores)
                if result is None:
                    if evidence is None:
                        return None
                    continue
                if evidence is not None:
                    evidence.append(result)
                if result[0] != votes[0][0]:
                    return None
                votes.append(result)
            if len(votes) != 3:
                return None
        if len(votes)<2:
            return None
        return votes[0][0], min(v[1] for v in votes)

    # A passing gold band may clip the bright strokes before the median
    # crosses 165. Keep the usual fast path, then let both color channels
    # confirm a failed reading only for a bright, mostly gold field.
    bright_band = not small and peak >= 220 and gold_share >= .75
    evidence = [] if bright_band or (small and base >= 165) else None
    dark_anchor = None
    if peak>=150 and base<165:
        light = np.where(gold, np.maximum(value.astype(np.float32)-base,0),0)
        result = consensus(light, (.44, .60, .73), evidence=evidence)
        if result is not None or not bright_band or len(evidence) > 1:
            # A blue plane stuck at the background brightness can leave
            # a convincing partial gold mask. Pure gold may have zero blue.
            if (result is not None and 0 < base < 100 and shot[0, 0, 2] >= base
                    and np.ptp(shot[:, :, 2]) == 0):
                return None
            return result
        if base < 100 and evidence:
            dark_anchor = light

    # Under a gold flash, red is clipped; under a fade, blue loses contrast.
    # Require agreement from both usable channels at multiple stroke boundaries.
    if gold_share < .30:
        return None
    channels = (1,2) if base>=165 or bright_band else (0,1)
    cuts = (.32, .40, .48, .56, .64, .72, .80)
    matches = []
    clipped = False
    for channel in channels:
        plane = shot[:,:,channel].astype(np.float32)
        # Dark red strokes have a narrower usable range. Stagger the cuts
        # across channels while keeping every pair of cuts at least 8% apart.
        fractions = (.36, .44, .52, .60, .68, .76) if channel == 0 else cuts
        light = np.maximum(plane-np.median(plane),0)
        if evidence is not None and light.max() < 40:
            return None
        previous = len(evidence) if bright_band else 0
        result = consensus(light, fractions, dual_channel=True, evidence=evidence,
                           green=channel == 1)
        if result is None:
            if evidence is None:
                return None
            if bright_band and len(evidence) != previous:
                # Never accept a one-sided vote. At the green channel's upper
                # cut a saturated stroke may have moved outside the normal
                # sweep. Finish both channels, then require a new paired fit.
                if not upper_green_cut or base < 185:
                    return None
                clipped = True
            if channel == 1:
                dark_anchor = None
        else:
            matches.append(result)
    if bright_band and any(v[0] != evidence[0][0] for v in evidence):
        return None
    if bright_band and (clipped or not matches):
        if base < 185 or (not clipped and evidence):
            return None
        glyphs = templates.reshape(10, *MONEY_DIGIT_SIZE[::-1])
        return fund_glare.read_pair(shot, glyphs, digit_threshold, evidence)
    if len(matches) == 2:
        if matches[0][0] != matches[1][0]:
            return None
        return matches[0][0], min(m[1] for m in (evidence or matches))

    # A diagonal flash can light one side of a label much more than
    # the other. Retain the raw votes as a veto. Never infer a number from
    # corrected pixels alone, or compensate for a missing color channel.
    if not evidence or len({value for value, _ in evidence}) != 1:
        return None
    value = evidence[0][0]
    window = 2*round(shot.shape[0]/5) + 1
    for channel in channels:
        plane = shot[:, :, channel].astype(np.float32)
        # Replicate the crop edge rather than reflecting a digit into the background.
        local = plane - .5*cv2.blur(plane, (window, window), borderType=cv2.BORDER_REPLICATE)
        extra = [] if bright_band and (base >= 185 or dark_anchor is not None) else None
        result = consensus(np.maximum(local-np.median(local), 0), cuts,
                           dual_channel=True, evidence=extra)
        if result is None:
            if extra is None or any(v[0] != value for v in extra):
                return None
            if dark_anchor is not None:
                # On a dark background the blue channel can be dominated by
                # compression noise. Keep the green confirmation and demand
                # the centre and BOTH flanks on the original mask and red.
                if channel != 2 or extra or not 10 <= value <= 99:
                    return None
                # Blue may be too weak to read on its own. Each half must
                # nevertheless carry the same strokes as the red channel.
                for half in np.array_split(shot, 2, axis=1):
                    blue = half[:, :, 2]
                    if np.ptp(blue) < 40:
                        return None
                    similarity = cv2.matchTemplate(half[:, :, 0], blue, cv2.TM_CCOEFF_NORMED)
                    if similarity[0, 0] < .40 or not np.isfinite(similarity[0, 0]):
                        return None
                red = shot[:, :, 0].astype(np.float32)
                red = np.maximum(red - np.median(red), 0)
                evidence.extend(extra)
                for plane in (dark_anchor, red):
                    for frac in (.56, .60, .64):
                        hit = _money_pass(plane, float(plane.max()) * frac, templates, digit_threshold)
                        if hit is None or hit[0] != value:
                            return None
                        evidence.append(hit)
                return value, min(v[1] for v in evidence)
            return _diagonal_funds(shot, templates, digit_threshold, evidence + extra)
        if result[0] != value:
            return None
        evidence.append(result)
    return value, min(score for _, score in evidence)


def _diagonal_funds(shot, templates, threshold, evidence):
    """Resolve a diagonal flash with finer raw cuts and separate local confirmation.

    Only reached after one raw channel passed and the other had no votes.
    A conflicting or incomplete original flanking check has already stopped.
    """
    amount = evidence[0][0]
    score = min(item[1] for item in evidence)
    window = 2 * round(shot.shape[0] / 5) + 1
    for corrected in (False, True):
        for channel in (1, 2):
            plane = shot[:, :, channel].astype(np.float32)
            if corrected:
                local = cv2.blur(plane, (window, window), borderType=cv2.BORDER_REPLICATE)
                plane -= .35 * local
            light = np.maximum(plane - np.median(plane), 0)
            contrast = float(light.max())
            if contrast < 40:
                return None
            cache = {}
            votes = 0
            for pct in (range(32, 81, 4) if corrected else range(28, 85, 4)):
                hit = _money_pass(light, contrast * (pct / 100), templates, threshold,
                                  skip_rail=True, glyph_scores=cache)
                if hit is None:
                    continue
                if hit[0] != amount:
                    return None
                score = min(score, hit[1])
                votes += 1
            if votes < (3 if corrected else 1):
                return None
    return amount, score


def read_funds(backend, bbox, follow, templates, threshold):
    frame=regions.money_chip(backend.grab,bbox,follow)
    got=read_money_amount(frame,templates,threshold)
    if (got is None and isinstance(backend,viewport.Scaled)
            and backend.actual!=backend.reference):
        # A second pass in native pixels avoids fractional resampling of thin digits.
        # Apply padding in calibration coordinates once per attempt. Rounding
        # widths and padding separately can move a raw edge outside the client.
        chip=regions.money_chip(backend.grab_native,bbox,follow)
        got=read_money_amount(chip,templates,threshold)
    return got


def find_sell_button_center(screen_rgb: np.ndarray, target_x: int, target_y: int
                             ) -> Optional[tuple[int, int]]:
    """在已选中干员的画面里找黄色“出售”按钮的中心（与截图同一坐标）。

    键盘 X 在部分输入法/焦点状态下不好使，点屏幕上的黄色出售按钮更可靠。
    只在所选干员周围找，取最大的黄色色块，避免把场上其它黄色元素当按钮。
    """
    if screen_rgb is None or screen_rgb.ndim != 3:
        return None
    height, width = screen_rgb.shape[:2]
    x1, x2 = max(0, target_x - 220), min(width, target_x + 220)
    y1, y2 = max(0, target_y - 320), min(height, target_y - 60)
    if x2 <= x1 or y2 <= y1:
        return None
    try:
        roi = screen_rgb[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(
            hsv, np.array([15, 120, 110], dtype=np.uint8),
            np.array([36, 255, 255], dtype=np.uint8),
        )
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    except cv2.error:
        return None
    if count <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[idx, cv2.CC_STAT_AREA]) < 1500:
        return None
    bx, by = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
    bw, bh = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
    if bw < 80 or bh < 60:
        return None
    return x1 + bx + bw // 2, y1 + by + bh // 2


# ---------------------------------------------------------------------------
# 干员本体（备战区）特征匹配
# ---------------------------------------------------------------------------


@dataclass
class BodyTemplate:
    """备战区里的干员本体会做待机动画，普通模板匹配同一张图在相邻帧会掉到 ~0.5。

    因此本体模板改用 SIFT 特征点 + RANSAC 单应性：同一张本体模板在不同动画帧
    仍能有十个左右的内点，而不是只在截取时的那一帧匹配。
    """

    path: str
    points: np.ndarray
    descriptors: np.ndarray
    width: int
    height: int
    model_index: int | None = None


@dataclass
class BodyMatch:
    inliers: int = 0
    matches: int = 0
    x: int = 0
    y: int = 0
    center: tuple[int,int] | None = None


def load_body_template(path: str | Path) -> BodyTemplate:
    """读取一张干员本体图片并预先计算 SIFT 特征。"""
    img = load_template(path)
    index = prts_catalog.model_index(path)
    if index is not None:
        points, descriptors = prts_catalog.poses(index)[0]
        return BodyTemplate(str(path), points, descriptors, img.width, img.height, index)
    gray = cv2.cvtColor(img.rgb, cv2.COLOR_RGB2GRAY)
    try:
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(gray, None)
    except Exception as exc:  # SIFT 不可用时给出明确提示，而不是在匹配时神秘报错
        raise ValueError(f"当前 OpenCV 无法使用 SIFT：{exc}") from exc
    if descriptors is None or len(keypoints) < 4:
        raise ValueError(
            f"干员本体模板「{Path(path).name}」特征点太少，无法用于识别。"
            "请在备战区截取干员本体（头像/上半身），不要只框空白或纯色区域。"
        )
    points = np.float32([kp.pt for kp in keypoints])
    return BodyTemplate(
        path=str(path), points=points, descriptors=descriptors,
        width=img.width, height=img.height,
    )


def find_body_match(screen_rgb: np.ndarray, body: BodyTemplate,
                    min_inliers: int = 8) -> BodyMatch:
    """在备战区截图里找本体模板，返回 RANSAC 内点最多的位置（中心像素坐标）。"""
    if screen_rgb is None or body.descriptors is None or len(body.descriptors) == 0:
        return BodyMatch()
    h, w = screen_rgb.shape[:2]
    if h < 2 or w < 2:
        return BodyMatch()
    try:
        gray = cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2GRAY)
        if body.model_index is not None:
            result = prts_catalog.match(gray, body.model_index, min_inliers)
            return BodyMatch(*result) if result else BodyMatch()
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 4:
            return BodyMatch()
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(body.descriptors, descriptors, k=2)
    except cv2.error:
        return BodyMatch()

    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < max(4, int(min_inliers)):
        return BodyMatch(matches=len(good))

    src = body.points[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = np.float32([keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    except cv2.error:
        return BodyMatch(matches=len(good))
    if homography is None or mask is None:
        return BodyMatch(matches=len(good))
    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    if inliers < max(4, int(min_inliers)):
        return BodyMatch(inliers=inliers, matches=len(good))

    pts = dst.reshape(-1, 2)[inlier_mask]
    cx, cy = np.median(pts, axis=0)
    xi, yi = int(round(float(cx))), int(round(float(cy)))
    if not (0 <= xi < w and 0 <= yi < h):
        return BodyMatch(inliers=inliers, matches=len(good))
    # A cropped face is not a full body. Project a centre only for tall body templates.
    center = None
    if body.height >= 85 and body.height >= body.width*.85:
        affine,_ = cv2.estimateAffinePartial2D(src[inlier_mask],dst[inlier_mask],method=cv2.LMEDS)
        if affine is not None and .45<affine[0,0]<2.2 and abs(affine[1,0])<.3:
            mx,my = np.rint(affine @ [body.width/2,body.height/2,1]).astype(int)
            if 0<=mx<w and 0<=my<h and abs(mx-xi)<45 and abs(my-yi)<60:
                center = (int(mx),int(my))
    return BodyMatch(inliers=inliers, matches=len(good), x=xi, y=yi, center=center)


# ---------------------------------------------------------------------------
# 后端接口（Windows 实现见 winapi.py）
# ---------------------------------------------------------------------------


class Backend(Protocol):
    def grab(self, bbox: tuple[int, int, int, int]) -> np.ndarray:
        ...

    def click(self, x: int, y: int) -> None:
        ...

    def drag(self, x1: int, y1: int, x2: int, y2: int, **options) -> None:
        ...

    def key_tap(self, vk: int) -> None:
        ...

    def cursor_pos(self) -> tuple[int, int]:
        ...

    def client_origin(self, title_substring: str) -> Optional[tuple[int, int]]:
        ...

    def client_size(self, title_substring: str) -> Optional[tuple[int, int]]:
        ...

    def is_foreground(self, title_substring: str) -> bool:
        ...


# ---------------------------------------------------------------------------
# 调度引擎
# ---------------------------------------------------------------------------


class Engine(threading.Thread):
    """后台工作线程：连续点击基准点 + 定时识别 + 命中时点击匹配中心。

    事件回调（log_callback）都在工作线程里调用，GUI 应该把它们放进线程安全
    的队列，再在主线程里更新界面。
    """

    def __init__(self, config: ClickerConfig, backend: Backend, *,
                 log_callback: Optional[Callable[[str], None]] = None,
                 finished_callback: Optional[Callable[[], None]] = None,
                 name: str = "auto-clicker-engine"):
        super().__init__(name=name, daemon=True)
        self.config = config.clone()
        self.backend = backend
        self.state = EngineState()
        self._log_callback = log_callback
        self._finished_callback = finished_callback
        self._stop_event = threading.Event()
        self.front_library = None
        self.diagnostic_root = None
        self.latest_report = None
        self._episode = None
        self._purchase = None
        self._requested_reason = ""
        self._state_lock = threading.Lock()
        self._fund_guard=fund_guard.FundGuard()
        self._coin_digits=None
        self.session=None
        self.bench_status=()
        self.recorder=None
        self.metrics=runtime_metrics.RuntimeMetrics()
        self.speed=adaptive_speed.Controller((self.config.strategy or {}).get('speed_mode','manual')
                                            if isinstance(self.config.strategy,dict) else 'manual', self._log)

    def _transaction(self, action, *, capture=False):
        self.metrics.update(busy=True)
        if self.recorder is not None:
            if capture:
                self.recorder.capture(action)
            else:
                self.recorder.action(action)

    def _coin_confirmed(self,released,delay):
        self.speed.observe('coin', time.perf_counter()-released, waited=delay)
        if self.recorder is not None:
            self.recorder.action('确认已消耗金币')

    def _update_metrics(self, **kwargs):
        session=self.session
        if session is not None:
            self.metrics.update(stats=session.stats,pacts=session.progress.values,
                                mode=session.mode,**kwargs)
            for message in self.metrics.health():
                self._log('健康警告：'+message)

    def _idle_recheck(self,safe,layout,exc,frame=None):
        self.metrics.result(False,str(exc))
        if self._stop_event.is_set() or not safe.recover(layout,exc,frame):
            return False
        self.speed.anomaly('重新确认商店')
        return True

    # ---- 线程安全的控制 / 快照 ----
    def request_stop(self, reason: str = "用户停止") -> None:
        self._requested_reason = reason
        self._stop_event.set()

    def snapshot(self) -> EngineState:
        with self._state_lock:
            return EngineState(**self.state.__dict__)

    def _log(self, message: str) -> None:
        if self._log_callback:
            try:
                self._log_callback(message)
            except Exception:
                pass

    def _diagnostic_step(self, label, action, *args):
        # Secondary failures during shutdown must not replace the transaction error
        # or prevent other observers, the GUI and input bindings from being released.
        try:
            action(*args)
        except Exception as error:
            self._log(f"{label}失败：{error}")

    def _set(self, **kwargs) -> None:
        with self._state_lock:
            for k, v in kwargs.items():
                setattr(self.state, k, v)

    # ---- 几何计算 ----
    def screen_geometry(self) -> tuple[tuple[int, int, int, int], tuple[int, int], tuple[int, int]]:
        """返回 (屏幕上的检测区域, 屏幕上的连点位置, 当前窗口原点)。"""
        cfg = self.config
        if cfg.relative_to_window:
            origin = self.backend.client_origin(cfg.target_window)
            if origin is None:
                raise RuntimeError(
                    f"找不到标题包含「{cfg.target_window}」的窗口，"
                    "请确认游戏已打开并且没有最小化。"
                )
        else:
            origin = (0, 0)
        r = cfg.region_tuple()
        if r is None or cfg.click_x is None or cfg.click_y is None:
            raise ValueError("配置不完整。")
        region = (origin[0] + r[0], origin[1] + r[1], r[2], r[3])
        base = (origin[0] + int(cfg.click_x), origin[1] + int(cfg.click_y))
        return region, base, origin

    def _read_money(self, cfg: ClickerConfig,
                    digit_templates: np.ndarray, frame=None) -> Optional[tuple[int, float]]:
        """截取「资金数字区域」并读数；只会在有高匹配候选时按需调用。"""
        mr = cfg.money_region_tuple()
        if mr is None:
            return None
        _region, _base, origin = self.screen_geometry()
        bbox = (origin[0] + mr[0], origin[1] + mr[1], mr[2], mr[3])
        # The two settled shop frames are distinct captures. Reuse their
        # independent digit readings, never the same pixels for both votes.
        if frame is not None and frame.prior is not None:
            prior,frame.prior=frame.prior,None
            if prior is not frame:
                previous=read_funds(prior,bbox,cfg.follow_money_digits,digit_templates,cfg.money_digit_threshold)
                self._fund_guard.check(previous)
        for attempt in range(3):
            source=frame if attempt==0 and frame is not None else self.backend
            raw=read_funds(source,bbox,cfg.follow_money_digits,digit_templates,cfg.money_digit_threshold)
            got=self._fund_guard.check(raw)
            if got is not None:
                if self.session:
                    self.metrics.update(funds=got[0],mode=getattr(self.session,'mode','常规'))
                return got
            if attempt<2 and self._stop_event.wait(.06):break
        if self.session:
            self.session.stats['资金异常']+=1
            self.session.log_error('资金无法确认','资金')
        return None

    def _adjust_coin_target_after_zoom(self, cfg: ClickerConfig, body: BodyTemplate,
                                       target_x: int, target_y: int, *, fast=False,
                                       drag_frame=None, history=None) -> tuple[int, int]:
        """依据当前拖动帧核对本体。上一次定位只能缩小取景范围，不能替代识别。"""
        title = cfg.target_window
        origin = self.backend.client_origin(title)
        size = self.backend.client_size(title)
        if not origin or not size or min(size) <= 0 or body is None:
            raise RuntimeError("拖动时窗口或本体模板不可用，已取消投币。")

        def guard():
            if self._stop_event.is_set():
                raise InterruptedError("已停止拖动。")
            if (not self.backend.is_foreground(title) or self.backend.client_origin(title) != origin
                    or self.backend.client_size(title) != size):
                raise RuntimeError("拖动中窗口变化或失焦，未继续移动鼠标。")

        width, height = size
        sx, sy = width / 1920, height / 1080
        x, y = target_x - origin[0], target_y - origin[1]
        if not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("金币目标超出窗口，未继续拖动。")
        zoom = float(cfg.coin_zoom_scale)
        px = width / 2 + (x - width / 2) * zoom
        py = y * zoom + (zoom - 1) * 25 * sy
        # 仅在本批同一窗口、标定、模板和目标位置上复用已验证的中心。
        key = (title, origin, size, id(body), x, y, zoom)
        previous = history.pop(key, None) if history is not None else None
        # 四点刚好可以确定单应性，不能排除相邻同色干员的偶然匹配。
        minimum = max(6, cfg.sell_min_inliers)
        for attempt in range(6):
            if attempt and self._stop_event.wait(.06):
                raise InterruptedError("已停止拖动。")
            guard()
            # 首帧就是本次确认币名和红色销毁标志的截图。重试需重新核对两项。
            frame = drag_frame if not attempt else None
            if frame is None:
                box = (*origin, *size)
                frame = viewport.shop_grab(self.backend, box) if fast else self.backend.grab(box)
            guard()
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.shape != (height, width, 3)):
                raise RuntimeError("拖动时本体截图不完整，已停止。")
            if (attempt or drag_frame is None) and not all(coin_feedback.check(frame)):
                raise RuntimeError("拖动复核时币名或销毁标志消失，已取消投币。")

            if previous and not attempt:
                cx, cy = previous
                rx, ry = 86, 111
            else:
                cx, cy = px, py
                rx, ry = (112, 150) if not attempt else (145, 185)
            left, right = max(0, round(cx - rx*sx)), min(width, round(cx + rx*sx))
            top, bottom = max(0, round(cy - ry*sy)), min(height, round(cy + ry*sy))
            if right <= left or bottom <= top:
                raise RuntimeError("放大后的干员位置超出游戏窗口，已取消投币。")
            crop = frame[top:bottom, left:right]
            # 高分辨率仅缩小局部取景，让特征投影的像素误差仍以 1080p 为准。
            if sy > 1:
                crop = cv2.resize(crop, (max(1, round(crop.shape[1]/sx)),
                                         max(1, round(crop.shape[0]/sy))),
                                  interpolation=cv2.INTER_AREA)
            refined = find_body_match(crop, body, minimum)
            guard()
            if refined.inliers < minimum:
                continue
            dx, dy = refined.center or (refined.x, refined.y)
            rh, rw = crop.shape[:2]
            if not (0 <= dx < rw and 0 <= dy < rh):
                continue
            nx = left + round(dx * (right-left) / rw)
            ny = top + round(dy * (bottom-top) / rh)
            # 参考备战格间距约 121 像素。即便扩框后找到同名邻格也不能跨格。
            if abs(nx - px) > 60 * sx or abs(ny - py) > 100 * sy:
                continue
            if zoom > 1.02 and ny - y < max(20 * sy, .75 * (py - y)):
                continue
            if history is not None:
                history[key] = (nx, ny)
            # 原落点偏移相对上半身。全身投影和图鉴模板给的是躯干中心。
            if refined.center is not None or body.model_index is not None:
                ny -= round(30 * sy)
            result = origin[0] + nx, origin[1] + ny
            self._log(f"拖动时重新确认干员本体，内点 {refined.inliers}，落点基准 {result}。")
            return result
        raise RuntimeError("放大后未在目标格确认干员本体，已停止拖动，未继续出售。")

    def _use_equipment_coins(self, cfg: ClickerConfig, coin_templates: Sequence[TemplateImage],
                             target_x: int, target_y: int, body: BodyTemplate, *, promoted=False, economy=False, settlement=None) -> bool:
        """从装备槽区域找到盟约之币，逐个拖到刚买的干员身上。

        已核对的精锐可在确认没有可用金币后继续出售。拖动失败或状态不明仍停止。
        False 表示用户请求停止。
        """
        if self._stop_event.is_set():
            return False
        title=cfg.target_window
        fixed_origin=self.backend.client_origin(title)
        fixed_size=self.backend.client_size(title)
        def guard_window():
            if (not fixed_origin or not fixed_size or not self.backend.is_foreground(title)
                    or self.backend.client_origin(title)!=fixed_origin or self.backend.client_size(title)!=fixed_size):
                raise RuntimeError("金币操作期间窗口变化或失焦，未继续出售。")

        guard_window()
        coin_layout=None
        if body is not None and (slot_protection.indices(cfg) or getattr(self.session,'protected',None)):
            coin_layout=self._reward_layout(cfg)
            coin_slot=slot_protection.slot_at(coin_layout,target_x,target_y)
            slot_protection.require_unprotected(cfg,coin_slot,'投币',self.session)
        fast=bool(cfg.coin_fast_drag) and self.speed.level!='safe'
        zoom_history={}
        next_approach = None
        cr=cfg.coin_region_tuple()
        if cr is None:
            raise RuntimeError("买后自动用金币缺少装备槽区域。")
        _region, _base, origin = self.screen_geometry()
        bbox=(origin[0]+cr[0],origin[1]+cr[1],cr[2],cr[3])
        def capture_strip():
            guard_window()
            shot=viewport.shop_grab(self.backend,bbox) if fast else self.backend.grab(bbox)
            if shot.shape[:2]!=(bbox[3],bbox[2]):
                raise RuntimeError("装备栏截图不完整，未继续投币。")
            return shot

        def capture():
            results = coin_vision.locate(capture_strip(), coin_templates, cfg.coin_match_threshold)
            return [(bbox[0]+x, bbox[1]+y, score) for x,y,score in results]

        scan=None
        def locate(selected=None):
            nonlocal scan
            if economy and (settlement is None or selected is not None):
                try:
                    scan=coin_passive.scan(capture_strip,coin_templates,cfg.coin_match_threshold,
                                           self._stop_event.wait,selected=selected,recover=settlement is None,
                                           quick=fast and settlement is None and selected is None)
                except InterruptedError:
                    if self._stop_event.is_set():
                        return []
                    raise
                return [(bbox[0]+x,bbox[1]+y,s) for x,y,s in scan.points]
            previous = capture()
            for _ in range(5):
                if self._stop_event.wait(.08):
                    return []
                now = capture()
                radius = max(6, cfg.coin_region_width*.032)
                if len(previous)==len(now) and all(
                    any(math.hypot(x-a,y-b) < radius for a,b,_ in previous) for x,y,_ in now
                ):
                    return now
                previous = now
            raise RuntimeError("装备栏多次检测不一致，已取消操作，未出售。")

        def balance_on(rgb):
            # Independent check only. Do not update FundGuard before the drag succeeds.
            if self._coin_digits is None or not cfg.relative_to_window or not cfg.money_region_tuple():
                return None
            x,y,w,h=regions.money_capture_box(cfg.money_region_tuple(),cfg.follow_money_digits)
            if x<0 or y<0 or x+w>rgb.shape[1] or y+h>rgb.shape[0]:
                return None
            result=read_money_amount(rgb[y:y+h,x:x+w], self._coin_digits, cfg.money_digit_threshold)
            return result[0] if result else None

        before_money = None
        prior_credit = None
        retry_slot = None
        def feedback(remember=False,dragging=False,receipt=None):
            nonlocal before_money
            guard_window()
            box=(*fixed_origin,*fixed_size)
            rgb=viewport.shop_grab(self.backend,box) if fast else self.backend.grab(box)
            guard_window()
            if rgb.shape[:2]!=fixed_size[::-1]:
                raise RuntimeError("金币反馈截图不完整，未继续投币。")
            if remember:
                amount=balance_on(rgb)
                if retry_slot is not None:
                    # Do not retry from an old pair of strip crops. Recheck
                    # the same slot and the balance on the actual input frame.
                    if self._coin_digits is not None and (before_money is None or amount!=before_money):
                        raise RuntimeError('原格仍有金币，但资金变化或到账不明，未重复投放。')
                    x,y,w,h=bbox
                    x-=fixed_origin[0]
                    y-=fixed_origin[1]
                    strip=rgb[y:y+h,x:x+w]
                    if (strip.shape[:2]!=(h,w) or not any(int(px*5//w)==retry_slot
                            for px,_,_ in coin_vision.locate(strip,coin_templates,cfg.coin_match_threshold))):
                        raise RuntimeError('重试前装备格已变化，未重复投放。')
                # A late previous payout is not evidence for the next coin.
                # Use the existing post-release and pre-drag shop frames, not
                # an extra wait on every visible coin. Floor evidence remains valid.
                before_money=amount if prior_credit is None or prior_credit.observe(amount) else None
            if receipt is not None and receipt.base is not None:
                receipt.observe(balance_on(rgb))
            if self.recorder is not None:
                self.recorder.frame(rgb, '拖动中' if dragging else '')
            if dragging:
                return (*coin_feedback.check(rgb),rgb)
            active = coin_feedback.interaction(rgb)
            # The equipment crop can keep matching coins while a unit detail
            # panel shifts the board. Verify the same full frame before input.
            if not any(active) and shop_recovery.state(rgb) != 'normal':
                raise RuntimeError("金币核验时商店未恢复或镜头正在移动，已暂停操作。")
            if remember and scan and scan.early and not any(active):
                # An early pair only nominates a candidate. Check the same
                # fresh full frame as the shop/drag guard immediately before use.
                x,y=bbox[0]-fixed_origin[0],bbox[1]-fixed_origin[1]
                w,h=bbox[2:]
                if (x<0 or y<0 or x+w>rgb.shape[1] or y+h>rgb.shape[0]
                        or not coin_passive.confirm_start(rgb[y:y+h,x:x+w],scan.points,
                                                         coin_templates,cfg.coin_match_threshold)):
                    raise RuntimeError("拿取前装备栏金币数量或位置变化，已暂停操作。")
            return active

        def last_slot_empty(cx, cy,remaining=frozenset()):
            """Two independent normal shop frames after the strip first became empty."""
            nonlocal prior_credit
            guard_window()
            title = cfg.target_window
            origin = self.backend.client_origin(title)
            size = self.backend.client_size(title)
            if not origin or not size:
                raise RuntimeError("金币确认期间窗口不可用，未继续出售。")
            left, top, width, height = cfg.coin_region_tuple()
            if not cfg.relative_to_window:
                left -= origin[0]
                top -= origin[1]
            slot = int((cx-origin[0]-left)*5//width)
            if (slot not in range(5) or not top <= cy-origin[1] < top+height
                    or left<0 or top<0 or left+width>size[0] or top+height>size[1]):
                return False

            def guard():
                if (not self.backend.is_foreground(title)
                        or self.backend.client_origin(title)!=origin
                        or self.backend.client_size(title)!=size):
                    raise RuntimeError("金币确认期间窗口变化或失焦，未继续出售。")

            previous = None
            unit_step=(prior_credit is not None and prior_credit.base is not None
                       and before_money==prior_credit.base+1)
            credit=coin_credit.Credit(before_money,after_unit=unit_step)
            for wait in credit.waits():
                if self._stop_event.is_set() or (wait and self._stop_event.wait(wait)) or self._stop_at_corner(cfg):
                    return False
                guard()
                rgb = viewport.shop_grab(self.backend, (*origin,*size))
                guard()
                if rgb.shape[:2] != size[::-1] or shop_recovery.state(rgb) != 'normal':
                    previous=None
                    credit.reset()
                    continue
                strip = rgb[top:top+height,left:left+width]
                current = coin_decision.inspect(strip,coin_templates,cfg.coin_match_threshold)
                if {i for i,(_,hit,_) in enumerate(current) if hit is not None}!=remaining:
                    return False
                # Only a verified drag followed by two consistent shop frames
                # can use a matching balance change to resolve an obscured cell.
                paid = before_money is not None and credit.observe(balance_on(rgb))
                if previous is not None:
                    empty=coin_decision.compare(previous,current,width)[slot].status=='empty'
                    if empty or paid:
                        guard()
                        if self._stop_event.is_set() or self._stop_at_corner(cfg):
                            return False
                        prior_credit=credit
                        return True
                previous = current
            # The regular delayed check still applies to an obscured, unreadable cell.
            if previous is None:
                raise RuntimeError("松手后商店未恢复，未确认金币消耗，已暂停出售。")
            if credit.extended:
                # A second complete timeout would recheck the same old money
                # for another two seconds, with no new release to distinguish.
                raise RuntimeError("金币持续被遮挡，未确认空格或到账，已暂停出售。")
            return False

        def slots(points):
            return {int((x-bbox[0])*5//bbox[2]) for x,_,_ in points}

        def watch_release(slot):
            """Observe a delayed drop passively before authorising a retry."""
            after=locate(slot)
            if slot not in slots(after):
                return after
            # Keep paired checks for the first second. Under sustained lag,
            # single grabs can only defer work. Any disappearance or retry
            # still requires a fresh pair of independent samples.
            checks=(.10,)*6+(.20,)*7
            for index,pause in enumerate(checks):
                if self._stop_event.wait(pause) or self._stop_at_corner(cfg):
                    return []
                if time.perf_counter()>=deadline:
                    raise RuntimeError('金币松手等待超时，未重复投放。')
                if 6<=index<len(checks)-1 and slot in slots(capture()):
                    continue
                after=locate(slot)
                if slot not in slots(after):
                    break
            return after

        # 录屏里玩家实际把金币放到干员脚边/下半身，放到上半身 SIFT 中心点
        # 游戏不认。所以先按向下偏移的落点试，失败再换几个稍高/稍低的位置。
        offsets: list[int] = []
        for value in (cfg.coin_drop_offset_y, cfg.coin_drop_offset_y - 40,
                      cfg.coin_drop_offset_y + 35, 0, 45, 70, 120):
            if cfg.coin_drop_offset_y==90:
                value=round(value*fixed_size[1]/1080)
            if value not in offsets:
                offsets.append(value)
        offset_index = 0
        used = 0
        probe = None
        pending = {}
        first = None
        if economy and settlement is None:
            # Ordinary purchases and sales use visible coins without opening equipment.
            first = locate()
            if self._stop_event.is_set():
                return False
            if not first:
                if any(feedback()):
                    raise RuntimeError("装备详情仍未关闭，已暂停金币操作。")
                if scan and scan.uncertain:
                    self._log("经济组暂未看到可拖用的金币，遮挡格留到切组复核。")
                else:
                    self._log("经济组未检测到可用金币，跳过拖用。")
                return True
        elif settlement is not None:
            hidden = set()
            try:
                probe = coin_probe.Probe(self.backend,cfg,self._stop_event,self._log,
                                         stop_at_corner=lambda:self._stop_at_corner(cfg))
                x,y,w,h = probe.box
                def strip():
                    probe.guard()
                    return self.backend.grab(probe.box)
                def position(decision):
                    if not decision.point:
                        return None
                    dx,dy,score=decision.point
                    return x+dx,y+dy,score

                # Exactly one pass. A drag or sale retry must never re-open a slot.
                decisions=coin_decision.scan(strip,coin_templates,cfg.coin_match_threshold,self._stop_event.wait)
                checks=sum(d.status=='check' for d in decisions)
                self._log(f"切组核验一次：{5-checks} 格结果清晰，{checks} 格需单击核验。")
                for i,decision in enumerate(decisions):
                    if decision.status=='empty':
                        continue
                    point=position(decision)
                    if decision.status=='check':
                        self._log(f"第 {i+1} 格{decision.reason}，单击核验。")
                        confirmed=probe.test(i,point)
                        if point and not confirmed:
                            raise RuntimeError(f"第 {i+1} 格疑似金币，但单击未确认，已停止。")
                        point=confirmed
                        if point:
                            hidden.add(i)
                    if point:
                        pending[i]=point
                probe.ready()
                if not pending:
                    if locate() or any(feedback()):
                        raise RuntimeError("核验后装备栏发生变化，未清仓。")
                    if self._stop_event.is_set():
                        return False
                    self._log("切组核验完成，没有余币。")
                    return True
            except InterruptedError:
                return False
        if promoted and not economy and not probe:
            first=locate()
            if self._stop_event.is_set():
                return False
            if not first and not any(feedback()):
                self._log("未检测到可用盟约之币，继续处理已确认的精锐。")
                return True
        if economy and body is None:
            raise RuntimeError("还有余币或装备状态不清楚，但没有可确认的经济余牌。已暂停，未操作其他干员。")
        attempts=[0]*5
        spent=set()
        expected_slots=None
        deadline=time.perf_counter()+32.
        while True:
            if fast and self.speed.level=='safe':
                fast=False
                first=None
            if self._stop_event.is_set():
                return False
            if (cfg.foreground_only and cfg.target_window.strip()
                    and not self.backend.is_foreground(cfg.target_window)):
                raise RuntimeError("目标窗口已不在前台，买后自动用金币已停止。")
            if probe:
                if not pending:
                    break
                pos = max(pending)
                # The initial scan and each release already wait for two shop frames.
                guard_window()
                found = [pending[i] for i in sorted(pending,reverse=True)]
            else:
                found = first if first is not None else locate()
                first = None
                if self._stop_event.is_set():
                    return False
                if expected_slots is not None and slots(found)!=expected_slots:
                    raise RuntimeError('两次投放间的剩余金币格位发生变化，已暂停，未出售。')
            if retry_slot is not None and not self._stop_event.is_set():
                found.sort(key=lambda p:int((p[0]-bbox[0])*5//bbox[2])!=retry_slot)
                if not found or int((found[0][0]-bbox[0])*5//bbox[2])!=retry_slot:
                    raise RuntimeError('重试前原格金币消失，已暂停，未出售。')
            if not found:
                break
            before_count = len(found)
            cx, cy, score = found[0]
            selected=int((cx-bbox[0])*5//bbox[2])
            if selected not in range(5) or selected in spent:
                raise RuntimeError('金币格位异常或已消耗格重新出现，未继续投放。')
            if attempts[selected]>=4 or time.perf_counter()>=deadline:
                raise RuntimeError(f'第 {selected+1} 格金币重复投放失败或本批超时，未出售。')
            attempts[selected]+=1
            offset = offsets[offset_index % len(offsets)]
            # 只有同批日常用币、上枚成功、当前格清晰且默认脚边偏移时，
            # 才把上枚落点用作第一段鼠标移动的参考。禁止凭旧坐标松手。
            approach_x, drop_y = target_x, target_y + offset
            guided = False
            if (fast and economy and not probe and next_approach and not offset_index
                    and scan and selected not in scan.uncertain
                    and cfg.coin_drop_offset_y == 90 and cfg.coin_zoom_scale > 1.02):
                # 持币图标要避开本体。1080p 下在上次落点下 54 像素处取新图。
                hx, hy = next_approach
                hy += max(1, round(54 * fixed_size[1] / 1080))
                # 放大界面最右侧为销毁区，边缘目标沿用原始轨迹。
                if hx < fixed_origin[0] + .85 * fixed_size[0] and hy < fixed_origin[1] + fixed_size[1]:
                    approach_x, drop_y = hx, hy
                    guided = True
                if guided and coin_layout:
                    slot_protection.require_drop(cfg, coin_layout, coin_slot, approach_x, self.session)
            next_approach = None
            self._log(
                f"买后自动用金币：在装备槽找到盟约之币（匹配 {score:.2f}，当前 {before_count} 枚可见）"
                f" → 初步定位 ({approach_x}, {drop_y})"
                + (f"（落点向下偏移 {offset}px）" if offset else "")
            )

            if any(feedback(remember=retry_slot is not None or not probe or not hidden.intersection(pending))):
                raise RuntimeError("装备详情仍未关闭，已取消本次拿取。")
            retry_slot=None
            if self._stop_event.is_set():
                return False

            fresh_drop = None
            def adjusted(off=offset):
                nonlocal fresh_drop
                # Only a drag is in progress here. A discard target alone cannot identify the item.
                for check_index in range(7):
                    if self._stop_event.is_set():
                        raise InterruptedError("已停止，取消此次金币拖动。")
                    trash, coin, drag_frame = feedback(dragging=True)
                    if trash and coin:
                        break
                    if check_index<6:self._stop_event.wait(.055)
                else:
                    raise RuntimeError("拖动时未同时确认盟约之币名称和销毁标志，取消拖动并停止。")
                nx, ny = self._adjust_coin_target_after_zoom(cfg,body,target_x,target_y,
                                    fast=fast,drag_frame=drag_frame,history=zoom_history)
                guard_window()
                if not (0<=nx-fixed_origin[0]<fixed_size[0] and 0<=ny+off-fixed_origin[1]<fixed_size[1]):
                    raise RuntimeError("投币落点超出游戏窗口，已停止。")
                if self._stop_event.is_set():
                    raise InterruptedError("已取消金币拖动。")
                if coin_layout:
                    slot_protection.require_drop(cfg,coin_layout,coin_slot,nx,self.session)
                fresh_drop = nx, ny + off
                return fresh_drop

            options=dict(hold_ms=cfg.coin_drag_hold_ms,steps=cfg.coin_drag_steps,step_ms=cfg.coin_drag_step_ms,
                         stop_event=self._stop_event,target_window=title,adjust_target=adjusted,
                         expected_client=(*fixed_origin,*fixed_size))
            if fast:
                options.update(hold_ms=85,steps=8,step_ms=15,settle_ms=40,release_hold_ms=75,fast_adjust=True)
            if guided:
                options["guided_adjust"] = True
            self._transaction(f'拖动第 {selected+1} 格金币')
            started_at = time.perf_counter()
            try:
                guard_window()
                if coin_layout:
                    slot_protection.require_unprotected(cfg,coin_slot,'投币',self.session)
                if self._stop_event.is_set() or self._stop_at_corner(cfg):
                    return False
                self.backend.drag(cx,cy,approach_x,drop_y,**options)
            except InterruptedError:
                return False
            if self._stop_event.is_set():return False
            if fresh_drop is None:
                raise RuntimeError('未确认拖动的是盟约之币，未继续出售。')
            released_at = time.perf_counter()
            self.metrics.timing('拖币',released_at-started_at)
            delay=self.speed.delay('coin',.16 if fast else cfg.coin_after_drag_ms / 1000.0)
            if self._stop_event.wait(delay):
                return False
            guard_window()

            if probe:
                try:
                    shop_frame=probe.ready()
                    # Passive evidence only. Keep the initial list for obscured coins.
                    visible={int((px-x)*5//w):(px,py,score) for px,py,score in watch_release(pos)}
                    if self._stop_event.is_set():
                        return False
                    if visible.keys()-pending.keys():
                        raise RuntimeError("出现额外金币，装备位置可能变化，已停止。")
                    for i in pending:
                        if i in visible:
                            pending[i]=visible[i]
                        elif i!=pos and i not in hidden:
                            raise RuntimeError("尚未使用的金币消失，已停止。")
                    if pos not in visible:
                        if hidden.intersection(pending):
                            settlement.confirm_credit(used+1,probe,slot=pos)
                        elif scan and pos in scan.uncertain:
                            if not last_slot_empty(cx,cy,set(visible)):
                                if self._stop_event.is_set():return False
                                raise RuntimeError('切组时装备格被遮挡，未确认原格空置或到账，未出售。')
                        elif len(pending)>1 and self._coin_digits is not None:
                            prior_credit=coin_credit.Credit(before_money)
                            if prior_credit.base is not None:
                                prior_credit.observe(balance_on(shop_frame if shop_frame is not None else probe.frame()))
                        probe.guard()
                        del pending[pos]
                        spent.add(pos)
                        used += 1
                        self._fund_guard.coin()
                        self._coin_confirmed(released_at,delay)
                        if self.session:self.session.stats['金币']+=1
                        offset_index = 0
                        self._log(f"切组清币：第 {pos+1} 格已消耗，累计使用 {used} 枚。")
                    else:
                        retry_slot=pos
                        self.speed.anomaly('原格仍有金币')
                        if fast:self._log("原格仍有金币，本批恢复原拖动速度。")
                        fast=False
                        offset_index += 1
                        self._log(f"第 {pos+1} 格仍有金币，调整投放位置。")
                except InterruptedError:
                    return False
                continue

            # locate() already requires two consistent captures. Only the final
            # 1 -> 0 transition can finish early. Keep the slow path for uncertainty.
            after = watch_release(selected)
            if self._stop_event.is_set():return False
            cleared = before_count == 1 and not after and last_slot_empty(cx, cy)
            if not after and not cleared:
                for _ in range(2 if before_count==1 else 6):
                    if self._stop_event.wait(0.12):
                        return False
                    after = watch_release(selected)
                    if after:
                        break
            if self._stop_event.is_set():
                return False
            guard_window()
            prev_slots,new_slots=slots(found),slots(after)
            if (len(prev_slots)!=before_count or len(new_slots)!=len(after)
                    or new_slots not in (prev_slots,prev_slots-{selected})):
                raise RuntimeError("金币格位与拖动前不一致，已停止，未重复拖动或出售。")
            expected_slots=new_slots
            if len(after) < before_count:
                receipt=None
                if after and (scan is None or selected in scan.uncertain):
                    if not last_slot_empty(cx,cy,new_slots):
                        if self._stop_event.is_set():return False
                        raise RuntimeError('所拖金币格位受遮挡，未确认到账，已暂停投放和出售。')
                elif after and self._coin_digits is not None:
                    prior_credit=receipt=coin_credit.Credit(before_money)
                if not after and not cleared:
                    if not last_slot_empty(cx,cy):
                        if self._stop_event.is_set():return False
                        raise RuntimeError("末枚金币被遮挡，未确认空格或到账，已暂停出售。")
                    cleared=True
                if len(after)!=before_count-1 or (not cleared and any(feedback(receipt=receipt))):
                    raise RuntimeError("松手后金币数量或界面异常，已停止，未继续出售。")
                if self._stop_event.is_set() or self._stop_at_corner(cfg):
                    return False
                spent.add(selected)
                used += 1
                self._fund_guard.coin()
                self._coin_confirmed(released_at,delay)
                if self.session:self.session.stats['金币']+=1
                offset_index = 0
                self._log(
                    f"买后自动用金币：松开后金币 {before_count} → {len(after)} 枚，"
                    f"确认已使用第 {used} 枚。拖动 {round((released_at-started_at)*1000)} ms，"
                    f"松手复核 {round((time.perf_counter()-released_at)*1000)} ms。"
                )
                if fast and after and not (scan and selected in scan.uncertain):
                    first=after
                    next_approach = fresh_drop
                if not after:
                    elapsed_ms=round((time.perf_counter()-released_at)*1000)
                    mode="连续空格或到账确认" if cleared else "延长观察"
                    self._log(f"末枚金币从松手到确认 {elapsed_ms} ms（{mode}）。")
                    if cleared:
                        self._log(f"装备栏核对完成，已使用 {used} 枚盟约之币。")
                        return not self._stop_event.is_set()
                continue
            retry_slot=selected
            self.speed.anomaly('原格仍有金币')
            if fast:self._log("原格仍有金币，本批恢复原拖动速度。")
            fast=False
            offset_index += 1
            self._log(
                f"买后自动用金币：松开后仍是 {len(after)} 枚金币（没有减少），"
                "这次没有用掉；换一个更靠近脚下的落点重试。"
            )

        if self._stop_event.is_set():
            return False
        if used == 0:
            raise RuntimeError(
                "买后自动用金币：在装备槽区域里没有找到盟约之币，或连续拖动都没能消耗金币；"
                "已停止，没有卖掉刚买的干员。请检查「装备槽区域」、金币模板、遮挡和落点。"
            )
        if pending or locate() or any(feedback()):
            raise RuntimeError(
                "买后自动用金币：多次拖动后装备槽里仍能看到盟约之币，已停止。"
                "请确认拖拽是否成功、目标是否是刚买的干员。"
            )
        self._log(f"装备栏核对完成，已使用 {used} 枚盟约之币。")
        return True

    def _find_sell_button_on_screen(self, cfg: ClickerConfig, sx: int, sy: int
                                    ) -> Optional[tuple[int, int]]:
        """在游戏窗口截图里找已选中干员上方的黄色“出售”按钮（屏幕坐标）。"""
        try:
            _region, _base, origin = self.screen_geometry()
            size = self.backend.client_size(cfg.target_window) if cfg.target_window.strip() else None
            if size is None:
                return None
            shot = self.backend.grab((origin[0], origin[1], size[0], size[1]))
            center = find_sell_button_center(shot, sx - origin[0], sy - origin[1])
        except Exception:
            return None
        if center is None:
            return None
        return origin[0] + center[0], origin[1] + center[1]

    def _sell_drag_target(self, cfg: ClickerConfig) -> tuple[int, int]:
        """拖拽出售区域的中心（屏幕坐标）。

        演示视频里拖起干员后，右下角黄色“拖拽至此出售”框的中心约在窗口的
        (92.6%, 85.4%) 位置（该黄色框的大小/位置不随干员位置变化）。
        """
        _region, _base, origin = self.screen_geometry()
        size = self.backend.client_size(cfg.target_window) if cfg.target_window.strip() else None
        if size is None:
            raise RuntimeError("买后立即卖：拖拽出售找不到目标窗口大小，已停止。")
        width, height = size
        return (origin[0] + int(round(width * 0.926)),
                origin[1] + int(round(height * 0.854)))

    def _reward_layout(self, cfg):
        title = cfg.target_window
        origin = self.backend.client_origin(title)
        size = self.backend.client_size(title)
        if not origin or not size or not self.backend.is_foreground(title):
            raise RewardSaleInterrupted("奖励出售：游戏窗口不可用或已离开前台，停止操作。")
        return bench.Layout(origin, size, tuple(map(tuple, cfg.reward_boxes)))

    def _stop_at_corner(self, cfg):
        # An equipment click or drag moves the pointer away from the corner.
        # Observe the emergency stop before the next input can erase it.
        if cfg.corner_stop:
            x, y = self.backend.cursor_pos()
            if x <= 2 and y <= 2:
                self.request_stop("鼠标移到屏幕左上角，紧急停止")
                return True
        return False

    def _reward_guard(self, cfg, layout):
        if self._stop_event.is_set() or self._stop_at_corner(cfg):
            return False
        if layout != self._reward_layout(cfg):
            raise RewardSaleInterrupted("奖励出售：窗口位置或尺寸已变化，停止操作。")
        return not self._stop_event.is_set()

    def _clear_sale_cursor(self,cfg,layout):
        # The game draws its own pointer. Never classify a covered cell as empty.
        if not layout or not self._reward_guard(cfg,layout):return
        move=getattr(self.backend,'move_cursor',None)
        if move is None:return
        x,y=self.backend.cursor_pos()
        if isinstance(self.backend,viewport.Scaled):
            if not hasattr(self.backend.raw,'move_cursor'):return
            x,y=self.backend.logical(x,y)
        l,t,w,h=layout.bounds()
        if l-55<=x<=l+w+55 and t-65<=y<=t+h+65 and self._reward_guard(cfg,layout):
            move(*layout.point(1530,430))

    def _clear_shop_cursor(self, cfg, layout, region, bought_slots, *, visible=False):
        """Uncover unpurchased shop text before allowing a refresh."""
        backend = self.backend
        scaled = isinstance(backend, viewport.Scaled)
        if not layout or not hasattr(backend.raw if scaled else backend, 'move_cursor'):
            return False
        left, top, width, height = region

        def covered():
            x, y = backend.cursor_pos()
            if scaled:
                x, y = backend.logical(x, y)
            # The in-game pointer extends below the system cursor's hot spot.
            if not (left <= x < left+width and top+height//4 <= y < top+height):
                return False
            return (x-left)*6//width not in bought_slots

        if (not visible and not covered()) or not self._reward_guard(cfg, layout):
            return False
        # Use the same neutral position as the post-sale check. No click.
        backend.move_cursor(*layout.point(1530, 430))
        if self._stop_event.wait(.065) or not self._reward_guard(cfg, layout):
            return True
        if covered():
            raise RuntimeError("鼠标仍挡住商店卡片，未刷新。请移开鼠标后重新开始。")
        return True

    def _recognize_bench(self, layout, previous=None):
        return layout.capture(self.backend).recognize(
            self.front_library, previous, self._stop_event.is_set)

    @staticmethod
    def _same_purchase(raw,visible,original,template,threshold,cost,check_price):
        if reward_pending(raw) or game_ui.purchase_rising(raw):
            return False
        hit=shop_slots.verify(visible,template,original)
        return (hit.score>0 and hit.score>=threshold and abs(hit.center[0]-original.center[0])<raw.shape[1]/12
                and abs(hit.center[1]-original.center[1])<max(10,raw.shape[0]/6)
                and (not check_price or (cost is not None and shop_prices.price(raw,hit.center[0])==cost)))

    def _remember_purchase(self, cfg, index=None, observed=None, source_layout=None):
        """Keep unprocessed frames out of the refresh path. Match only on a reward."""
        self._purchase = None
        if cfg.reward_enabled and (cfg.reward_auto_sell or cfg.fund_cycle or (self.session and self.session.bound)):
            layout = self._reward_layout(cfg)
            if not self._reward_guard(cfg,layout):
                return
            if source_layout is not None and layout!=source_layout:
                raise RewardSaleInterrupted("点击前窗口位置变化，已取消购买。")
            initial=observed if observed is not None else layout.capture(self.backend)
            if self.session and index is not None and self.session.row is not None:
                name=self.session.names[index]
                if sum(n==name for n in self.session.slots.values())>=2:
                    # Capture before the click, before the pact animation can cover
                    # other slots. Never repair a missing slot using a post-buy frame.
                    previous=self.session.row
                    for attempt in range(3):
                        if (initial.occupied|initial.empty==flow.ALL and
                                initial.occupied==previous.occupied and bench.same_units(previous,initial)):
                            break
                        if attempt==2:
                            raise RuntimeError("购买第三张前备战区受遮挡或发生变化，无法核对同名干员，已暂停。")
                        if self._stop_event.wait(.075) or not self._reward_guard(cfg,layout):
                            return
                        initial=layout.capture(self.backend)
            self._purchase=flow.Purchase(layout,initial)

    def _observe_purchase(self, cfg, pause=0.):
        history = self._purchase
        if not history:
            return
        if not history.valid(history.layout):
            self._purchase = None
            return
        if not self._stop_event.wait(pause) and self._reward_guard(cfg, history.layout):
            history.observe(history.layout.capture(self.backend))

    def _report(self, reason, success=False):
        episode = self._episode
        if not episode or episode.done:
            return
        episode.done = True
        episode.sold = success
        cfg = self.config
        if (not self.diagnostic_root or self._stop_event.is_set()
                or cfg.strategy.get('samples', True) is not True
                or not (cfg.relative_to_window and cfg.foreground_only and cfg.target_window.strip())):
            return
        try:
            # 奖励诊断同样包含截图。正式运行必须沿用本轮已确认的前台窗口。
            if self.session is not None:
                source = getattr(self.session, '_sample_window', None)
                if not source:
                    return
                backend, title, layout = source
                if (self.backend is not backend or cfg.target_window != title
                        or self._reward_layout(cfg) != layout):
                    return
            if not self.backend.is_foreground(cfg.target_window):
                return
            import diagnostics
            self.latest_report = diagnostics.record(
                self.diagnostic_root, episode.before, episode.after, reason, episode.added,
                episode.elites, success, episode.early)
            if self.latest_report["warning"]:
                self._log(self.latest_report["warning"])
            elif self.latest_report["path"]:
                self._log("奖励诊断已保存至 " + self.latest_report["path"])
        except Exception as exc:
            self._log(f"无法保存奖励诊断：{exc}")

    def _reward_baseline(self, cfg, layout):
        episode = self._episode
        br = layout.bounds() if layout.boxes else cfg.bench_screen_region(layout.origin)
        if not layout.fits(br):
            episode.reason = "整排十格未包含在标定范围，或画面比例不符。"
            self._log("奖励出售：" + episode.reason)
            episode.before = self._recognize_bench(layout)
            return None
        history = self._purchase
        self._purchase = None
        if history and not history.valid(layout):
            history = None
        first = self._recognize_bench(layout)
        episode.before = first
        if self._stop_event.wait(.12) or not self._reward_guard(cfg, layout):
            return None
        second = self._recognize_bench(layout,first)
        if not flow.stable_pair(first,second):
            # Let the last part of the promotion effect settle before using history.
            if self._stop_event.wait(.12) or not self._reward_guard(cfg,layout):
                return None
            first,second = second,self._recognize_bench(layout)
        before = flow.baseline(episode,first,second,history,self.front_library,self._stop_event.is_set)
        if before is None:
            episode.reason = episode.reason or "提前记录和当前格位冲突，无法确认原有干员。"
            self._log("奖励出售：" + episode.reason)
            return None
        if self.session:
            self.session.root_merge(before,history)
            if self.session.row is None:
                self.session.record_initial(before)
        if before is not second:
            self._log("奖励出售：弹窗遮挡，使用合成后两次一致的提前采样。")
        if episode.elites:
            self._log(f"奖励出售：购买前同名两格已合成，第 {min(episode.elites)+1} 格为精锐。")
        self._log(f"奖励出售：领奖前 {before.describe()}（● 有人，○ 空位，? 不确定）")
        if before.hits:
            self._log("领奖前识别：" + before.identities())
        return before

    def _sell_reward(self, cfg, layout, before, region):
        episode = self._episode
        if self._stop_event.wait(max(.45, cfg.sell_after_buy_ms / 1000)):
            return
        last = None
        stable = 0
        for _ in range(12):
            if self._stop_event.wait(.12) or not self._reward_guard(cfg, layout):
                return
            current = self._recognize_bench(layout,before)
            episode.after = current
            change = flow.candidate(before,current)
            if change is None:
                stable = 0
                continue
            index,merged = change
            if self.session and cfg.reward_auto_sell and not run_session.label(current,index):
                stable = 0
                continue
            identity = current.hits.get(index)
            key = (index,merged,identity.id if identity else None)
            stable = stable+1 if key==last else 1
            last = key
            if stable>=3:
                break
        else:
            reason = flow.explain(before,current)
            self._log(f"奖励出售：领奖后 {current.describe()}，{reason}，跳过。")
            if current.hits:
                self._log("领奖后识别：" + current.identities())
            self._report(reason)
            return
        if self.session:
            self.session.reward(before,current,index,merged)
        expected = before
        if merged:
            pair = flow.promoted(before,current)[1]
            expected = flow.without(before,pair)
            episode.elites.add(index)
            self._log(f"奖励触发二次合成：原第 {min(pair)+1}、{max(pair)+1} 格同名，精锐位于第 {index+1} 格。")
        else:
            episode.added = index
        if not self._reward_guard(cfg,layout):
            return
        next_shot = self.backend.grab(region)
        has_next = reward_pending(next_shot)
        if merged and not has_next:
            for _ in range(9):
                if self._stop_event.wait(.10) or not self._reward_guard(cfg,layout):return
                next_shot=self.backend.grab(region)
                if reward_pending(next_shot):
                    has_next=True
                    break
        if merged and index in pair and not has_next:
            # A disappearing duplicate alone could be a transfer to the board.
            # Require a new promotion pane or a demonstrably new slot.
            reason="同名干员减少，但原位没有新的晋级弹窗佐证，保留原位干员。"
            self._log(reason)
            self._report(reason)
            return
        settled = None
        if has_next:
            if not merged or episode.depth>=9:
                raise RewardSaleInterrupted("奖励出售：还有未确认的奖励选项，已停止。")
            self._log("同名晋级又触发三选一，先处理下一次奖励，再复核合成位。")
            if not self._handle_reward_screen(cfg,next_shot,region,*episode.options):
                raise RewardSaleInterrupted("连续晋级：后续奖励未确认，已停止。")
            if self._stop_event.is_set():
                return
            if not self._reward_guard(cfg,layout):
                return
            removed=episode.nested_removed
            if episode.retained_descendant:
                # A protected descendant may now occupy a slot freed by this
                # promotion. Use the ledger after the entire child transaction.
                settled = self.session.row
                if (settled is None or index not in self.session.elites
                        or self.session.slots.get(index) != run_session.label(current,index)):
                    raise RewardSaleInterrupted('连续晋升后原精锐的身份或位置不符，未出售。')
                expected=flow.without(settled,{index})
            elif removed:
                if index in removed or removed & set(pair):
                    raise RewardSaleInterrupted('连续晋升与上次合成位置冲突，已停止。')
                before=flow.without(before,removed)
                expected=flow.without(expected,removed)
                current=flow.without(current,removed)
        protected = slot_protection.is_protected(cfg,index,self.session)
        if protected and not (self.session and cfg.reward_auto_sell and episode.parent):
            episode.done=episode.kept=True
            self._log(f'第 {index+1} 格受保护，已保留奖励。')
            return
        if self.session and not cfg.reward_auto_sell:
            episode.done=episode.kept=True
            self._log('奖励已记录，按设置保留奖励干员。')
            return
        # Always match independently immediately before the click. Never accept
        # a cached identity from a frame taken before a chained choice.
        for attempt in range(3):
            if attempt and self._stop_event.wait(.12):
                return
            if not self._reward_guard(cfg,layout):
                return
            check = self._recognize_bench(layout)
            episode.after = check
            if settled is None:
                evidence = flow.recheck(before,current,check,change,require_name=bool(self.session))
            else:
                evidence = flow.recheck_retained(current,settled,check,index)
            if evidence != 'retry':
                break
        if evidence != 'ok':
            reason = ("点击前连续三次没有足够姓名证据，跳过出售。" if evidence=='retry'
                      else "点击前的独立复核不一致，跳过出售。")
            self._log("奖励出售：" + reason)
            self._report(reason)
            return
        if protected or settled is not None:
            self.session.check_inventory(check)
        if protected:
            episode.done=episode.kept=True
            self._log(f'第 {index+1} 格受保护，已独立复核并保留本次连锁奖励。')
            return
        sx, sy = layout.target(index)
        if index in check.hits:
            m=check.hits[index]
            self._log(f"奖励干员：{m.label}（匹配 {m.votes} 个位置，连续三帧确认）。")
        else:
            self._log("奖励干员：未匹配具体外观，已通过原有空位、等阶标和本体差异复核。")
        kind="合成精锐" if merged else "新增"
        self._log(f"奖励出售：领奖后 {check.describe()}，{kind}第 {index+1} 格，选中 ({sx}, {sy})。")
        if not self._reward_guard(cfg,layout):
            return
        if reward_pending(self.backend.grab(region)):
            raise RewardSaleInterrupted("奖励出售：点击前又出现奖励弹窗，没有出售。")
        if not self._reward_guard(cfg,layout):
            return
        if self.session and not run_session.label(check,index):raise RewardSaleInterrupted("奖励干员缺少可核对的姓名，未点击。")
        self._transaction(f'出售第 {index+1} 格奖励')
        if not self._reward_guard(cfg,layout):
            return
        slot_protection.require_unprotected(cfg,index,'选中奖励',self.session)
        sale_started=time.monotonic()
        self.backend.click(sx,sy)
        if not sale_wait.after_selection(self,cfg,layout,check,run_session.label(check,index)):
            return
        if not self._reward_guard(cfg,layout):
            return
        selected=layout.capture(self.backend)
        if (not bench.selection_changed(check,selected)
                or reward_pending(self.backend.grab(region))):
            raise RewardSaleInterrupted("奖励出售：未看到选中反馈，未按出售键，已停止。")
        if not self._reward_guard(cfg,layout):
            return
        key=cfg.sell_key.strip().upper()
        if self.session:
            self.session.verify(layout,run_session.label(check,index))
        if not self._reward_guard(cfg,layout):
            return
        slot_protection.require_unprotected(cfg,index,'出售奖励',self.session)
        self.backend.key_tap(ord(key))
        if self._stop_event.wait(max(250, cfg.sell_after_key_ms)/1000):
            return
        self._clear_sale_cursor(cfg,layout)
        stable=0
        for delay in sale_wait.feedback_delays(12):
            if self._stop_event.wait(delay) or not self._reward_guard(cfg,layout):
                return
            after=self._recognize_bench(layout,expected)
            if not self._reward_guard(cfg,layout):
                return
            stable=stable+1 if (bench.restored(expected,after,index)
                                and expected.empty<=after.empty) else 0
            if stable>=2:
                reason=f"第 {index+1} 格已空，其余干员仍在，确认奖励已卖出。"
                if episode.parent and merged:
                    episode.parent.nested_removed=set(pair)|episode.nested_removed
                if self.session:self.session.sold(index,after,reward=True)
                self.metrics.timing('出售',time.monotonic()-sale_started)
                self._report(reason,True)
                self._log("奖励出售：" + reason)
                return
        raise RewardSaleInterrupted(f"奖励出售：按 {key} 后未确认备战区恢复，已停止，不重复按键。")

    def _handle_reward_screen(self,cfg,shot,region,templates,labels=(),
                              excluded_templates=(),excluded_labels=()):
        options=(templates,labels,excluded_templates,excluded_labels)
        if not find_reward_option_centers(shot):
            if not glowing_reward(shot):
                return False
            self._log("晋升奖励：金光遮挡零费标记，暂停操作，等待选项稳定。")
            previous=None
            for _ in range(12):
                if self._stop_event.wait(.10) or self._stop_event.is_set():
                    return True
                if cfg.corner_stop:
                    x,y=self.backend.cursor_pos()
                    if x<=2 and y<=2:
                        self.request_stop("鼠标移到屏幕左上角，紧急停止")
                        return True
                if (cfg.foreground_only and cfg.target_window.strip()
                        and not self.backend.is_foreground(cfg.target_window)):
                    raise RewardSaleInterrupted("晋升奖励：等待期间窗口失焦，已停止，未点击。")
                if self.screen_geometry()[0]!=region:
                    raise RewardSaleInterrupted("晋升奖励：等待期间窗口变化，已停止，未点击。")
                shot=self.backend.grab(region)
                row=find_reward_option_centers(shot)
                if row and previous and all(math.dist(a,b)<=6 for a,b in zip(previous,row)):
                    break
                previous=row
            else:
                raise RewardSaleInterrupted("晋升奖励：金光后未连续确认三个零费选项，已停止，未点击。")
        if not cfg.reward_auto_sell and not (self.session and self.session.bound):
            return self._choose_reward(cfg,shot,region,*options)
        self._transaction('晋升奖励三选一',capture=True)
        parent=self._episode
        episode=flow.Episode(options,parent,depth=parent.depth+1 if parent else 0)
        self._episode=episode
        try:
            if parent is None and self._purchase:
                self._observe_purchase(cfg)
                episode.early=self._purchase.initial if self._purchase else None
            result=self._choose_reward(cfg,shot,region,*options)
            if not episode.done and not self._stop_event.is_set():
                self._report(episode.reason or "本次未执行奖励出售。")
            if self.session and not self._stop_event.is_set() and not (episode.sold or episode.kept):
                raise RewardSaleInterrupted('未能完成奖励出售，暂停以核对持有记录。')
            if parent and cfg.reward_auto_sell and not self._stop_event.is_set():
                if not episode.sold and not (episode.kept and self.session):
                    raise RewardSaleInterrupted("连续晋级：未确认后续奖励售出，已停止，保留原有干员。")
                parent.retained_descendant = episode.kept or episode.retained_descendant
            return result
        except Exception as exc:
            if episode.before is None and not self._stop_event.is_set():
                try:
                    episode.before=self._reward_layout(cfg).capture(self.backend)
                except Exception:
                    pass
            self._report(str(exc))
            raise
        finally:
            self._episode=parent
            self._purchase=None

    def _choose_reward(self, cfg: ClickerConfig, shot: np.ndarray,
                              region: tuple[int, int, int, int],
                              templates: Sequence[TemplateImage],
                              labels: Sequence[str] = (),
                              excluded_templates: Sequence[TemplateImage] = (),
                              excluded_labels: Sequence[str] = ()) -> bool:
        """如果当前是「精锐晋升奖励」选择界面，就选一个并点两下确认。

        返回 False 表示当前画面不是奖励界面（调用方继续正常流程）。
        先在三个选项里按 excluded_templates 排除不想领的干员；剩余选项中有启用的
        目标干员就优先选分数最高者，否则选剩余最左边的。三个都被排除时不点击并抛
        RewardOptionsExcluded，避免误领。
        """
        import reward_stability as rewards

        def ready():
            if self._stop_event.is_set():
                return False
            if cfg.corner_stop:
                x, y = self.backend.cursor_pos()
                if x <= 2 and y <= 2:
                    self.request_stop("鼠标移到屏幕左上角，紧急停止")
                    return False
            if (cfg.foreground_only and cfg.target_window.strip()
                    and not self.backend.is_foreground(cfg.target_window)):
                raise RewardSaleInterrupted("晋升奖励：等待期间窗口失焦，已停止，未点击。")
            if self.screen_geometry()[0] != region:
                raise RewardSaleInterrupted("晋升奖励：窗口变化，已停止，未点击。")
            return True

        centers = find_reward_option_centers(shot)
        if not centers:
            return False
        reference = centers
        delay_ms = max(0, int(cfg.reward_confirm_delay_ms))
        if delay_ms > 0:
            self._log(f"晋升奖励：复核三个零费标记和各张卡面，设置等待 {delay_ms}ms。")
            # Only the default interval can finish early. Keep explicit delays.
            elapsed = 0
            if cfg.reward_auto_sell and self._purchase and delay_ms>=220:
                self._observe_purchase(cfg,.11)
                elapsed = 110
            samples = []
            schedule = (160, 280, 400, 560, 680, 800) if delay_ms == 800 else (delay_ms,)
            for at in schedule:
                if self._stop_event.wait((at-elapsed)/1000) or not ready():
                    return True
                elapsed = at
                shot = self.backend.grab(region)
                centers = find_reward_option_centers(shot)
                if delay_ms != 800:
                    break
                samples.append(rewards.observe(shot, centers, reference))
                samples = samples[-3:]
                if (len(samples) == 3 and
                        all(rewards.consistent(samples[i], samples[j], readable=True)
                            for i, j in ((0, 1), (1, 2), (0, 2)))):
                    self._log(f"晋升奖励：三张卡面连续三帧稳定，已等待 {elapsed}ms。")
                    break
            else:
                raise RewardSaleInterrupted("晋升奖励：零费标记或卡面未连续稳定，已停止，未点击。")
            if not centers:
                raise RewardSaleInterrupted("晋升奖励：复核时界面消失，已停止，未点击。")
        observation = rewards.observe(shot, centers, reference)
        if observation is None:
            raise RewardSaleInterrupted("晋升奖励：无法复核三个零费标记，已停止，未点击。")
        threshold = float(cfg.reward_match_threshold)
        match = MatchResult()
        banned: dict[int, str] = {}
        if excluded_templates:
            excluded_hits = match_reward_options(shot, excluded_templates, centers)
            for k, hit in enumerate(excluded_hits):
                if hit.template_index < 0 or hit.score < threshold:
                    continue
                label = (excluded_labels[hit.template_index]
                         if hit.template_index < len(excluded_labels)
                         else Path(excluded_templates[hit.template_index].path).name)
                banned[k] = label
                self._log(
                    f"晋升奖励：左边数第{k + 1}个选项命中排除干员「{label}」"
                    f"（匹配 {hit.score:.3f}）→ 跳过。"
                )
        allowed = [k for k in range(len(centers)) if k not in banned]
        if not allowed:
            raise RewardOptionsExcluded(
                "晋升奖励：三个选项都在排除名单里，没有可领取的选项；"
                "程序没有点击，已停止。请减少排除模板或手动处理这次奖励。"
            )

        option_matches = (match_reward_options(shot, templates, centers)
                          if templates else [MatchResult() for _ in centers])
        chosen_k = allowed[0]
        for k in allowed:
            r = option_matches[k]
            if (r.template_index >= 0 and r.score >= threshold
                    and (match.template_index < 0 or r.score > match.score)):
                match = r
                chosen_k = k
        has_target = match.template_index >= 0
        if has_target:
            click_x = region[0] + match.center[0] + cfg.offset_x
            click_y = region[1] + match.center[1] + cfg.offset_y
            label = (labels[match.template_index] if match.template_index < len(labels)
                     else Path(templates[match.template_index].path).name)
            self._log(
                f"晋升奖励：检测到 {len(centers)} 个0费选项，"
                f"优先选启用目标「{label}」（匹配 {match.score:.3f}）"
                f" → 点击 ({click_x}, {click_y}) ×2"
            )
        else:
            zero_x, zero_y = centers[chosen_k]
            # The original offsets refer to 1440p. Use the observed card pitch
            # in this screenshot, including any game UI and viewport scaling.
            scale = rewards.spacing(centers) / (218.6 * 4 / 3)
            click_x = region[0] + zero_x - round(62 * scale) + cfg.offset_x
            click_y = region[1] + zero_y + round(264 * scale) + cfg.offset_y
            if excluded_templates:
                extra = (f"（未被排除的启用目标均未达 {threshold:.2f}）"
                         if templates else "（已跳过被排除的干员）")
            else:
                highest = max((r.score for r in option_matches), default=0.0)
                extra = (f"（最高候选 {highest:.3f} 未达 "
                         f"{threshold:.2f}）" if templates else "")
            if chosen_k == 0:
                choice = "默认选最左边第1个"
            else:
                choice = f"最左边第1个已排除，默认选左边数第{chosen_k + 1}个"
            self._log(
                f"晋升奖励：检测到 {len(centers)} 个0费选项，没有当前启用的目标{extra}"
                f" → {choice}，点击 ({click_x}, {click_y}) ×2"
            )

        left, top, right, bottom = rewards.cards(shot, centers)[chosen_k]
        if not (left <= click_x-region[0] < right and top <= click_y-region[1] < bottom):
            raise RewardSaleInterrupted("晋升奖励：偏移后的点击点不在所选卡片内，已停止，未点击。")
        if not ready():
            return True

        def verify_choice():
            latest = self.backend.grab(region)
            row = find_reward_option_centers(latest)
            if (flow.options_changed(shot, latest) or
                    not rewards.consistent(observation, rewards.observe(latest, row, reference))):
                raise RewardSaleInterrupted("晋升奖励：零费标记或卡面发生变化，已停止，未点击。")
            if np.array_equal(shot[top:bottom,left:right], latest[top:bottom,left:right]):
                return
            if excluded_templates:
                hits = match_reward_options(latest, excluded_templates, row)
                if hits[chosen_k].score >= threshold:
                    raise RewardSaleInterrupted("晋升奖励：复核时命中排除干员，已停止，未点击。")
            if has_target:
                hits = match_reward_options(latest, [templates[match.template_index]], row)
                if hits[chosen_k].score < threshold:
                    raise RewardSaleInterrupted("晋升奖励：目标卡面复核未通过，已停止，未点击。")

        layout = before = None
        if cfg.reward_auto_sell or (self.session and self.session.bound):
            layout = self._reward_layout(cfg)
            before = self._reward_baseline(cfg, layout)
            if self.session and before is None and not self._stop_event.is_set():
                raise RewardSaleInterrupted('无法建立连续晋升基准，已停止。')
            if self._stop_event.is_set():
                return True
            if not self._reward_guard(cfg,layout):
                return True
        if layout or delay_ms or templates or excluded_templates:
            verify_choice()

        # 和普通商店选干员一样：第一次点击选中，第二次点击“确认购买”。奖励选项
        # 也是免费的，但仍要点两次。如果画面一直不消失，再重试一次；最后才报错。
        for attempt in range(2):
            if attempt:
                if not ready():
                    return True
                verify_choice()
            for click_i in range(2):
                if layout and not self._reward_guard(cfg, layout):
                    return True
                if not ready():
                    return True
                self.backend.click(click_x, click_y)
                if click_i == 0 and self._stop_event.wait(
                        max(0.01, cfg.click_interval_ms / 1000.0)):
                    return True
            deadline = time.perf_counter() + 1.8
            while time.perf_counter() < deadline:
                if self._stop_event.wait(0.10):
                    return True
                after = self.backend.grab(region)
                visible=find_reward_option_centers(after)
                if not visible and glowing_reward(after):
                    continue
                if layout and before is not None and visible:
                    # A second promotion may replace all three cards without
                    # an intervening shop frame. Never blindly repeat the first click.
                    if flow.options_changed(shot,after):
                        if not self._reward_guard(cfg,layout):
                            return True
                        current=self._recognize_bench(layout)
                        self._episode.after=current
                        if flow.promoted(before,current):
                            self._sell_reward(cfg,layout,before,region)
                            if not (self._episode.sold or self._episode.kept) and not self._stop_event.is_set():
                                raise RewardSaleInterrupted("连续晋级未确认，停止后续操作。")
                            return True
                if not visible:
                    if layout:
                        if self._stop_event.wait(.15) or not self._reward_guard(cfg, layout):
                            return True
                        if reward_pending(self.backend.grab(region)):
                            continue
                    self._log("晋升奖励：已选好，奖励界面消失。")
                    if layout and before is None:
                        if not self._stop_event.wait(.3) and self._reward_guard(cfg,layout):
                            self._episode.after=self._recognize_bench(layout)
                            self._report(self._episode.reason or "领奖前基准不可靠")
                    if before is not None:
                        try:
                            self._sell_reward(cfg, layout, before, region)
                        except RewardSaleInterrupted:
                            raise
                        except Exception as exc:
                            raise RewardSaleInterrupted(f"奖励出售中断，已停止：{exc}") from exc
                    return True
            self._log(f"晋升奖励：点了两次后界面仍在，再试一次（第 {attempt + 1}/2 次）…")
        raise RuntimeError(
            "晋升奖励：两次点选后奖励界面仍未消失，无法确认已选择；已跳过本次。"
        )

    def _owned_body(self,cfg,body,layout,slot):
        """Use the ledger to constrain duplicate-body search, never as sole proof."""
        x,y,w,h=(layout.boxes or bench.DEFAULT_BOXES)[slot]
        best=BodyMatch()
        bounds=layout.bounds()
        # Try a slim margin, then include more of a wide sprite. A hit
        # outside the same unambiguous cell is invalid even on the retry.
        for pad in (8,44):
            if not self._reward_guard(cfg,layout):
                return BodyMatch(),bounds
            l,t=layout.point(max(0,x-pad),max(0,y-2*pad))
            r,b=layout.point(min(1920,x+w+pad),min(1080,y+h+pad))
            bounds=(l,t,r-l,b-t)
            shot=viewport.shop_grab(self.backend,bounds)
            if shot.shape[:2]!=(b-t,r-l):
                raise RuntimeError("同名干员截图不完整，已停止出售。")
            m=find_body_match(shot,body,cfg.sell_min_inliers)
            if m.inliers<cfg.sell_min_inliers:
                if m.inliers>best.inliers:
                    best=m
                continue
            try:
                center=layout.sale_center(l+m.x,t+m.y)
            except RuntimeError:
                continue
            if center==layout.target(slot):
                return m,bounds
        return best,bounds

    def _sell_new_operator(self, cfg: ClickerConfig, body: BodyTemplate,
                           use_coins: bool = False,
                           coin_templates: Sequence[TemplateImage] = (),
                           all_templates: Sequence[TemplateImage] = (),
                           template_labels: Sequence[str] = (),
                           reward_exclude_templates: Sequence[TemplateImage] = (),
                           reward_exclude_labels: Sequence[str] = ()) -> bool:
        """买完后：在备战区找本体 → 点击选中 → 按出售键 → 确认本体消失。

        返回 True 表示完成；False 表示收到了停止请求。找不到本体 /
        按了出售键后本体仍在时抛出 RuntimeError，让主循环安全停止。
        """
        def find():
            br = cfg.bench_region_tuple()
            if br is None:
                raise RuntimeError("买后立即卖缺少备战区区域。")
            _region, _base, origin = self.screen_geometry()
            if self.session and self.session.bound:
                s=self.session
                expected=s.promotion[1] if s.promotion else s.new_slot
                if expected in range(10) and s.selling is not None:
                    expected_name=s.names[s.selling]
                    # Multiple bodies can match perfectly. A global maximum
                    # must not cause an old copy to replace the recorded one.
                    if sum(n==expected_name for n in s.slots.values())>1:
                        anchor=self._reward_layout(cfg)
                        return self._owned_body(cfg,body,anchor,expected)
            # 标定时通常只框了干员下半身/脚下。SIFT 需要整个干员才有足够特征。
            # 在框上方多找 180px（不会超出客户区；不会把场上单位算进来）。
            extra=round(180*self.backend.client_size(cfg.target_window)[1]/1080) if self.session and self.session.bound else 180
            top_rel = max(0, br[1] - extra)
            bbox = (origin[0] + br[0], origin[1] + top_rel,
                    br[2], br[1] + br[3] - top_rel)
            shot = self.backend.grab(bbox)
            return find_body_match(shot, body, cfg.sell_min_inliers), bbox

        def require_foreground():
            if (cfg.foreground_only and cfg.target_window.strip()
                    and not self.backend.is_foreground(cfg.target_window)):
                raise RuntimeError("目标窗口已不在前台，买后立即卖已停止（没有发送点击或出售键）。")

        if self._stop_event.wait(cfg.sell_after_buy_ms / 1000.0):
            return False
        require_foreground()

        # 买了同名卡让干员升到“精锐”时，游戏会先弹 3 选 1 的晋升奖励界面。
        # 它挡在商店前面；先把它选掉，再继续原本的买后卖流程。
        if cfg.reward_enabled:
            reward_region, _b, _o = self.screen_geometry()
            reward_shot = self.backend.grab(reward_region)
            if self._handle_reward_screen(cfg, reward_shot, reward_region,
                                         all_templates, template_labels,
                                         reward_exclude_templates, reward_exclude_labels):
                if self._stop_event.is_set():
                    return False

        if self.session and self.session.bound:
            intended = self.session.promotion[1] if self.session.promotion else self.session.new_slot
            if slot_protection.is_protected(cfg,intended,self.session):
                self._log(f'第 {intended+1} 格受保护，保留干员并跳过投币。')
                self.session.promotion=None
                self.session.selling=None
                return True
        # 购买动画有时候比预计晚一点：找不到时在短时间窗口内再试几次，
        # 仍找不到就停止，绝不胡乱点别的位置。
        match = BodyMatch()
        bbox = (0, 0, 0, 0)
        for _ in range(5):
            match, bbox = find()
            if match.inliers >= cfg.sell_min_inliers:
                break
            if self._stop_event.wait(0.08):
                return False
        if match.inliers < cfg.sell_min_inliers:
            raise RuntimeError(
                "买后立即卖：在备战区没找到这张干员的本体"
                f"（内点 {match.inliers}/{match.matches}，需要 ≥{cfg.sell_min_inliers}）。"
                "请检查「备战区区域」和本体模板；已停止，没有继续刷新。"
            )

        sx = bbox[0] + match.x
        sy = bbox[1] + match.y
        guarded_slot=None
        if slot_protection.indices(cfg) or getattr(self.session,'protected',None):
            guarded_slot=slot_protection.slot_at(self._reward_layout(cfg),sx,sy)
            slot_protection.require_unprotected(cfg,guarded_slot,'出售或投币',self.session)
        if self.session:
            local=self.session.selling
            name=self.session.names[local]
            if not self.session.bound:raise RuntimeError('出售核验需要绑定游戏窗口、前台限制和备战区。')
            checked_layout=self._reward_layout(cfg)
            chosen=checked_layout.sale_center(sx,sy)
            chosen_slot=next(i for i in range(10) if checked_layout.target(i)==chosen)
            if self.session.slots.get(chosen_slot)!=name or chosen_slot not in self.session.ordinary|self.session.elites:
                raise RuntimeError('本体位置与持有记录不符，已取消投放金币和出售。')
            if self.session.promotion and self.session.promotion!=(local,chosen_slot):
                raise RuntimeError('检测到同名干员，精锐位置与合成记录不符。')
            if not self.session.promotion and chosen_slot!=self.session.new_slot:
                raise RuntimeError('同名干员不是本次新增格，未出售。')
        if use_coins:
            promoted=bool(self.session and self.session.promotion==(local,chosen_slot)
                          and chosen_slot in self.session.elites)
            if not self._use_equipment_coins(cfg, coin_templates, sx, sy, body, promoted=promoted,
                                             economy=bool(self.session and
                                                          self.session.roles[local]==fund_cycle.ECON)):
                return False
        cycle=getattr(self,'_cycle',None)
        if self.session and cycle and not cycle.before_sale(checked_layout,local,chosen_slot):
            return False
        if use_coins or (cycle and cycle.coins_settled):
            # 用完金币后重新在备战区找一次本体，确认位置后再点它按 X。
            # 干员待机动画会让个别帧的 SIFT 内点临时少于阈值，因此像初次定位一样重试几次。
            match = BodyMatch()
            bbox = (0, 0, 0, 0)
            for _ in range(7):
                match, bbox = find()
                if match.inliers >= cfg.sell_min_inliers:
                    break
                if self._stop_event.wait(0.08):
                    return False
            if match.inliers < cfg.sell_min_inliers:
                raise RuntimeError(
                    "买后自动用金币：用完金币后在备战区找不到刚买的干员（已重试 7 次），已停止。"
                )
            sx = bbox[0] + match.x
            sy = bbox[1] + match.y
        layout = None
        if cfg.target_window.strip():
            origin = self.backend.client_origin(cfg.target_window)
            size = self.backend.client_size(cfg.target_window)
            if not size or not origin:
                raise RuntimeError("无法确认备战格位，已取消出售。")
            layout = bench.Layout(origin, size, tuple(map(tuple, cfg.reward_boxes)))
            if self.session and layout!=checked_layout:
                raise RuntimeError("识别后窗口位置或尺寸已变化，已取消出售。")
            select_x, select_y = layout.sale_center(sx, sy)
        else:
            x,y,w,h = cfg.bench_region_tuple()
            if not (x<=sx<x+w and y<=sy<y+h):
                raise RuntimeError("本体位于备战区外，已取消出售。")
            select_x = round(x+(((sx-x)*10//w)+.5)*w/10)
            select_y = round(y+h*.5)
        # Migrate the former 80px leg offset. Only small fine-tuning is safe.
        if abs(cfg.sell_select_offset_y) <= 12:
            select_y += int(cfg.sell_select_offset_y)
        if self._stop_event.is_set():
            return False
        self._log(
            f"出售：本体特征点 ({sx}, {sy})，内点 {match.inliers}/{match.matches}"
            f" → 点击干员中心 ({select_x}, {select_y})"
        )
        require_foreground()
        baseline = layout.capture(self.backend) if layout else None
        if self.session and baseline is not None and self.session.row is not None:
            self.session.check_inventory(baseline)
        require_foreground()
        if self._stop_event.is_set():
            return False
        sale_slot=slot_protection.slot_at(layout,sx,sy) if layout else None
        if guarded_slot is not None and sale_slot!=guarded_slot:
            raise RuntimeError('用币后目标格位改变，已取消出售。')
        if self.session and abs(chosen[0]-select_x)>1:raise RuntimeError('用币后格位改变，停止出售。')
        self._transaction('选中待售干员')
        if layout and cfg.foreground_only:
            if not self._reward_guard(cfg,layout):
                return False
        else:
            require_foreground()
            if self._stop_event.is_set():
                return False
        if layout:
            slot_protection.require_unprotected(cfg,sale_slot,'选中干员',self.session)
        sale_started=time.monotonic()
        self.backend.click(select_x, select_y)

        if not sale_wait.after_selection(self,cfg,layout,baseline,name if self.session else ''):
            return False

        require_foreground()
        if layout and any(coin_feedback.clicked(self.backend.grab((*layout.origin,*layout.size)))):
            raise RuntimeError("当前选中的是装备，未发送出售键或拖卖。")
        if layout and not bench.selection_changed(baseline,layout.capture(self.backend)):
            raise RuntimeError("点击后没有确认选中反馈，未执行出售。")

        # 用完金币的干员：点击选中后它会被详情面板顶到另一个位置（录屏实测 x 约 1612→1166）。
        # 必须在选中后的新画面里再找一次本体，然后从新位置拖到右下角出售。
        # 这个拖拽方式是可选的（coin_sell_use_drag），默认走下面的按 X。
        if self.session:self.session.verify(layout,name)
        if self.session and not self._reward_guard(cfg,layout):
            return False
        drag_sale = use_coins and cfg.coin_sell_use_drag
        key = str(cfg.sell_key or "").strip().upper()
        if drag_sale and guarded_slot is not None:
            # Zoomed copies can shift across multiple cells. The independent
            # title check authorizes the selected unit, never another sprite.
            for i in baseline.occupied:
                if slot_protection.is_protected(cfg,i,self.session):
                    identity=self.session.slots.get(i) if self.session else ''
                    if not identity or identity=='未知' or identity==name:
                        raise RuntimeError('受保护格存在同名或未确认干员，已取消拖卖。')
        if drag_sale and self.session and any(
                self.session.slots.get(i) in (None,'','未知',name)
                for i in baseline.occupied if i!=sale_slot):
            # The zoomed whole-row search could find a different copy,
            # including a pre-run card with no explicit slot lock. Sell the
            # already targeted, name-verified selection via its configured key.
            drag_sale = False
            self._log(f'备战区还有同名或未确认干员，跳过放大后拖卖，仅对已核名的选中干员使用出售键 {key}。')
        if drag_sale:
            if not layout:
                raise RuntimeError("需要目标窗口才能在选中后定位拖卖起点。")
            # The zoomed sprite can move below the original bench rectangle.
            left,top=layout.point(155,498)
            right,bottom=layout.point(1730,945)
            box=(left,top,right-left,bottom-top)
            for _ in range(7):
                if not self._reward_guard(cfg,layout):
                    return False
                shot=self.backend.grab(box)
                if shot.shape[:2]!=(box[3],box[2]):
                    raise RewardSaleInterrupted("选中后截图不完整，已取消拖卖。")
                moved=find_body_match(shot,body,cfg.sell_min_inliers)
                if moved.inliers>=cfg.sell_min_inliers:
                    break
                if self._stop_event.wait(.08):
                    return False
            else:
                raise RuntimeError("选中后未重新找到本体，已取消拖卖。")
            dx,dy=moved.center or (moved.x,moved.y)
            if (dx,dy)==(0,0) or not (0 <= dx < box[2] and 0 <= dy < box[3]):
                raise RewardSaleInterrupted("选中后取景范围内无法确定干员中心，已取消拖卖。")
            drag_x,drag_y=left+dx,top+dy
            target_x,target_y=self._sell_drag_target(cfg)
            if not cfg.relative_to_window:
                target_x+=layout.origin[0]
                target_y+=layout.origin[1]
            if not self._reward_guard(cfg,layout):
                return False
            self._log(f"选中后重新定位干员中心 ({drag_x}, {drag_y})，拖到出售区。")
            try:
                if self.session:self.session.verify(layout,name)
                if not self._reward_guard(cfg,layout):
                    return False
                slot_protection.require_unprotected(cfg,sale_slot,'拖卖',self.session)
                self.backend.drag(drag_x,drag_y,target_x,target_y,hold_ms=cfg.coin_drag_hold_ms,
                                  steps=cfg.coin_drag_steps,step_ms=cfg.coin_drag_step_ms,
                                  stop_event=self._stop_event,target_window=cfg.target_window,
                                  expected_client=(*layout.origin,*layout.size))
            except InterruptedError:
                return False
            if not self._reward_guard(cfg,layout):
                return False
            delay=max(cfg.sell_after_key_ms,cfg.coin_after_drag_ms,350)
        else:
            require_foreground()
            if self._stop_event.is_set() or (layout and cfg.foreground_only and not self._reward_guard(cfg,layout)):
                return False
            if layout:
                slot_protection.require_unprotected(cfg,sale_slot,'按键出售',self.session)
            self.backend.key_tap(ord(key))
            self._log(f"买后立即卖：已按 {key}，检查是否售出…")
            delay=cfg.sell_after_key_ms
        if self._stop_event.wait(delay/1000):
            return False
        self._clear_sale_cursor(cfg,layout)
        if layout:
            # Use the selected slot, never infer a second target from proximity.
            # The pre-selection crop already matched the ledger by position.
            index = sale_slot
            reference = self.session.row if self.session and self.session.row is not None else baseline
            expected = flow.without(reference,{index})
        stable = 0
        for pause in sale_wait.feedback_delays(10, extend=layout is not None):
            if self._stop_event.wait(pause):
                return False
            require_foreground()
            if layout:
                if cfg.foreground_only and not self._reward_guard(cfg,layout):
                    return False
                current = layout.capture(self.backend).recognize(
                    self.front_library,expected,self._stop_event.is_set)
                if cfg.foreground_only and not self._reward_guard(cfg,layout):
                    return False
                gone = (np.std(current.gray)>12 and expected.empty<=current.empty
                        and baseline.empty<=current.empty and bench.restored(expected,current,index)
                        and bench.unresolved_static(expected,current))
            else:
                after,_ = find()
                gone = after.inliers < cfg.sell_min_inliers
            stable = stable+1 if gone else 0
            if stable >= 2:
                break
        else:
            raise RuntimeError("未确认原格变空，已停止，不重复出售。")
        if self.session:
            self.session.sold(index,current)
            self.session.promotion=None
        self.metrics.timing('出售',time.monotonic()-sale_started)
        self._log("买后立即卖：已确认售出，恢复刷新。")
        return True

    # ---- 主循环 ----
    def run(self) -> None:  # noqa: C901 - 调度循环故意写在一个地方，便于核对时序
        cfg = self.config
        clock = time.perf_counter
        started = clock()
        refresh_intervals=Counter()
        ui_token = game_ui.active.set(None)
        ui_attempts = 0
        ui_guard=game_ui.ScaleGuard(cfg.game_ui_mode,
            refresh_point=(cfg.click_x,cfg.click_y) if cfg.relative_to_window else None)
        tracker=None
        recorder_token=None
        previous_backend=None
        self._set(running=True, started_at=started, elapsed=0.0,
                  hits=0, score=0.0, funds=None, stop_reason="", last_error="")
        try:
            cfg.validate()
            # Bind only the engine copy. The UI shares the original backend.
            for_run=getattr(type(self.backend),'for_run',None)
            if for_run is not None:
                previous_backend=self.backend
                self.backend=for_run(previous_backend,self._stop_event,
                                     cfg.target_window if cfg.foreground_only else None)
            self.metrics=runtime_metrics.RuntimeMetrics(clock=clock,stall_s=max(30.,3*cfg.click_interval_ms/1000))
            self.speed=adaptive_speed.Controller(cfg.strategy.get('speed_mode','manual'), self._log)
            if cfg.relative_to_window and cfg.calibration_size:
                self.backend = viewport.for_window(self.backend, cfg.target_window, cfg.calibration_size)
                width,height = self.backend.actual
                self._log(f"分辨率适配：客户区 {width}×{height}，标定 {cfg.calibration_size[0]}×{cfg.calibration_size[1]}。")
            if cfg.reward_auto_sell or cfg.fund_cycle or (cfg.relative_to_window and cfg.bench_region_tuple()):
                self._log("正在载入本地正面识别库…")
                self.front_library = materials.library(front_library.load(),cfg)
                if self.front_library:
                    self._log(f"正面识别库已就绪：{len(set(self.front_library.names))} 个干员条目，"
                              f"{len(self.front_library)} 套外观，每套 {len(self.front_library.views)} 个姿态。")
                    if self.front_library.gameplay:
                        live=self.front_library.gameplay
                        self._log(f"已载入 {live.models} 套实战外观，{live.sample_count} 张录像样本。")
                else:
                    self._log("未找到正面识别库，将只使用备战区差异复核。")
            if cfg.reward_auto_sell and cfg.relative_to_window:
                size = self.backend.client_size(cfg.target_window)
                if size and (not 0 <= cfg.click_x < size[0] or not 0 <= cfg.click_y < size[1]
                             or cfg.region_left + cfg.region_width > size[0]
                             or cfg.region_top + cfg.region_height > size[1]):
                    raise ValueError(f"标定坐标超出 {size[0]}×{size[1]} 游戏窗口。"
                                     "请恢复标定时的分辨率，或重新标定区域与刷新点。")
            enabled_indices = cfg.enabled_template_indices()
            if not enabled_indices:
                raise ValueError("「干员图像识别」和「装备图像识别」里还没有启用的模板，请至少启用一张。")
            templates = load_templates([cfg.templates[i] for i in enabled_indices])
            if not templates:
                raise ValueError("没有可用的模板图片。")
            template_labels = [
                (str(cfg.template_names[i]).strip()
                 if i < len(cfg.template_names) and str(cfg.template_names[i]).strip()
                 else Path(cfg.templates[i]).stem)
                for i in enabled_indices
            ]
            # 干员模板才参与奖励选择和买卖干员流程；装备模板只走普通“识别→购买”。
            operator_local_indices = [
                local_i for local_i, original_i in enumerate(enabled_indices)
                if cfg.template_kind_at(original_i) == "operator"
            ]
            equipment_local_indices = [
                local_i for local_i, original_i in enumerate(enabled_indices)
                if cfg.template_kind_at(original_i) == "equipment"
            ]
            original_templates = templates
            operator_templates = [original_templates[i] for i in operator_local_indices]
            templates = [purchase_template(t, fund_cycle.role(cfg, enabled_indices[i]) == fund_cycle.ECON)
                         if i in operator_local_indices else t
                         for i, t in enumerate(original_templates)]
            operator_labels = [template_labels[local_i] for local_i in operator_local_indices]
            # 「领奖时排除干员」是独立于买牌模板的另一组图；只在自动处理晋升奖励时使用。
            reward_exclude_templates: list[TemplateImage] = []
            reward_exclude_labels: list[str] = []
            if cfg.reward_enabled:
                for i in cfg.enabled_reward_exclude_indices():
                    p = cfg.reward_exclude_templates[i]
                    try:
                        reward_exclude_templates.append(load_template(p))
                    except Exception as exc:
                        raise ValueError(f"「领奖排除干员」模板无法使用（{Path(p).name}）：{exc}") from exc
                    alias = (str(cfg.reward_exclude_names[i]).strip()
                             if i < len(cfg.reward_exclude_names) else "")
                    reward_exclude_labels.append(alias or Path(p).stem)
            money_min_funds = [
                max(0, int(cfg.template_min_funds[i]))
                if i < len(cfg.template_min_funds) else 0
                for i in enabled_indices
            ]
            need_money = any(v > 0 for v in money_min_funds)
            money_digit_templates: Optional[np.ndarray] = None
            if need_money or cfg.fund_cycle or cfg.strategy.get("reserve") or (cfg.money_region_tuple() and len(cfg.money_templates)>=10):
                try:
                    money_digit_templates = load_money_digit_templates(cfg.money_templates)
                    self._coin_digits=money_digit_templates
                except Exception as exc:
                    raise ValueError(f"资金数字模板不可用：{exc}") from exc
            region, base_click, _origin = self.screen_geometry()
            for t in templates:
                if t.width > region[2] or t.height > region[3]:
                    raise ValueError(
                        f"模板「{Path(t.path).name}」({t.width}x{t.height}) 比检测区域"
                        f"({region[2]}x{region[3]}) 还大，无法匹配。请重新截图或扩大检测区域。"
                    )

            # 给开启了“买后立即卖”或“精锐后再卖”的模板预先算好本体 SIFT 特征。
            # 字典的 key 是过滤后 templates 的下标（也就是 MatchResult.template_index）。
            auto_sell_bodies: dict[int, BodyTemplate] = {}
            elite_sell_bodies: dict[int, BodyTemplate] = {}
            for local_index, original_index in enumerate(enabled_indices):
                if cfg.template_kind_at(original_index) != "operator":
                    continue
                auto_flag = (original_index < len(cfg.template_auto_sell)
                             and cfg.template_auto_sell[original_index])
                elite_flag = (original_index < len(cfg.template_elite_sell)
                              and cfg.template_elite_sell[original_index])
                if not (auto_flag or elite_flag):
                    continue
                body_path = (cfg.template_bodies[original_index]
                             if original_index < len(cfg.template_bodies) else "")
                try:
                    body_tpl = load_body_template(body_path)
                except Exception as exc:
                    raise ValueError(
                        f"模板「{Path(cfg.templates[original_index]).name}」的干员本体模板无法使用：{exc}"
                    ) from exc
                if auto_flag:
                    auto_sell_bodies[local_index] = body_tpl
                if elite_flag:
                    elite_sell_bodies[local_index] = body_tpl

            coin_indices=set(cfg.use_coins_template_indices())
            auto_use_coins={local for local,original in enumerate(enabled_indices)
                            if original in coin_indices}
            coin_templates: list[TemplateImage] = []
            if auto_use_coins:
                if not cfg.coin_templates:
                    raise ValueError("已开启「买后自动用金币」，但没有可用的金币模板。")
                try:
                    coin_templates = load_templates(cfg.coin_templates)
                except Exception as exc:
                    raise ValueError(
                        "「金币识别模板」无法读取："
                        f"{exc}。请到「金币识别模板」重新截屏添加，或点「用内置」恢复。"
                    ) from exc

            template_desc = (
                f"{len(templates)}/{len(cfg.templates)} 张（已勾选）"
                if len(templates) != len(cfg.templates) else f"{len(templates)} 张"
            )
            template_desc += (
                f"（干员 {len(operator_templates)} 张、装备 {len(equipment_local_indices)} 张）"
            )
            self._log(
                "开始运行：连点间隔 {}ms，识别间隔 {}ms，阈值 {:.2f}，模板 {}".format(
                    cfg.click_interval_ms, cfg.detect_interval_ms, cfg.threshold, template_desc
                )
            )
            if cfg.reward_auto_sell:
                self._log("奖励出售已开启：先出售唯一新增的奖励干员，再按模板设置处理精锐。")
            if reward_exclude_templates:
                self._log(
                    "领奖排除干员已启用：" + "、".join(reward_exclude_labels)
                    + "（三选一里命中这些模板的选项会跳过）"
                )
            if auto_sell_bodies:
                sell_key = str(cfg.sell_key).strip().upper()
                sell_how = ("用完金币后拖到右下角出售；其他模板按 "
                            f"{sell_key}" if cfg.coin_sell_use_drag
                            else f"出售键 {sell_key}（用完金币后也按 X）")
                self._log(f"买后立即卖已开启：{len(auto_sell_bodies)} 张模板，{sell_how}")
            if elite_sell_bodies:
                elite_names = "、".join(template_labels[i] for i in elite_sell_bodies)
                self._log(
                    f"精锐后再卖已开启：{elite_names}（买下先留着，累计3张合成精锐；"
                    "领完精锐奖励后在备战区卖掉这张精锐）"
                )
            if cfg.fund_cycle:
                self._log("叠层组跳过装备格检查和金币投放。")
                if auto_use_coins:
                    self._log("经济组购入后核对装备格，转叠层前集中处理一次余币。")
            if auto_use_coins:
                self._log(f"买后自动用金币已开启：{len(auto_use_coins)} 张模板，金币模板 {len(coin_templates)} 张")
            # 低分辨率提醒：不阻止运行，但明确告诉用户为什么可能漏识/误识。
            # 模板与截图同分辨率、同窗口大小时识别才最稳；改过分辨率必须重截模板/重标区域。
            try:
                win_size = (self.backend.client_size(cfg.target_window)
                            if cfg.target_window.strip() else None)
            except Exception:
                win_size = None
            if win_size is not None:
                win_w, win_h = int(win_size[0]), int(win_size[1])
                if 0 < win_w < 1800 or 0 < win_h < 1000:
                    self._log(
                        f"分辨率提醒：目标窗口只有 {win_w}×{win_h}，低于约1920×1080。"
                        "低分辨率下小图标、资金数字和卡面更容易漏识或误识，建议调高游戏分辨率；"
                        "改过分辨率/窗口大小后必须重新截模板并标定区域。"
                    )
            if need_money:
                conditions = "，".join(
                    f"{template_labels[i]}≥{money_min_funds[i]}"
                    for i in range(len(templates)) if money_min_funds[i] > 0
                )
                self._log(f"最低资金条件已开启：{conditions}（读不到资金时只买没有资金条件的模板）")
            cycle = (fund_cycle.Cycle(self,cfg,enabled_indices,templates,template_labels,money_digit_templates,
                                      {**auto_sell_bodies,**elite_sell_bodies},coin_templates) if cfg.fund_cycle else None)
            if (cfg.fund_cycle or cfg.reward_auto_sell or elite_sell_bodies or auto_sell_bodies):
                import sale_identity
                self._log(f"出售前核验已就绪，已加载 {sale_identity.preload()} 个姓名。")
            self._cycle=cycle
            self.session=session=run_session.Session(self,cfg,enabled_indices,operator_local_indices,
                                                      template_labels,{**auto_sell_bodies, **elite_sell_bodies,
                                                                       **(cycle.bodies if cycle else {})})
            if session.recovery:
                session.recovery.speed=self.speed
            samples=bool(session.bound and session.opt.get('samples',True))
            tracker=miss_tracker.Tracker(self.diagnostic_root,templates,
                enabled=samples and session.opt.get('miss_tracking',True),log=self._log)
            if samples and session.opt.get('replay',False) and self.diagnostic_root:
                self.recorder=transaction_replay.Recorder(self.diagnostic_root,cfg,self.backend)
                recorder_token=viewport.observer.set(self.recorder.frame)
                self._log('异常回放已开启，仅在前台缓存游戏客户区，出错时保存到本机。')
            safe=safe_resume.Checkpoint(self,cfg,money_digit_templates,ui_guard)
            self._log(f'速度模式 {adaptive_speed.MODES[self.speed.mode]}，当前档位 {self.speed.label}。')
            if cfg.game_ui_mode!='off' and not session.bound:
                self._log('未绑定前台相对窗口和备战区，本轮沿用原始模板尺寸。')
            def active_operators():
                selected=[j for j in operator_local_indices if not cycle or cycle.roles[j]==(cycle.mode or fund_cycle.STACK)]
                selected=session.filter(selected) if session.progress.values else selected
                return [original_templates[j] for j in selected],[template_labels[j] for j in selected]
            refresh_deadline=0.
            last_refresh=None
            next_click = clock()
            next_detect = clock()
            rejected_gap = 0.

            def wait_after_veto(start):
                # First retry immediately. On repeated vetoes, count capture
                # and recognition time toward a bounded 4 / 8 / 16 ms cycle.
                nonlocal rejected_gap
                gap = min(rejected_gap, cfg.detect_interval_ms / 1000.)
                rejected_gap = min(.016, max(.004, 2 * rejected_gap))
                remaining = gap - (clock() - start)
                return remaining > .0005 and self._stop_event.wait(remaining)

            # single_trigger 的“已触发”记录： (模板索引, 匹配中心 x, 匹配中心 y)。
            # 用位置而不是一个全局布尔值，这样同一家商店里同时出现两张要买的牌
            # （例如锏 + 逻各斯）时，买完第一张还能继续买第二张；但同一张牌
            # 买下前的“确认购买”高亮不会被反复点击。
            blocked_match: Optional[tuple[int, int, int]] = None
            bought_slots=set()
            pointer_checks = 0
            current_deal=0
            reserve_holds=0

            def wait_for_reserve(amount, cost):
                # Use only confirmed readings for the strategy. A possible
                # late charge can withhold a click, never authorize one.
                nonlocal reserve_holds
                if not self._fund_guard.risks_reserve(amount, session.reserve, cost):
                    reserve_holds=0
                    return False
                reserve_holds+=1
                if reserve_holds==1:
                    self._log('刷新扣款尚未确认，暂缓操作以保护保留资金。')
                if reserve_holds>=20:
                    raise RuntimeError('无法确认刷新是否扣款，已停止以保护保留资金。请检查实际余额。')
                self._stop_event.wait(.09)
                return True

            def available_cards(image):
                # 已确认买下的格子可能仍在发光。只屏蔽本家商店已购格，
                # 让同名的另一格也能在初检、购买复核和刷新前末检中胜出。
                if not bought_slots:
                    return image
                visible=image.copy()
                for slot in bought_slots:
                    visible[:,round(slot*image.shape[1]/6):round((slot+1)*image.shape[1]/6)]=0
                return visible

            was_gated = False
            last_money_skip_msg = ""
            # 最近一次买下的模板（用于精锐后再卖：领完精锐奖励后知道该卖哪一张精锐）。
            last_bought_local: Optional[int] = None

            while not self._stop_event.is_set():
                can_refresh=False
                next_click=max(next_click,refresh_deadline)
                now = clock()
                self._set(elapsed=now - started)

                # 1) 左上角紧急停止
                if cfg.corner_stop:
                    cx, cy = self.backend.cursor_pos()
                    if cx <= 2 and cy <= 2:
                        self._requested_reason = "鼠标移到屏幕左上角，紧急停止"
                        break

                # 2) 前台窗口门控：不满足时完全不发鼠标事件
                if cfg.foreground_only and cfg.target_window.strip():
                    active = self.backend.is_foreground(cfg.target_window)
                    if not active:
                        if not was_gated:
                            safe.invalidate()
                            last_refresh=None
                            tracker.reset()
                            if self.recorder is not None:
                                self.recorder.clear()
                            self._update_metrics(active=False,busy=False)
                            self._log(f"等待「{cfg.target_window}」处于前台…")
                            session.action='等待游戏回到前台'
                            ui_guard.interrupt(force=True)
                            was_gated = True
                        self._stop_event.wait(0.03)
                        continue
                    if was_gated:
                        rejected_gap = 0.
                        session.stats["恢复"]+=1
                        if session.recovery:
                            session.recovery.resumed()
                        self._log("目标窗口已在前台，继续。")
                        was_gated = False
                        next_detect=clock()
                        continue

                self._update_metrics(active=True,busy=False)
                # 3) 识别。每次连点（刷新）期限到达时也强制先识别一次：
                #    否则如果识别间隔比连点间隔慢，某个商店画面可能在两次
                #    “识别间隔”之间就被下一次刷新盖掉，看起来就是“刷太快没识别出来”。
                if now >= next_detect or clock() >= next_click:
                    region, base_click, _origin = self.screen_geometry()
                    layout=self._reward_layout(cfg) if session.bound else None
                    capture_started=clock()
                    frame=viewport.Frame(self.backend,layout,clock=shop_recovery.monotonic) if layout else None
                    frame_time = max(0., clock()-now) if frame else 0.
                    shot = frame.grab(region) if frame else self.backend.grab(region)
                    self.metrics.timing('截图',clock()-capture_started)
                    operator_templates,operator_labels=active_operators()
                    if cfg.reward_enabled:
                        try:
                            reward_handled = self._handle_reward_screen(
                                cfg, shot, region, operator_templates, operator_labels,
                                reward_exclude_templates, reward_exclude_labels)
                        except (RewardOptionsExcluded, RewardSaleInterrupted):
                            raise
                        except Exception as exc:  # noqa: BLE001 - 单次奖励处理失败
                            if cfg.stop_on_error or cycle or session.bound:
                                raise
                            self._log(f"晋升奖励处理出错，已跳过并继续刷新：{exc}")
                            self._stop_event.wait(0.4)
                            now3 = clock()
                            next_detect = now3
                            next_click = now3
                            continue
                        if reward_handled:
                            self._purchase=None
                            # F9 may arrive in the middle of reward confirmation. _handle_reward_screen
                            # returns True on interruption so callers know it saw the screen, but that is
                            # NOT proof the choice was completed. Never claim reward / start selling after stop.
                            if self._stop_event.is_set():
                                break
                            elite_idx = session.promotion[0] if session.promotion else None
                            session.selling=elite_idx
                            last_bought_local = None
                            if elite_idx is not None and elite_idx in elite_sell_bodies:
                                self._log(
                                    f"精锐后再卖：精锐奖励已领取，开始在备战区出售"
                                    f"「{template_labels[elite_idx]}」的精锐…"
                                )
                                try:
                                    completed = self._sell_new_operator(
                                        cfg, elite_sell_bodies[elite_idx],
                                        use_coins=elite_idx in auto_use_coins,
                                        coin_templates=coin_templates,
                                        all_templates=operator_templates,
                                        template_labels=operator_labels,
                                        reward_exclude_templates=reward_exclude_templates,
                                        reward_exclude_labels=reward_exclude_labels,
                                    )
                                except (RewardOptionsExcluded, RewardSaleInterrupted):
                                    raise
                                except Exception as exc:  # noqa: BLE001 - 单次买后处理失败
                                    if cfg.stop_on_error or cycle or session.bound:
                                        raise
                                    self._log(
                                        "本次精锐后再卖处理出错，已跳过并继续刷新"
                                        f"（未勾选“出错时停止”）：{exc}"
                                    )
                                else:
                                    if not completed:
                                        break
                            session.selling=None
                            session.promotion=None
                            last_refresh=None
                            tracker.reset()
                            blocked_match = None
                            now3 = clock()
                            next_detect = now3
                            next_click = now3
                            continue
                    if cfg.game_ui_mode != 'off' and frame is not None and game_ui.active.get() is None:
                        setting = game_ui.resolve(frame.rgb,cfg.game_ui_mode,cfg.region_tuple())
                        if (setting is None and cfg.game_ui_mode == 'auto'
                                and isinstance(self.backend,viewport.Scaled)
                                and self.backend.actual != self.backend.reference
                                and not reward_pending(shot)):
                            # On a resampled shop, require agreement of both pixel
                            # phases and an independent freeze control. It may have
                            # moved too, so let the normal shop verifier check both HUD sizes.
                            candidate = game_ui.resolve(frame.rgb,'auto',cfg.region_tuple(),resampled=True)
                            if candidate:
                                token = game_ui.active.set(candidate)
                                try:
                                    if shop_recovery.state(frame.rgb) == 'normal':
                                        setting = candidate
                                finally:
                                    game_ui.active.reset(token)
                        if setting is None:
                            # Wait through transitions. Keep normal recovery for collapsed screens.
                            if shop_recovery.state(frame.rgb) == 'normal':
                                ui_attempts += 1
                                if ui_attempts >= 12:
                                    raise RuntimeError('无法确认游戏 UI 比例。请用截图测试检查六格，或手动指定比例。')
                                self._stop_event.wait(.065)
                                continue
                        else:
                            game_ui.active.set(setting)
                            self._log(f'游戏 UI {setting[0]}%（{game_ui.MODES[cfg.game_ui_mode]}），按商店文字比例适配，保留原标定。')
                    try:
                        settled=not session.recovery or session.recovery.ready(self,cfg,layout,shot,region,frame)
                    except RuntimeError as exc:
                        if self._idle_recheck(safe,layout,exc,frame):
                            next_detect=clock()
                            continue
                        if self._stop_event.is_set():break
                        raise
                    if not settled:
                        ui_guard.interrupt()
                        # Never shorten the click deadline while waiting for new cards.
                        shop_recovery.wait_refresh(self._stop_event,session.recovery.sample_delay(frame_time))
                        next_detect=clock()
                        continue
                    if frame is not None and cfg.game_ui_mode!='off':
                        prior_ui=game_ui.active.get()
                        try:
                            ui_valid=ui_guard.ready(frame.rgb,cfg.region_tuple())
                        except RuntimeError as exc:
                            if self._idle_recheck(safe,layout,exc,frame):
                                next_detect=clock()
                                continue
                            if self._stop_event.is_set():break
                            raise
                        if not ui_valid:
                            new_ui=game_ui.active.get()
                            if new_ui and prior_ui!=new_ui:
                                self._log(f"商店比例已重新确认为 {new_ui[0]}%，重新取图后继续。")
                            self._stop_event.wait(.065)
                            next_detect=clock()
                            continue
                    if session.recovery and session.recovery.deal!=current_deal:
                        # 点击刷新不等于成功换牌。未换牌重试时仍需保护已购格。
                        current_deal=session.recovery.deal
                        bought_slots.clear()
                        pointer_checks = 0
                        blocked_match=None
                    if session.pending is not None:
                        raise RuntimeError('购买后未找到晋升选项，停止以免误卖。')
                    if session.scan(layout):
                        next_detect=next_click=clock()
                        continue
                    tracker.observe(shot)
                    try:
                        session.reconcile(layout,frame)
                    except RuntimeError as exc:
                        if self._idle_recheck(safe,layout,exc,frame):
                            next_detect=clock()
                            continue
                        if self._stop_event.is_set():break
                        raise
                    safe.mark(layout)
                    counts=session.count()
                    full=session.row is not None and not session.row.empty
                    allowed=list(range(len(templates)))
                    current_funds=None
                    last_chance=False
                    if cycle:
                        try:
                            current_funds=cycle.read(frame)
                        except RuntimeError as exc:
                            if self._idle_recheck(safe,layout,exc,frame):
                                next_detect=clock()
                                continue
                            if self._stop_event.is_set():break
                            raise
                        if current_funds is None:
                            self.metrics.result(False,'资金未读出')
                        if session.recovery and session.recovery.wait_for_paid_deal(self,current_funds):
                            next_detect=clock()
                            continue
                        old_mode=cycle.mode
                        if (session.opt.get('last_chance') and old_mode and not session.last_attempt
                                and current_funds is not None and cycle.desired(current_funds)!=old_mode):
                            last_chance=True
                            session.last_attempt=True
                        elif not cycle.update(current_funds):
                            if cycle.mode!=old_mode:
                                tracker.reset()
                                if old_mode is not None:
                                    safe.invalidate()
                                last_refresh=None
                                blocked_match=last_bought_local=self._purchase=None
                            self._stop_event.wait(.09)
                            next_detect=next_click=clock()
                            continue
                        allowed=cycle.allowed()
                    elif money_digit_templates is not None:
                        reading=self._read_money(cfg,money_digit_templates,frame)
                        current_funds=reading[0] if reading else None
                        self._set(funds=current_funds)
                        if current_funds is None and (need_money or session.reserve or
                                (session.recovery and session.recovery.retry_needs_balance)):
                            session.bad_money+=1
                            self.metrics.result(False,'资金未读出')
                            if session.bad_money>=20:
                                exc=RuntimeError('无法确认资金，已停止购买和刷新。')
                                if self._idle_recheck(safe,layout,exc,frame):
                                    next_detect=clock()
                                    continue
                                if self._stop_event.is_set():break
                                raise exc
                            self._stop_event.wait(.09)
                            next_detect=next_click=clock()
                            continue
                        session.bad_money=0
                        if session.recovery and session.recovery.wait_for_paid_deal(self,current_funds):
                            next_detect=clock()
                            continue
                    self._update_metrics()
                    allowed=session.filter(allowed)
                    eligible=[i for i in allowed if money_min_funds[i]==0 or
                              (current_funds is not None and current_funds>=money_min_funds[i])]
                    if last_chance:
                        eligible=[i for i in eligible if counts.get(i)==2]
                    recognition_start=clock()
                    result,cost=session.choose(available_cards(shot),templates,eligible,counts,full,current_funds,last_chance)
                    self.metrics.timing('识别',clock()-recognition_start)
                    if last_chance and result.score<cfg.threshold:
                        next_detect=next_click=clock()
                        continue
                    can_refresh=not last_chance
                    self._set(score=clamp_score(result.score))

                    if cfg.single_trigger and blocked_match is not None:
                        same_match = (
                            result.template_index == blocked_match[0]
                            and abs(result.center[0] - blocked_match[1]) <= 5
                            and abs(result.center[1] - blocked_match[2]) <= 5
                        )
                        if not same_match or result.score < cfg.threshold - 0.03:
                            # 原来那张已经消失 / 分数回落，或者最高匹配换成了另一张牌
                            blocked_match = None

                    ready = (result.template_index >= 0 and result.score >= cfg.threshold
                             and (not cfg.single_trigger or blocked_match is None))
                    verify_frame = None

                    if ready and (session.bound or cycle or session.reserve or cfg.verify_click or templates[result.template_index].stack_name):
                        # 防刷新竞态：刚看到模板时先暂停连点（不用再点刷新），
                        # 等一小会儿后重新截图。只要还是同一张模板就算数：
                        # 1) 22:08 的 9.47s，落位动画让中心从 (448,319) 移到 (448,295)，
                        #    旧代码的 ±5px 判定会把同一张牌误当成“画面变了”；
                        # 2) 22:31 的 28.7s，刷新光效渐暗让分数从 0.934 掉到 0.841，
                        #    旧代码的复核要求仍 ≥0.88，同样会放弃。现在允许同模板
                        #    比阈值低 0.10 以内，且按复核到的最新中心和分数点击。
                        # 如果复核时换成了别的模板，或分数掉超过容差，才放弃。
                        if cfg.verify_delay_ms > 0:
                            self._stop_event.wait(cfg.verify_delay_ms / 1000.0)
                        if self._stop_event.is_set():
                            break
                        region, base_click, _origin = self.screen_geometry()
                        # 只复核最初选中的那一张。不能拿「所有模板的最高分」来比：
                        # 若最高分那张因资金不够被跳过、改选了分数稍低的买得起
                        # 的牌，这里会再次看到那张买不起的牌而误判「不是同一张」。
                        verified_at=clock()
                        # Keep the complete shop and all ten bench slots in the
                        # same independent post-delay observation. A later money
                        # check still requires an independent post-money image.
                        if (layout and result.template_index in operator_local_indices
                                and not (cycle or session.reserve or money_min_funds[result.template_index])):
                            if not self._reward_guard(cfg,layout):break
                            verify_frame=viewport.purchase_frame(self.backend,layout,region)
                            verify_shot=verify_frame.grab(region)
                        else:
                            verify_shot=viewport.shop_grab(self.backend,region)
                        if reward_pending(verify_shot) or game_ui.purchase_rising(verify_shot):
                            if wait_after_veto(now):break
                            next_detect=next_click=clock()
                            continue
                        check = shop_slots.verify(available_cards(verify_shot), templates[result.template_index], result)
                        self._set(score=clamp_score(check.score))
                        still_same = verify_same_match(result, check, cfg.threshold)
                        if session.bound or templates[result.template_index].stack_name:
                            still_same = (still_same and check.score>=cfg.threshold
                                          and abs(check.center[0]-result.center[0]) < region[2]/12)
                        if session.reserve or last_chance:
                            still_same=still_same and cost is not None and shop_prices.price(verify_shot,check.center[0])==cost
                        if not still_same:
                            self.speed.anomaly('点击前卡面改变')
                            self.metrics.result(False,'同格购买复核未通过')
                            if wait_after_veto(now):
                                break
                            # 画面在点击前变了（刷新出了下一家商店）：不点击，重新识别。
                            now3 = clock()
                            next_detect = now3
                            next_click = now3
                            continue
                        verify_need = (money_min_funds[result.template_index]
                                       if result.template_index < len(money_min_funds) else 0)
                        # 切组和资金保留分支在下方统一复读并核对最低资金。
                        if verify_need > 0 and not (cycle or session.reserve):
                            money_check = self._read_money(cfg, money_digit_templates)
                            funds_after = money_check[0] if money_check is not None else None
                            self._set(funds=funds_after)
                            if funds_after is None:
                                self._log(
                                    f"复核：读不到资金数字，不能确认资金 ≥{verify_need}，"
                                    "这次先不点。"
                                )
                                now3 = clock()
                                next_detect = now3
                                next_click = now3
                                continue
                            if funds_after < verify_need:
                                self._log(
                                    f"复核：当前资金 {funds_after}，已不足 "
                                    f"「{template_labels[result.template_index]}」所需的 ≥{verify_need}，"
                                    "这次先不点。"
                                )
                                now3 = clock()
                                next_detect = now3
                                next_click = now3
                                continue
                            self._log(
                                f"复核：当前资金 {funds_after}，仍满足 "
                                f"「{template_labels[result.template_index]}」的 ≥{verify_need} 条件"
                            )
                        if (check.center != result.center
                                or check.score < cfg.threshold
                                or abs(check.score - result.score) > 0.03):
                            self._log(
                                f"复核：{Path(templates[result.template_index].path).name} "
                                f"分数 {result.score:.3f}→{check.score:.3f}，"
                                f"中心 {result.center}→{check.center}，仍是同一张，"
                                "按复核到的最新位置点击"
                            )
                        result = check

                    if ready and (cycle or session.reserve):
                        verified=cycle.read() if cycle else (self._read_money(cfg,money_digit_templates) or (None,))[0]
                        if (verified is None or (cycle and not last_chance and cycle.desired(verified)!=cycle.mode)
                                or (last_chance and (verified!=current_funds or cycle.desired(verified)==cycle.mode))
                                or (session.reserve and (cost is None or verified-cost<session.reserve))
                                or result.template_index not in allowed
                                or (cost is not None and verified<cost)
                                or verified<money_min_funds[result.template_index]
                                or not self.backend.is_foreground(cfg.target_window)):
                            self._stop_event.wait(.08)
                            next_click=next_detect=clock()
                            continue
                        if session.reserve and wait_for_reserve(verified, cost):
                            next_click=next_detect=clock()
                            continue
                    if ready and layout and not self._reward_guard(cfg,layout):break
                    if ready:
                        last_refresh=None
                        self._purchase = None
                        if result.template_index in operator_local_indices:
                            if layout and verify_frame is None:
                                verify_frame=viewport.purchase_frame(self.backend,layout,region)
                                fresh=verify_frame.grab(region)
                                if not self._same_purchase(fresh,available_cards(fresh),result,
                                        templates[result.template_index],cfg.threshold,cost,
                                        bool(session.reserve or last_chance)):
                                    if wait_after_veto(now):break
                                    next_detect=next_click=clock()
                                    continue
                            if layout and not self._reward_guard(cfg,layout):break
                            observed=session.reconcile(layout,verify_frame) if layout else None
                            self._remember_purchase(cfg,result.template_index,observed,layout)
                            if self._stop_event.is_set():break
                            session.prepare_purchase(result.template_index,self._purchase)
                        if layout and not self._reward_guard(cfg,layout):break
                        # The third-card baseline can take two extra captures.
                        # Recheck a stale choice after a stall, never on a normal short path.
                        if layout and clock()-verified_at>=.100:
                            fresh=viewport.shop_grab(self.backend,region)
                            if not self._same_purchase(fresh,available_cards(fresh),result,
                                    templates[result.template_index],cfg.threshold,cost,
                                    bool(session.reserve or last_chance)):
                                self._purchase=None
                                session.merge_candidate=None
                                self._log("购买前等待较久，最新商店与原选择不符，本轮不点击。")
                                next_detect=next_click=clock()
                                continue
                            if not self._reward_guard(cfg,layout):break
                        self._set(hits=self.state.hits + 1)
                        rejected_gap = 0.
                        hit_no = self.state.hits
                        tx = region[0] + result.center[0] + cfg.offset_x
                        ty = region[1] + result.center[1] + cfg.offset_y
                        clicks = max(1, int(cfg.hit_clicks))
                        suffix = f" ×{clicks}" if clicks > 1 else ""
                        self._log(
                            f"命中 #{hit_no}：匹配 {result.score:.3f}（{Path(templates[result.template_index].path).name}）"
                            f" → 点击 ({tx}, {ty}){suffix}"
                        )
                        session.action=f'购买 {session.names[result.template_index]} ({tx}, {ty})'
                        self.metrics.result(True)
                        self._transaction(session.action)
                        safe.invalidate()
                        if session.recovery:
                            session.recovery.purchasing()
                        action_start = clock()
                        # 卫戍协议买干员：第一次点卡片是“选中”，再点一次“确认购买”。
                        # 两次点击之间沿用「连点间隔」；只点一次只会选中、不会买下。
                        for click_i in range(clicks):
                            if self._stop_event.is_set():
                                break
                            if self._purchase and not self._reward_guard(cfg,self._purchase.layout):
                                break
                            if layout and not self._reward_guard(cfg,layout):break
                            if not layout:
                                if cfg.corner_stop:
                                    cx,cy=self.backend.cursor_pos()
                                    if cx<=2 and cy<=2:
                                        self.request_stop("鼠标移到屏幕左上角，紧急停止")
                                        break
                                if cfg.relative_to_window and self.screen_geometry()[0]!=region:
                                    raise RuntimeError("购买前目标窗口已移动，取消购买。")
                                if cfg.foreground_only and not self.backend.is_foreground(cfg.target_window):
                                    raise RuntimeError("购买前目标窗口已失焦，取消购买。")
                                if self._stop_event.is_set():
                                    break
                            self.backend.click(tx, ty)
                            if click_i + 1 < clicks:
                                if self._stop_event.wait(max(0.01, cfg.click_interval_ms / 1000.0)):
                                    break
                        if self._stop_event.is_set():
                            break
                        purchase_at=clock()
                        self._fund_guard.purchase(cost)
                        session.planner.clicked(result,full,shot)
                        if self._purchase:
                            self._observe_purchase(cfg,.045)
                            self._observe_purchase(cfg,.085)
                        if cfg.single_trigger:
                            blocked_match = (result.template_index, result.center[0], result.center[1])

                        # 精锐后再卖：先不卖。等之后出现精锐奖励（三张合成）并领取完，
                        # 顶部的晋升奖励分支会用这里的最近购买记录找到该精锐并卖掉。
                        last_bought_local = result.template_index
                        session.selling=result.template_index
                        session.buy(result.template_index,layout,region)
                        if self._stop_event.is_set():break
                        # A purchase after an unchanged refresh is not a new shop.
                        tracker.reset()
                        pointer_checks = 0
                        if session.bound and result.template_index in operator_local_indices:
                            if session.pending is None:
                                self.speed.observe('purchase',clock()-purchase_at)
                            bought_slots.add(min(5,6*result.center[0]//region[2]))
                        if result.template_index in elite_sell_bodies:
                            if cycle and not cycle.after_purchase(layout,result.template_index):
                                break
                            self._log(
                                f"精锐后再卖：「{template_labels[result.template_index]}」已买下，先留着；"
                                "出现精锐奖励并领完后再卖。"
                            )

                        # 3.5) 买后立即卖：在备战区找本体 → 点击 → 按出售键 → 确认售出
                        if result.template_index in auto_sell_bodies:
                            try:
                                completed = self._sell_new_operator(
                                    cfg, auto_sell_bodies[result.template_index],
                                    use_coins=result.template_index in auto_use_coins,
                                    coin_templates=coin_templates,
                                    all_templates=operator_templates,
                                    template_labels=operator_labels,
                                    reward_exclude_templates=reward_exclude_templates,
                                    reward_exclude_labels=reward_exclude_labels,
                                )
                            except (RewardOptionsExcluded, RewardSaleInterrupted):
                                raise
                            except Exception as exc:  # noqa: BLE001 - 单次买后处理失败
                                if cfg.stop_on_error or cycle or session.bound:
                                    raise
                                self._log(
                                    "本次买后处理出错，已跳过并继续刷新"
                                    f"（未勾选“出错时停止”）：{exc}"
                                )
                            else:
                                if not completed:
                                    break

                        # 4) 触发后等待：从首次触发算起。期间不识别也不连点
                        if session.pending is None:
                            session.selling=None
                        pause_until=action_start+self.speed.delay('purchase',cfg.after_trigger_ms/1000.)
                        self._stop_event.wait(max(0.0, pause_until - clock()))
                        now2 = clock()
                        next_detect = now2
                        next_click = now2
                        continue

                    # 从这一轮「开始截图」的时刻算下一次识别，而不是等截图+匹配
                    # 全部做完之后再额外加 detect_interval。后者实测让一轮变成
                    # 截图约110ms + 奖励检查约10ms + 模板匹配约73ms + 间隔80ms
                    # ≈ 280ms；有的目标商店只显示约230ms，就会随机被刷新漏掉。
                    # 改成按开始时间排期后，一轮约190ms，目标是≥80ms就立刻下一轮。
                    next_detect=now+self.speed.delay('detect',cfg.detect_interval_ms/1000.)

                # 5) 常规连点
                # When a stable row is ready just before the deadline, keep the
                # final fresh shop check, without running a third inventory scan.
                lead=(session.recovery.capture_lead
                      if can_refresh and session.recovery and not session.reserve else 0.)
                if (can_refresh and session.recovery
                        and 0 < next_click-clock() <= (.080 if next_detect>=next_click else .035)):
                    if self._stop_event.wait(max(0.,next_click-lead-clock())):
                        break
                if can_refresh and clock() >= next_click-lead:
                    session.planner.check_refresh(eligible,counts,full)
                    if session.limit and session.refreshes>=session.limit:
                        self.request_stop('达到连续刷新上限');break
                    if session.reserve:
                        reread=self._read_money(cfg,money_digit_templates)
                        if not reread or reread[0]!=current_funds:
                            next_detect=next_click=clock()
                            self._stop_event.wait(.08)
                            continue
                    if session.reserve and (current_funds is None or current_funds<=session.reserve):
                        self.request_stop('已到资金保留下限');break
                    if session.reserve and wait_for_reserve(current_funds, 1):
                        next_detect=next_click=clock()
                        continue
                    if layout and not self._reward_guard(cfg,layout):break
                    region, base_click, _origin = self.screen_geometry()
                    if self._stop_event.is_set() or (cfg.foreground_only and not self.backend.is_foreground(cfg.target_window)):
                        continue
                    if session.recovery:
                        if operator_local_indices and self._clear_shop_cursor(cfg, layout, region, bought_slots):
                            # Discard the obscured observation. Re-evaluate the whole
                            # shop, including balance and eligibility, on a fresh frame.
                            next_detect=clock()
                            continue
                        # A target appearing during a slow OCR/bench check vetoes refresh.
                        while True:
                            capture_start=clock()
                            latest=viewport.shop_grab(self.backend,region)
                            captured=clock()
                            session.recovery.final_capture(captured-capture_start,captured<next_click)
                            if (not session.recovery.still_current(latest) or reward_pending(latest)
                                    or game_ui.purchase_rising(latest)):
                                can_refresh=False
                                break
                            final=session.choose(available_cards(latest),templates,eligible,counts,full,current_funds)[0]
                            if (final.template_index>=0 and final.score>=cfg.threshold
                                    and not (blocked_match and final.template_index==blocked_match[0]
                                             and abs(final.center[0]-blocked_match[1])<=5
                                             and abs(final.center[1]-blocked_match[2])<=5)):
                                can_refresh=False
                                break
                            if captured>=next_click:
                                break
                            # If capture became faster, discard this early frame.
                            # Check a fresh shop after the actual deadline.
                            if (self._stop_event.wait(max(0.,next_click-clock()))
                                    or not self._reward_guard(cfg,layout)):
                                can_refresh=False
                                break
                        if not can_refresh:
                            if wait_after_veto(now):
                                break
                            next_detect=clock()
                            continue
                        # The game may still draw its own cursor even though the
                        # OS hotspot has left the shop. Veto only. Never buy a
                        # partially read label or reuse this frame as evidence.
                        keys = tuple(getattr(templates[i], 'shop_text', '') for i in eligible
                                     if i in operator_local_indices and (not full or counts.get(i)==2))
                        obscured = shop_cursor.covered_slot(latest, keys, bought_slots, checked_shop=True)
                        if obscured is not None:
                            if not self._reward_guard(cfg, layout):
                                break
                            pointer_checks += 1
                            if pointer_checks > 32:
                                raise RuntimeError(f"第 {obscured+1} 格卡名持续被游戏指针遮挡，未刷新。请移开指针后重新开始。")
                            moved = False
                            if pointer_checks == 1:
                                self._log(f"第 {obscured+1} 格文字被游戏指针遮挡，暂缓刷新，移开后重新识别。")
                                moved = self._clear_shop_cursor(cfg, layout, region, bought_slots, visible=True)
                            if not moved and self._stop_event.wait(.065):
                                break
                            next_detect = clock()
                            continue
                        pointer_checks = 0
                        if not self._reward_guard(cfg,layout):break
                    if clock()<next_click:
                        continue
                    self.metrics.result(True)
                    session.action=f'刷新 {base_click}'
                    clicked_at=clock()
                    self.backend.click(base_click[0], base_click[1])
                    rejected_gap = 0.
                    if last_refresh is not None:
                        refresh_intervals[round(1000*(clicked_at-last_refresh),1)]+=1
                        self.metrics.timing('刷新',clicked_at-last_refresh)
                    last_refresh=clicked_at
                    if not session.recovery:
                        blocked_match=None
                    self._fund_guard.refresh(reserve=session.reserve)
                    session.stats['刷新']+=1
                    session.refreshes+=1
                    if session.recovery:
                        session.recovery.refreshed(current_funds)
                        tracker.refreshed(latest,eligible,bought_slots,current_funds,session.reserve,
                                          counts,full,previous=shot,number=session.stats['刷新'])
                    refresh_deadline=next_click=clicked_at+self.speed.delay('refresh',cfg.click_interval_ms/1000.)
                    if session.recovery:
                        # Start expensive captures earlier, leaving room for a second frame.
                        next_detect=session.recovery.first_sample(
                            clicked_at,next_click,self.speed.delay('detect',cfg.detect_interval_ms/1000.),frame_time)

                # 6) 睡到下一个日程点（但保持对停止信号的敏感）
                now = clock()
                timeout = max(0.0, min(next_detect - now, next_click - now, 0.05))
                if timeout > 0.:
                    if session.recovery:
                        shop_recovery.wait_refresh(self._stop_event,timeout)
                    else:
                        self._stop_event.wait(timeout)

        except InterruptedError as exc:
            if not self._stop_event.is_set():
                self._set(last_error=str(exc))
                self._log(f"已停止：{exc}")
        except Exception as exc:  # noqa: BLE001 - 工作线程必须把错误交回界面
            self._set(last_error=str(exc))
            if self.recorder is not None and not self._stop_event.is_set():
                self._diagnostic_step('回放标记', self.recorder.error, str(exc))
            if self.session:
                if '资金' in str(exc):self.session.stats['资金异常']+=1
                self._diagnostic_step('保存困难样本', self.session.log_error, str(exc))
            self._log(f"出错，已停止：{exc}")
            self._diagnostic_step('记录异常指标', self.metrics.result, False, str(exc))
            if self.recorder is not None and not self._stop_event.is_set():
                try:
                    path=self.recorder.finish(str(exc),stop_event=self._stop_event)
                    if path:
                        note = '。' + self.recorder.warning if self.recorder.warning else ''
                        self._log(f'交易回放已保存到本机 {path.name}{note}')
                    elif self.recorder.warning:
                        self._log('交易回放未保存，'+self.recorder.warning)
                except Exception as err:
                    self._log(f'交易回放保存失败，{err}')
        finally:
            if previous_backend is not None:
                self.backend=previous_backend
            if recorder_token is not None:
                self._diagnostic_step('解除回放监听', viewport.observer.reset, recorder_token)
                self._diagnostic_step('释放回放缓存', self.recorder.clear)
                self.recorder=None
            if tracker is not None:
                self._diagnostic_step('结束漏买复查', tracker.close)
            self._diagnostic_step('更新结束统计', self._update_metrics)
            self._diagnostic_step('结算本轮统计', self.metrics.finish)
            game_ui.active.reset(ui_token)
            self._cycle=None
            try:
                shop_recovery.release_captures()
            except Exception as cleanup_error:
                self._log(f"截图缓冲释放失败：{cleanup_error}")
            elapsed = clock() - started
            if self._requested_reason:
                reason = self._requested_reason
            elif self.state.last_error:
                reason = "出错停止"
            else:
                reason = "已停止"
            self._set(running=False, elapsed=elapsed, stop_reason=reason)
            if refresh_intervals:
                total,p50,p95=_interval_summary(refresh_intervals)
                self._log(f"连续刷新间隔 {total} 次，中位 {p50:.0f} ms，"
                          f"95% 不超过 {p95:.0f} ms，设置下限 {cfg.click_interval_ms} ms（不跨购买）。")
            self._log(f"已停止（运行 {elapsed:.1f} 秒，命中 {self.state.hits} 次）")
            if self._finished_callback:
                try:
                    self._finished_callback()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 配置文件辅助
# ---------------------------------------------------------------------------


def save_config_file(path: str | Path, config: ClickerConfig, *, expected=...) -> bytes:
    """只替换可读的配置。界面传入上次读取的内容，防止覆盖外部修改。"""
    p = Path(path)
    previous = _config_bytes(p)
    if expected is not ... and previous != expected:
        raise ValueError("配置文件已在程序外更改。为保留文件，请重新启动后再修改。")
    data = _decode_config(previous)[0] if previous is not None else {}
    data.update(config.to_dict())  # 保留其他版本新增的字段
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    _decode_config(raw)
    if previous == raw:
        return raw
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_config_write(p, raw, previous)
    return raw


def _replace_config(tmp: Path, path: Path, expected: bytes | None) -> None:
    """Retry a brief Windows file lock without overwriting a newer revision."""
    for delay in (0, .025, .075, .15):
        if delay:
            time.sleep(delay)
        try:
            if _config_bytes(path) != expected:
                raise OSError("配置文件已在程序外更改，请重新启动后再修改。")
            tmp.replace(path)
            return
        except OSError as exc:
            if delay == .15 or getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise


def _atomic_config_write(path: Path, raw: bytes, previous: bytes | None = None, *, rotate=True) -> None:
    import os
    import tempfile

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                         suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if previous is None or not rotate:
            _replace_config(tmp, path, previous)
            return
        # 新内容已落盘再轮换备份，磁盘写满时不丢旧标定。
        backup = path.with_suffix(path.suffix + ".bak")
        older = _config_bytes(backup)
        if older != previous:
            _atomic_config_write(backup, previous, older, rotate=False)
        try:
            _replace_config(tmp, path, previous)
        except OSError:
            # 主文件只读或被占用。仅撤销本次轮换，保留外部更新。
            if older != previous and _config_bytes(backup) == previous:
                if older is None:
                    backup.unlink(missing_ok=True)
                else:
                    _atomic_config_write(backup, older, previous, rotate=False)
            raise
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _config_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _unique_config_keys(pairs) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("配置项重复，请检查文件。")
        data[key] = value
    return data


def _check_config_values(value) -> None:
    if isinstance(value, str):
        value.encode("utf-8")  # 拒绝 JSON 中的孤立代理字符，Tk 无法显示它们。
        if "\0" in value:
            raise ValueError("配置中含有空字符。")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("配置中的数字必须为有限值。")
    elif isinstance(value, list):
        for part in value:
            _check_config_values(part)
    elif isinstance(value, dict):
        for key, part in value.items():
            _check_config_values(key)
            _check_config_values(part)


def _same_config_value(raw, decoded) -> bool:
    # Python 中 True == 1，不能让 bool("false") 等转换悄悄开启自动操作。
    if isinstance(decoded, bool) or isinstance(raw, bool):
        return raw is decoded
    if isinstance(decoded, list):
        return (isinstance(raw, list) and len(raw) == len(decoded)
                and all(_same_config_value(a, b) for a, b in zip(raw, decoded)))
    return raw == decoded


def _decode_config(raw: bytes) -> tuple[dict, ClickerConfig]:
    """允许旧版缺少字段和未完成的标定，但不能把错误类型静默转换成有效设置。"""
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_config_keys)
        if not isinstance(data, dict):
            raise ValueError("配置文件应为 JSON 对象。")
        _check_config_values(data)
        cfg = ClickerConfig.from_dict(data)
    except (RecursionError, OverflowError, TypeError) as exc:
        raise ValueError("配置文件的格式或数值无效。") from exc
    for item in fields(cfg):
        if item.name not in data:
            continue
        original = data[item.name]
        decoded = getattr(cfg, item.name)
        if (decoded is None and item.default is not None) or not _same_config_value(original, decoded):
            raise ValueError(f"配置项「{item.name}」的类型或内容无效。")
    if not isinstance(cfg.strategy.get("targets", {}), dict):
        raise ValueError("盟约目标的格式无效。")
    return data, cfg


def load_config_snapshot(path: str | Path) -> tuple[ClickerConfig, bytes | None]:
    raw = _config_bytes(Path(path))
    if raw is None:
        return ClickerConfig(), None
    return _decode_config(raw)[1], raw


def load_config_file(path: str | Path) -> ClickerConfig:
    return load_config_snapshot(path)[0]
