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
import coin_feedback
import coin_probe
import coin_decision
import stack_cards
import fund_cycle
import fund_guard
import run_session
import shop_prices
import regions
import viewport
import reward_flow as flow

APP_NAME = "卫戍自动倒转助手"
VERSION = "2.11.5"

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
        """返回已开启“买后立即卖”的模板下标；旧配置没有该列表时全部为关。"""
        flags = self.template_auto_sell
        return [i for i in range(len(self.templates)) if i < len(flags) and bool(flags[i])]

    def elite_sell_template_indices(self) -> list[int]:
        """返回已开启“精锐后再卖”的模板下标；旧配置没有该列表时全部为关。"""
        flags = self.template_elite_sell
        return [i for i in range(len(self.templates)) if i < len(flags) and bool(flags[i])]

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

    def validate(self) -> None:
        """检查是否可以开始运行；不合法时抛出带中文说明的 ValueError。"""
        if self.click_x is None or self.click_y is None:
            raise ValueError("请先设置「连点位置」（可以点右侧的「拾取」）。")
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
        if not self.templates:
            raise ValueError("请先添加至少一张「识别图像」。")
        if not self.enabled_template_indices():
            raise ValueError("「干员图像识别」和「装备图像识别」里还没有启用的模板，请至少启用一张。")
        for i in self.equipment_template_indices():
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
            if not (0.0 < self.money_digit_threshold <= 1.0):
                raise ValueError("「资金数字匹配阈值」需要在 0.00 ~ 1.00 之间。")
            if len(self.money_templates) < 10:
                raise ValueError("资金数字模板不完整（需要 0~9 共10张内置模板）。")
        if self.relative_to_window and not self.target_window.strip():
            raise ValueError("已勾选「坐标相对目标窗口」，请填写目标窗口标题（例如：明日方舟）。")
        if self.foreground_only and not self.target_window.strip():
            raise ValueError("已开启「仅当目标窗口在前台时点击」，请填写目标窗口标题。")
        if not (0.80 <= self.ui_font_scale <= 1.40):
            raise ValueError("「界面字号」需要在 0.80 ~ 1.40 之间。")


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
    if preset in stack_cards.NAMES:
        return TemplateImage(path=str(p),rgb=arr,stack_name=preset,reduced=stack_cards.coarse(arr))
    return TemplateImage(path=str(p), rgb=arr)


def load_templates(paths: Sequence[str | Path]) -> list[TemplateImage]:
    return [load_template(p) for p in paths]


def match_one(screen_rgb: np.ndarray, template: TemplateImage) -> MatchResult:
    """用归一化互相关 (TM_CCOEFF_NORMED) 找一张模板的最佳位置。"""
    if screen_rgb is None:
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
        prepared = shop_names.prepare(shot)
    score, x, y, w, h = shop_names.search(prepared, template.shop_text)
    return MatchResult(score, x, y, template_width=w, template_height=h)


def best_match(screen_rgb: np.ndarray,
               templates: Sequence[TemplateImage]) -> MatchResult:
    """在所有模板中取分数最高的一个。"""
    best = MatchResult()
    small = prepared = None
    for idx, template in enumerate(templates):
        if template.shop_text:
            if prepared is None:
                prepared = shop_names.prepare(screen_rgb)
            r = match_purchase(screen_rgb, template, prepared)
        elif template.reduced is not None and screen_rgb is not None and min(screen_rgb.shape[:2])>=6:
            if small is None:
                small=stack_cards.coarse(screen_rgb)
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
    try:
        hsv = cv2.cvtColor(shot, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(
            hsv, np.array([60, 80, 80], dtype=np.uint8),
            np.array([82, 255, 255], dtype=np.uint8),
        )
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
    h, w = shot.shape[:2]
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


def match_reward_options(shot: np.ndarray,
                         templates: Sequence[TemplateImage],
                         centers: Sequence[tuple[int, int]]) -> list[MatchResult]:
    """把一组模板分别匹配到三个奖励选项，返回每个选项上的最佳匹配。

    奖励选项的卡面中心可由青绿色0费徽章的位置推算：徽章往左62px、往下264px
    就是卡面中部的可点击位置（现有 reward_target 测试模板的实测匹配中心也
    落在同一张卡的范围内）。普通商店/场上其它位置的强匹配不会算到选项上。
    template_index 是传入 templates 的下标；没有匹配时保持 -1 / score=0。
    """
    results = [MatchResult() for _ in centers]
    if shot is None or not templates or len(centers) != 3:
        return results
    expected_x = [x - 62 for x, _y in centers]
    pitch = max(1.0, (expected_x[-1] - expected_x[0]) / 2.0)
    max_dy = max(140.0, shot.shape[0] * 0.45)
    for idx, template in enumerate(templates):
        r = match_one(shot, template)
        r.template_index = idx
        cx, cy = r.center
        k = min(range(len(centers)), key=lambda i: abs(cx - expected_x[i]))
        if abs(cx - expected_x[k]) > pitch * 0.50:
            continue
        if abs(cy - (centers[k][1] + 264)) > max_dy:
            continue
        if r.score > results[k].score:
            results[k] = r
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
    z = cv2.resize(mask.astype(np.float32), MONEY_DIGIT_SIZE,
                   interpolation=cv2.INTER_AREA)
    z = (z - float(z.mean())) / (float(z.std()) + 1e-6)
    return z.reshape(-1).astype(np.float32)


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


def _money_pass(light, cut, templates, threshold):
    """Segment a whole row. A partial component must not silently drop a digit."""
    mask = (light >= cut).astype(np.uint8)
    height, width = mask.shape
    boxes = []
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask, 8)[2][1:]:
        if area < max(6, .01 * height**2):
            continue
        if (h < max(10, height * .46) or w < 3 or not .17 <= w/h <= 1.05
                or not .09 <= area/(w*h) <= .88):
            return None
        boxes.append(tuple(map(int,(x,y,w,h))))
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
        # Keep the anti-aliased stroke edges for template correlation.
        part = light[y:y+h,x:x+w]
        glyph = _normalized_money_glyph(part)
        sims = templates @ glyph / glyph.size
        best = int(sims.argmax())
        score = float(sims[best])
        if score < threshold or score-float(np.partition(sims,-2)[-2]) < MONEY_DIGIT_MIN_MARGIN:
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
            or shot.shape[1] < 3 or shot.shape[2] != 3):
        return None
    templates = np.asarray(digit_templates, dtype=np.float32)
    if templates.shape != (10, MONEY_DIGIT_SIZE[0]*MONEY_DIGIT_SIZE[1]):
        return None
    if shot.dtype != np.uint8:
        return None
    if shot.shape[0] < 23:
        shot = cv2.resize(shot,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    hue,sat,value = cv2.split(cv2.cvtColor(shot,cv2.COLOR_RGB2HSV))
    peak = int(value.max())
    base = float(np.median(value))
    gold = (hue>=12) & (hue<=39) & (sat>=60)
    if peak < 95 or gold.mean() < .04:
        return None

    def consensus(light, fractions):
        contrast = float(light.max())
        if contrast < 40:
            return None
        votes = []
        for fraction in fractions:
            result = _money_pass(light,contrast*fraction,templates,digit_threshold)
            if result is not None:
                votes.append(result)
        if len(votes)<2 or len({v[0] for v in votes})!=1:
            return None
        return votes[0][0], min(v[1] for v in votes)

    if peak>=150 and base<165:
        light = np.where(gold, np.maximum(value.astype(np.float32)-base,0),0)
        return consensus(light,(.44,.60,.73))

    # Under a gold flash, red is clipped; under a fade, blue loses contrast.
    # Require agreement from both usable channels at multiple stroke boundaries.
    if gold.mean() < .30:
        return None
    channels = (1,2) if base>=165 else (0,1)
    matches = []
    for channel in channels:
        plane = shot[:,:,channel].astype(np.float32)
        result = consensus(np.maximum(plane-np.median(plane),0),(.40,.48,.60,.72))
        if result is None:
            return None
        matches.append(result)
    if matches[0][0]!=matches[1][0]:
        return None
    return matches[0][0], min(m[1] for m in matches)


def read_funds(backend, bbox, follow, templates, threshold):
    frame=regions.money_chip(backend.grab,bbox,follow)
    got=read_money_amount(frame,templates,threshold)
    if (got is None and isinstance(backend,viewport.Scaled)
            and backend.actual!=backend.reference):
        # A second pass in native pixels avoids fractional resampling of thin digits.
        x,y,w,h=bbox
        raw_box=(*backend.physical(x,y),round(w*backend.sx),round(h*backend.sy))
        chip=regions.money_chip(backend.raw.grab,raw_box,follow)
        backend.check()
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
        self.session=None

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
            previous=read_funds(prior,bbox,cfg.follow_money_digits,digit_templates,cfg.money_digit_threshold)
            self._fund_guard.check(previous)
        for attempt in range(3):
            source=frame if attempt==0 and frame is not None else self.backend
            raw=read_funds(source,bbox,cfg.follow_money_digits,digit_templates,cfg.money_digit_threshold)
            got=self._fund_guard.check(raw)
            if got is not None:
                return got
            if attempt<2 and self._stop_event.wait(.06):break
        if self.session:
            self.session.stats['资金异常']+=1
            self.session.log_error('资金无法确认','资金')
        return None

    def _adjust_coin_target_after_zoom(self, cfg: ClickerConfig, body: BodyTemplate,
                                       target_x: int, target_y: int) -> tuple[int, int]:
        """鼠标按住金币后，游戏会放大/平移现场。

        先用实测的缩放系数预测干员的新位置，再在预测点周围用本体 SIFT 定位。
        这样不会因为画面移动，把金币松在原来位置（落空）。如果定位不到就抛错，
        send_left_drag 的 finally 会在还没有移动鼠标的情况下松开左键（取消拿起）。
        """
        _region, _base, origin = self.screen_geometry()
        size = self.backend.client_size(cfg.target_window) if cfg.target_window.strip() else None
        if size is None:
            raise RuntimeError(
                "买后自动用金币：取景后无法取得目标窗口大小，已取消这次拖拽。"
                "请确认目标窗口标题正确。"
            )
        win_w, win_h = size
        rel_x, rel_y = target_x - origin[0], target_y - origin[1]
        scale = float(cfg.coin_zoom_scale)
        # 录屏实测：拿起装备后现场约放大 1.195 倍，横向绕窗口中心缩放。
        pred_rel_x = win_w / 2.0 + (rel_x - win_w / 2.0) * scale
        pred_rel_y = rel_y * scale + (scale - 1.0) * 25.0
        half_w, half_h = 145, 185
        left = max(0, int(round(pred_rel_x)) - half_w)
        right = min(win_w, int(round(pred_rel_x)) + half_w)
        top = max(0, int(round(pred_rel_y)) - half_h)
        bottom = min(win_h, int(round(pred_rel_y)) + half_h)
        box = (origin[0] + left, origin[1] + top, right - left, bottom - top)
        # 留一点时间让“拿起装备”的放大/平移动画稳定，再识别并移动鼠标。
        if self._stop_event.wait(0.08):
            raise RuntimeError("买后自动用金币：已收到停止请求，松开鼠标并停止。")
        for attempt in range(6):
            shot = self.backend.grab(box)
            refined = find_body_match(shot, body, 4)
            if refined.inliers >= 4:
                nx, ny = box[0] + refined.x, box[1] + refined.y
                if (cfg.coin_zoom_scale > 1.02
                        and abs(nx - target_x) < 20 and abs(ny - target_y) < 20):
                    # 这通常说明鼠标刚按下、还没真正开始拖，画面尚未放大；
                    # 此时找到的是旧位置，不能就此松手，等下一次取景再判断。
                    if self._stop_event.wait(0.06):
                        break
                    continue
                if abs(nx - target_x) > 8 or abs(ny - target_y) > 8:
                    self._log(
                        "买后自动用金币：拖拽取景后画面放大/平移，已按本体重新定位干员"
                        f"（{target_x}, {target_y}）→（{nx}, {ny}），内点 {refined.inliers}"
                    )
                return nx, ny
            if self._stop_event.wait(0.06):
                break
        # 个别待机动画帧的内点可能突然变少。不要因此把金币原路拖回停止；
        # 用实测缩放系数算出的预测点离真实位置通常只差十几像素，仍落在干员身上。
        # 先按预测点松开，后面的“金币数量有没有减少”会验证是否真的用掉。
        fallback_x = origin[0] + int(round(pred_rel_x))
        fallback_y = origin[1] + int(round(pred_rel_y))
        self._log(
            "买后自动用金币：取景后这一拍本体特征不够，改用缩放后的预测位置"
            f" ({fallback_x}, {fallback_y}) 作为落点；接下来按金币数量验证。"
        )
        return fallback_x, fallback_y

    def _use_equipment_coins(self, cfg: ClickerConfig, coin_templates: Sequence[TemplateImage],
                             target_x: int, target_y: int, body: BodyTemplate, *, promoted=False, economy=False, settlement=None) -> bool:
        """从装备槽区域找到盟约之币，逐个拖到刚买的干员身上。

        已核对的精锐可在确认没有可用金币后继续出售。拖动失败或状态不明仍停止。
        False 表示用户请求停止。
        """
        def capture():
            cr = cfg.coin_region_tuple()
            if cr is None:
                raise RuntimeError("买后自动用金币缺少装备槽区域。")
            _region, _base, origin = self.screen_geometry()
            bbox = (origin[0] + cr[0], origin[1] + cr[1], cr[2], cr[3])
            results = coin_vision.locate(self.backend.grab(bbox), coin_templates, cfg.coin_match_threshold)
            return [(bbox[0]+x, bbox[1]+y, score) for x,y,score in results]

        def locate():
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

        def feedback():
            title = cfg.target_window
            origin = self.backend.client_origin(title)
            size = self.backend.client_size(title)
            if not origin or not size or not self.backend.is_foreground(title):
                raise RuntimeError("游戏不在前台，已取消金币操作。")
            return coin_feedback.check(self.backend.grab((*origin,*size)))

        # 录屏里玩家实际把金币放到干员脚边/下半身，放到上半身 SIFT 中心点
        # 游戏不认。所以先按向下偏移的落点试，失败再换几个稍高/稍低的位置。
        offsets: list[int] = []
        for value in (cfg.coin_drop_offset_y, cfg.coin_drop_offset_y - 40,
                      cfg.coin_drop_offset_y + 35, 0, 45, 70, 120):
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
                self._log("经济组未检测到可用金币，跳过拖用。")
                return True
        elif settlement is not None:
            hidden = set()
            try:
                probe = coin_probe.Probe(self.backend,cfg,self._stop_event,self._log)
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
        for _attempt in range(8):
            if self._stop_event.is_set():
                return False
            if (cfg.foreground_only and cfg.target_window.strip()
                    and not self.backend.is_foreground(cfg.target_window)):
                raise RuntimeError("目标窗口已不在前台，买后自动用金币已停止。")
            if probe:
                if not pending:
                    break
                pos = max(pending)
                try:
                    probe.ready()
                except InterruptedError:
                    return False
                found = [pending[i] for i in sorted(pending,reverse=True)]
            else:
                found = first if first is not None else locate()
                first = None
            if not found:
                break
            before_count = len(found)
            cx, cy, score = found[0]
            offset = offsets[offset_index % len(offsets)]
            drop_y = target_y + offset
            self._log(
                f"买后自动用金币：在装备槽找到盟约之币（匹配 {score:.2f}，当前 {before_count} 枚可见）"
                f" → 拖到新干员 ({target_x}, {drop_y})"
                + (f"（落点向下偏移 {offset}px）" if offset else "")
            )

            if any(feedback()):
                raise RuntimeError("装备详情仍未关闭，已取消本次拿取。")
            if self._stop_event.is_set():
                return False

            def adjusted(off=offset):
                # Only a drag is in progress here. A discard target alone cannot identify the item.
                for _ in range(7):
                    if self._stop_event.is_set():
                        raise RuntimeError("已停止，取消此次金币拖动。")
                    trash, coin = feedback()
                    if trash and coin:
                        break
                    self._stop_event.wait(.055)
                else:
                    raise RuntimeError("拖动时未同时确认盟约之币名称和销毁标志，取消拖动并停止。")
                nx, ny = self._adjust_coin_target_after_zoom(cfg, body, target_x, target_y)
                if self._stop_event.is_set() or not self.backend.is_foreground(cfg.target_window):
                    raise RuntimeError("已取消金币拖动。")
                return nx, ny + off

            self.backend.drag(
                cx, cy, target_x, drop_y,
                hold_ms=cfg.coin_drag_hold_ms, steps=cfg.coin_drag_steps,
                step_ms=cfg.coin_drag_step_ms,
                adjust_target=adjusted,
            )
            if self._stop_event.wait(cfg.coin_after_drag_ms / 1000.0):
                return False

            if probe:
                try:
                    probe.ready()
                    # Passive evidence only. Keep the initial list for obscured coins.
                    visible={int((px-x)*5//w):(px,py,score) for px,py,score in locate()}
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
                        if pos in hidden:
                            settlement.confirm_credit(used+1,probe)
                        del pending[pos]
                        used += 1
                        self._fund_guard.coin()
                        if self.session:self.session.stats['金币']+=1
                        offset_index = 0
                        self._log(f"切组清币：第 {pos+1} 格已消耗，累计使用 {used} 枚。")
                    else:
                        offset_index += 1
                        self._log(f"第 {pos+1} 格仍有金币，调整投放位置。")
                except InterruptedError:
                    return False
                continue

            # 画面切回正常比例需要一点时间。若一时看不到金币，先短时间轮询；
            # 如果金币真的已经用完，这里就会一直是 0。
            after = locate()
            if not after:
                for _ in range(6):
                    if self._stop_event.wait(0.12):
                        return False
                    after = locate()
                    if after:
                        break
            if self._stop_event.is_set():
                return False
            if len(after) < before_count:
                if len(after)!=before_count-1 or any(feedback()):
                    raise RuntimeError("松手后金币数量或界面异常，已停止，未继续出售。")
                used += 1
                self._fund_guard.coin()
                if self.session:self.session.stats['金币']+=1
                offset_index = 0
                self._log(
                    f"买后自动用金币：松开后金币 {before_count} → {len(after)} 枚，"
                    f"确认已使用第 {used} 枚。"
                )
                continue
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
                "买后自动用金币：多次拖动后装备槽里仍能看到盟约之币，已停止（最多尝试 8 次）。"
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

    def _reward_guard(self, cfg, layout):
        if self._stop_event.is_set():
            return False
        if cfg.corner_stop:
            x, y = self.backend.cursor_pos()
            if x <= 2 and y <= 2:
                self.request_stop("鼠标移到屏幕左上角，紧急停止")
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

    def _recognize_bench(self, layout, previous=None):
        return layout.capture(self.backend).recognize(
            self.front_library, previous, self._stop_event.is_set)

    def _remember_purchase(self, cfg):
        """Keep unprocessed frames out of the refresh path. Match only on a reward."""
        self._purchase = None
        if cfg.reward_enabled and (cfg.reward_auto_sell or cfg.fund_cycle or (self.session and self.session.bound)):
            layout = self._reward_layout(cfg)
            if self._reward_guard(cfg,layout):
                self._purchase = flow.Purchase(layout,layout.capture(self.backend))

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
        if self.diagnostic_root is None:
            return
        try:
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
                self.session.record(before)
                if self.session.opt.get('initial',False):
                    self.session.ordinary={i for i in before.occupied if run_session.label(before,i)}
                    self.session.status()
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
        has_next = bool(find_reward_option_centers(next_shot))
        if merged and not has_next:
            for _ in range(9):
                if self._stop_event.wait(.10) or not self._reward_guard(cfg,layout):return
                next_shot=self.backend.grab(region)
                if find_reward_option_centers(next_shot):
                    has_next=True
                    break
        if merged and index in pair and not has_next:
            # A disappearing duplicate alone could be a transfer to the board.
            # Require a new promotion pane or a demonstrably new slot.
            reason="同名干员减少，但原位没有新的晋级弹窗佐证，保留原位干员。"
            self._log(reason)
            self._report(reason)
            return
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
            if removed:
                if index in removed or removed & set(pair):
                    raise RewardSaleInterrupted('连续晋升与上次合成位置冲突，已停止。')
                before=flow.without(before,removed)
                expected=flow.without(expected,removed)
                current=flow.without(current,removed)
        if self.session and not cfg.reward_auto_sell:
            episode.done=episode.kept=True
            self._log('奖励已记录，按设置保留奖励干员。')
            return
        # Always match independently immediately before the click. Never accept
        # a cached identity from a frame taken before a chained choice.
        check = self._recognize_bench(layout)
        episode.after = check
        if (flow.candidate(before,check)!=change or not bench.same_units(current, check)
                or (identity and (index not in check.hits or check.hits[index].id!=identity.id))):
            reason = "点击前的独立复核不一致，跳过出售。"
            self._log("奖励出售：" + reason)
            self._report(reason)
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
        if find_reward_option_centers(self.backend.grab(region)):
            raise RewardSaleInterrupted("奖励出售：点击前又出现奖励弹窗，没有出售。")
        if not self._reward_guard(cfg,layout):
            return
        if self.session and not run_session.label(check,index):raise RewardSaleInterrupted("奖励干员缺少可核对的姓名，未点击。")
        self.backend.click(sx,sy)
        if self._stop_event.wait(max(1000, cfg.sell_after_select_ms)/1000):
            return
        if not self._reward_guard(cfg,layout):
            return
        selected=layout.capture(self.backend)
        if (not bench.selection_changed(check,selected)
                or find_reward_option_centers(self.backend.grab(region))):
            raise RewardSaleInterrupted("奖励出售：未看到选中反馈，未按出售键，已停止。")
        if not self._reward_guard(cfg,layout):
            return
        key=cfg.sell_key.strip().upper()
        if self.session:
            self.session.verify(layout,run_session.label(check,index))
        self.backend.key_tap(ord(key))
        if self._stop_event.wait(max(250, cfg.sell_after_key_ms)/1000):
            return
        self._clear_sale_cursor(cfg,layout)
        stable=0
        for _ in range(12):
            if self._stop_event.wait(.12) or not self._reward_guard(cfg,layout):
                return
            after=self._recognize_bench(layout,expected)
            stable=stable+1 if (bench.restored(expected,after,index)
                                and expected.empty<=after.empty) else 0
            if stable>=2:
                reason=f"第 {index+1} 格已空，其余干员仍在，确认奖励已卖出。"
                if episode.parent and merged:
                    episode.parent.nested_removed=set(pair)|episode.nested_removed
                if self.session:self.session.sold(index,after,reward=True)
                self._report(reason,True)
                self._log("奖励出售：" + reason)
                return
        raise RewardSaleInterrupted(f"奖励出售：按 {key} 后未确认备战区恢复，已停止，不重复按键。")

    def _handle_reward_screen(self,cfg,shot,region,templates,labels=(),
                              excluded_templates=(),excluded_labels=()):
        options=(templates,labels,excluded_templates,excluded_labels)
        if not cfg.reward_auto_sell and not (self.session and self.session.bound):
            return self._choose_reward(cfg,shot,region,*options)
        if not find_reward_option_centers(shot):
            return False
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
            if parent and cfg.reward_auto_sell and not episode.sold and not self._stop_event.is_set():
                raise RewardSaleInterrupted("连续晋级：未确认后续奖励售出，已停止，保留原有干员。")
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
        centers = find_reward_option_centers(shot)
        if not centers:
            return False
        delay_ms = max(0, int(cfg.reward_confirm_delay_ms))
        if delay_ms > 0:
            # 奖励界面刚出现时还在播放落位动画，第一帧看见的 0 费徽章可能一闪而过。
            # 先停下来，等画面稳定后用新截图重新确认并匹配，避免“秒选”/看错。
            self._log(
                f"晋升奖励：看到 {len(centers)} 个0费选项；"
                f"先等 {delay_ms}ms 让画面停稳，再复核并按启用的模板选牌…"
            )
            if cfg.reward_auto_sell and self._purchase and delay_ms>=220:
                self._observe_purchase(cfg,.11)
                delay_ms-=110
            if self._stop_event.wait(delay_ms / 1000.0):
                return True
            shot = self.backend.grab(region)
            centers = find_reward_option_centers(shot)
            if not centers:
                self._log("晋升奖励：复核时选项界面已经消失，不点击。")
                if cfg.reward_auto_sell:
                    raise RewardSaleInterrupted("晋升奖励：复核时界面消失，未确认领取，已停止。")
                return True
            self._log(f"晋升奖励：复核仍有 {len(centers)} 个0费选项，开始看牌。")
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
        for k in allowed:
            r = option_matches[k]
            if (r.template_index >= 0 and r.score >= threshold
                    and (match.template_index < 0 or r.score > match.score)):
                match = r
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
            chosen_k = allowed[0]
            zero_x, zero_y = centers[chosen_k]
            # 0 费徽章在卡片右上角；三张卡等距并排，往左62、往下264就是对应卡面中部。
            # 原版的偏移按 1440p 标定，直接用于 1080p 会点出客户区。
            size = (self.backend.client_size(cfg.target_window)
                    if cfg.target_window and cfg.reward_auto_sell else None)
            scale = size[1] / 1440 if size else 1.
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

        if (cfg.foreground_only and cfg.target_window.strip()
                and not self.backend.is_foreground(cfg.target_window)):
            raise RuntimeError("晋升奖励：目标窗口已不在前台，没有发送点击。")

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
            verify_options=self.backend.grab(region)
            verify_centers=find_reward_option_centers(verify_options)
            if (self.screen_geometry()[0] != region or len(verify_centers)!=len(centers)
                    or any(math.dist(a,b)>10 for a,b in zip(centers,verify_centers))
                    or flow.options_changed(shot,verify_options)):
                raise RewardSaleInterrupted("晋升奖励：取样期间界面发生变化，已停止，未点击。")

        # 和普通商店选干员一样：第一次点击选中，第二次点击“确认购买”。奖励选项
        # 也是免费的，但仍要点两次。如果画面一直不消失，再重试一次；最后才报错。
        for attempt in range(2):
            if layout and attempt:
                retry_centers = find_reward_option_centers(self.backend.grab(region))
                if (len(retry_centers) != len(centers)
                        or any(math.dist(a, b) > 10 for a, b in zip(centers, retry_centers))):
                    raise RewardSaleInterrupted("晋升奖励：重试前选项发生变化，已停止，未重试。")
                if flow.options_changed(shot,self.backend.grab(region)):
                    raise RewardSaleInterrupted("重试前奖励内容发生变化，已停止，未重复领取。")
            for click_i in range(2):
                if layout and not self._reward_guard(cfg, layout):
                    return True
                if self._stop_event.is_set():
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
                if layout and before is not None and find_reward_option_centers(after):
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
                if not find_reward_option_centers(after):
                    if layout:
                        if self._stop_event.wait(.15) or not self._reward_guard(cfg, layout):
                            return True
                        if find_reward_option_centers(self.backend.grab(region)):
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
            # 标定时通常只框了干员下半身/脚下。SIFT 需要整个干员才有足够特征。
            # 在框上方多找 180px（不会超出客户区；不会把场上单位算进来）。
            top_rel = max(0, br[1] - 180)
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
        require_foreground()
        if self._stop_event.is_set():
            return False
        if self.session and abs(chosen[0]-select_x)>1:raise RuntimeError('用币后格位改变，停止出售。')
        self.backend.click(select_x, select_y)

        # 点击选中后先等界面稳定。以前只等 300ms，面板动画还没好就按 X/拖拽会无效。
        if self._stop_event.wait(max(cfg.sell_after_select_ms, 1000) / 1000.0):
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
        drag_sale = use_coins and cfg.coin_sell_use_drag
        key = str(cfg.sell_key or "").strip().upper()
        if drag_sale:
            if not layout:
                raise RuntimeError("需要目标窗口才能在选中后定位拖卖起点。")
            # The zoomed sprite can move below the original bench rectangle.
            left,top=layout.point(155,498)
            right,bottom=layout.point(1730,945)
            box=(left,top,right-left,bottom-top)
            for _ in range(7):
                require_foreground()
                if self._stop_event.is_set():
                    return False
                moved=find_body_match(self.backend.grab(box),body,cfg.sell_min_inliers)
                if moved.inliers>=cfg.sell_min_inliers:
                    break
                if self._stop_event.wait(.08):
                    return False
            else:
                raise RuntimeError("选中后未重新找到本体，已取消拖卖。")
            dx,dy=moved.center or (moved.x,moved.y)
            drag_x,drag_y=left+dx,top+dy
            target_x,target_y=self._sell_drag_target(cfg)
            require_foreground()
            if self._stop_event.is_set():
                return False
            self._log(f"选中后重新定位干员中心 ({drag_x}, {drag_y})，拖到出售区。")
            if self.session:self.session.verify(layout,name)
            self.backend.drag(drag_x,drag_y,target_x,target_y,hold_ms=cfg.coin_drag_hold_ms,
                              steps=cfg.coin_drag_steps,step_ms=cfg.coin_drag_step_ms)
            delay=max(cfg.sell_after_key_ms,cfg.coin_after_drag_ms,350)
        else:
            if self._stop_event.is_set():
                return False
            require_foreground()
            self.backend.key_tap(ord(key))
            self._log(f"买后立即卖：已按 {key}，检查是否售出…")
            delay=cfg.sell_after_key_ms
        if self._stop_event.wait(delay/1000):
            return False
        self._clear_sale_cursor(cfg,layout)
        stable = 0
        for _ in range(10):
            if self._stop_event.wait(.12):
                return False
            require_foreground()
            if layout:
                current = layout.capture(self.backend)
                index = min(range(10),key=lambda i:abs(layout.target(i)[0]-select_x))
                gone = (index in current.empty and baseline.occupied-{index} <= current.occupied
                        and np.std(current.gray)>12)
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
        self._log("买后立即卖：已确认售出，恢复刷新。")
        return True

    # ---- 主循环 ----
    def run(self) -> None:  # noqa: C901 - 调度循环故意写在一个地方，便于核对时序
        cfg = self.config
        clock = time.perf_counter
        started = clock()
        refresh_intervals=[]
        self._set(running=True, started_at=started, elapsed=0.0,
                  hits=0, score=0.0, funds=None, stop_reason="", last_error="")
        try:
            cfg.validate()
            if cfg.relative_to_window and cfg.calibration_size:
                self.backend = viewport.for_window(self.backend, cfg.target_window, cfg.calibration_size)
                width,height = self.backend.actual
                self._log(f"分辨率适配：客户区 {width}×{height}，标定 {cfg.calibration_size[0]}×{cfg.calibration_size[1]}。")
            if cfg.reward_auto_sell or cfg.fund_cycle or (cfg.relative_to_window and cfg.bench_region_tuple()):
                self._log("正在载入本地正面识别库…")
                self.front_library = front_library.load()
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
            self.session=session=run_session.Session(self,cfg,enabled_indices,operator_local_indices,
                                                      template_labels,{**auto_sell_bodies,**elite_sell_bodies})
            def active_operators():
                selected=[j for j in operator_local_indices if not cycle or cycle.roles[j]==(cycle.mode or fund_cycle.STACK)]
                selected=session.filter(selected) if session.progress.values else selected
                return [original_templates[j] for j in selected],[template_labels[j] for j in selected]
            refresh_deadline=0.
            last_refresh=None
            next_click = clock()
            next_detect = clock()
            # single_trigger 的“已触发”记录： (模板索引, 匹配中心 x, 匹配中心 y)。
            # 用位置而不是一个全局布尔值，这样同一家商店里同时出现两张要买的牌
            # （例如锏 + 逻各斯）时，买完第一张还能继续买第二张；但同一张牌
            # 买下前的“确认购买”高亮不会被反复点击。
            blocked_match: Optional[tuple[int, int, int]] = None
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
                            self._log(f"等待「{cfg.target_window}」处于前台…")
                            session.action='等待游戏回到前台'
                            was_gated = True
                        self._stop_event.wait(0.03)
                        continue
                    if was_gated:
                        session.stats["恢复"]+=1
                        self._log("目标窗口已在前台，继续。")
                        was_gated = False

                # 3) 识别。每次连点（刷新）期限到达时也强制先识别一次：
                #    否则如果识别间隔比连点间隔慢，某个商店画面可能在两次
                #    “识别间隔”之间就被下一次刷新盖掉，看起来就是“刷太快没识别出来”。
                if now >= next_detect or clock() >= next_click:
                    region, base_click, _origin = self.screen_geometry()
                    layout=self._reward_layout(cfg) if session.bound else None
                    frame=viewport.Frame(self.backend,layout) if layout else None
                    frame_time = max(0., clock()-now) if frame else 0.
                    shot = frame.grab(region) if frame else self.backend.grab(region)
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
                            blocked_match = None
                            now3 = clock()
                            next_detect = now3
                            next_click = now3
                            continue
                    if session.recovery and not session.recovery.ready(self,cfg,layout,shot,region,frame):
                        # Never shorten the click deadline while waiting for new cards.
                        self._stop_event.wait(session.recovery.sample_delay(frame_time))
                        next_detect=clock()
                        continue
                    if session.pending is not None:
                        raise RuntimeError('购买后未找到晋升选项，停止以免误卖。')
                    if session.scan(layout):
                        next_detect=next_click=clock()
                        continue
                    session.reconcile(layout,frame)
                    counts=session.count()
                    full=session.row is not None and not session.row.empty
                    allowed=list(range(len(templates)))
                    current_funds=None
                    last_chance=False
                    if cycle:
                        current_funds=cycle.read(frame)
                        old_mode=cycle.mode
                        if (session.opt.get('last_chance') and old_mode and not session.last_attempt
                                and current_funds is not None and cycle.desired(current_funds)!=old_mode):
                            last_chance=True
                            session.last_attempt=True
                        elif not cycle.update(current_funds):
                            if cycle.mode!=old_mode:
                                blocked_match=last_bought_local=self._purchase=None
                            self._stop_event.wait(.09)
                            next_detect=next_click=clock()
                            continue
                        allowed=cycle.allowed()
                    elif money_digit_templates is not None:
                        reading=self._read_money(cfg,money_digit_templates,frame)
                        current_funds=reading[0] if reading else None
                        self._set(funds=current_funds)
                        if current_funds is None and (need_money or session.reserve):
                            session.bad_money+=1
                            if session.bad_money>=20:raise RuntimeError('无法确认资金，已停止购买和刷新。')
                            self._stop_event.wait(.09)
                            next_detect=next_click=clock()
                            continue
                        session.bad_money=0
                    allowed=session.filter(allowed)
                    eligible=[i for i in allowed if money_min_funds[i]==0 or
                              (current_funds is not None and current_funds>=money_min_funds[i])]
                    if last_chance:
                        eligible=[i for i in eligible if counts.get(i)==2]
                    result,cost=session.choose(shot,templates,eligible,counts,full,current_funds,last_chance)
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

                    ready = result.score >= cfg.threshold and (not cfg.single_trigger or blocked_match is None)

                    if ready and (session.bound or cycle or cfg.verify_click or templates[result.template_index].stack_name):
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
                        verify_shot=self.backend.grab(region)
                        check = match_purchase(verify_shot, templates[result.template_index])
                        check.template_index = result.template_index
                        self._set(score=clamp_score(check.score))
                        still_same = verify_same_match(result, check, cfg.threshold)
                        if session.bound or templates[result.template_index].stack_name:
                            still_same = (still_same and check.score>=cfg.threshold
                                          and abs(check.center[0]-result.center[0]) < region[2]/12)
                        if session.reserve or last_chance:
                            still_same=still_same and cost is not None and shop_prices.price(verify_shot,check.center[0])==cost
                        if not still_same:
                            # 画面在点击前变了（刷新出了下一家商店）：不点击，重新识别。
                            now3 = clock()
                            next_detect = now3
                            next_click = now3
                            continue
                        verify_need = (money_min_funds[result.template_index]
                                       if result.template_index < len(money_min_funds) else 0)
                        if verify_need > 0:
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
                                or verified<money_min_funds[result.template_index]
                                or not self.backend.is_foreground(cfg.target_window)):
                            self._stop_event.wait(.08)
                            next_click=next_detect=clock()
                            continue
                    if ready and layout and not self._reward_guard(cfg,layout):break
                    if ready:
                        last_refresh=None
                        self._set(hits=self.state.hits + 1)
                        hit_no = self.state.hits
                        tx = region[0] + result.center[0] + cfg.offset_x
                        ty = region[1] + result.center[1] + cfg.offset_y
                        clicks = max(1, int(cfg.hit_clicks))
                        suffix = f" ×{clicks}" if clicks > 1 else ""
                        self._log(
                            f"命中 #{hit_no}：匹配 {result.score:.3f}（{Path(templates[result.template_index].path).name}）"
                            f" → 点击 ({tx}, {ty}){suffix}"
                        )
                        self._purchase = None
                        if result.template_index in operator_local_indices:
                            if layout:
                                session.reconcile(layout)
                            self._remember_purchase(cfg)
                            session.prepare_purchase(result.template_index,self._purchase)
                        if layout and not self._reward_guard(cfg,layout):break
                        session.action=f'购买 {session.names[result.template_index]} ({tx}, {ty})'
                        action_start = clock()
                        # 卫戍协议买干员：第一次点卡片是“选中”，再点一次“确认购买”。
                        # 两次点击之间沿用「连点间隔」；只点一次只会选中、不会买下。
                        for click_i in range(clicks):
                            if self._stop_event.is_set():
                                break
                            if self._purchase and not self._reward_guard(cfg,self._purchase.layout):
                                break
                            if layout and not self._reward_guard(cfg,layout):break
                            self.backend.click(tx, ty)
                            if click_i + 1 < clicks:
                                if self._stop_event.wait(max(0.01, cfg.click_interval_ms / 1000.0)):
                                    break
                        if self._stop_event.is_set():
                            break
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
                        pause_until = action_start + cfg.after_trigger_ms / 1000.0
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
                    next_detect = now + cfg.detect_interval_ms / 1000.0

                # 5) 常规连点
                # When a stable row is ready just before the deadline, keep the
                # final fresh shop check, without running a third inventory scan.
                if can_refresh and session.recovery and 0 < next_click-clock() <= .035:
                    if self._stop_event.wait(max(0.,next_click-clock())):
                        break
                if can_refresh and clock() >= next_click:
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
                    if layout and not self._reward_guard(cfg,layout):break
                    region, base_click, _origin = self.screen_geometry()
                    if self._stop_event.is_set() or (cfg.foreground_only and not self.backend.is_foreground(cfg.target_window)):
                        continue
                    if session.recovery:
                        # A target appearing during a slow OCR/bench check vetoes refresh.
                        latest=viewport.shop_grab(self.backend,region)
                        if (not session.recovery.still_current(latest)
                                or find_reward_option_centers(latest)
                                or (result.score<cfg.threshold and
                                    session.choose(latest,templates,eligible,counts,full,current_funds)[0].score>=cfg.threshold)):
                            next_detect=clock()
                            continue
                        if not self._reward_guard(cfg,layout):break
                    session.action=f'刷新 {base_click}'
                    clicked_at=clock()
                    self.backend.click(base_click[0], base_click[1])
                    if last_refresh is not None:
                        refresh_intervals.append(1000*(clicked_at-last_refresh))
                    last_refresh=clicked_at
                    blocked_match=None
                    self._fund_guard.refresh()
                    session.stats['刷新']+=1
                    session.refreshes+=1
                    if session.recovery:session.recovery.refreshed()
                    refresh_deadline=next_click=clicked_at + cfg.click_interval_ms / 1000.0
                    if session.recovery:
                        # Start expensive captures earlier, leaving room for a second frame.
                        next_detect=session.recovery.first_sample(
                            clicked_at,next_click,cfg.detect_interval_ms/1000.,frame_time)

                # 6) 睡到下一个日程点（但保持对停止信号的敏感）
                now = clock()
                timeout = max(0.0, min(next_detect - now, next_click - now, 0.05))
                if timeout > 0.0005:
                    self._stop_event.wait(timeout)

        except InterruptedError as exc:
            if not self._stop_event.is_set():
                self._set(last_error=str(exc))
                self._log(f"已停止：{exc}")
        except Exception as exc:  # noqa: BLE001 - 工作线程必须把错误交回界面
            self._set(last_error=str(exc))
            if self.session:
                if '资金' in str(exc):self.session.stats['资金异常']+=1
                self.session.log_error(str(exc))
            self._log(f"出错，已停止：{exc}")
        finally:
            elapsed = clock() - started
            if self._requested_reason:
                reason = self._requested_reason
            elif self.state.last_error:
                reason = "出错停止"
            else:
                reason = "已停止"
            self._set(running=False, elapsed=elapsed, stop_reason=reason)
            if refresh_intervals:
                p50,p95=np.percentile(refresh_intervals,[50,95])
                self._log(f"连续刷新间隔 {len(refresh_intervals)} 次，中位 {p50:.0f} ms，"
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


def save_config_file(path: str | Path, config: ClickerConfig) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = config.to_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(p)


def load_config_file(path: str | Path) -> ClickerConfig:
    p = Path(path)
    if not p.exists():
        return ClickerConfig()
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ClickerConfig.from_dict(data)
    except (OSError, ValueError, json.JSONDecodeError):
        return ClickerConfig()
