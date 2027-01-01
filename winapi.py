"""Windows 相关后端：截图、鼠标、窗口枚举、全局按键监听。

只使用 Python 标准库 ctypes + Pillow + numpy，不依赖 pyautogui / pywin32。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import copy
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PIL import ImageGrab

user32 = ctypes.WinDLL("user32", use_last_error=True)

# ---------------------------------------------------------------------------
# DPI
# ---------------------------------------------------------------------------


def enable_dpi_awareness() -> None:
    """让本进程使用物理像素坐标（高分屏下坐标、截图、鼠标才一致）。

    必须在创建 Tk 窗口之前调用。
    """
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def get_dpi() -> int:
    try:
        return int(user32.GetDpiForSystem())
    except Exception:
        return 96


# ---------------------------------------------------------------------------
# 屏幕尺寸
# ---------------------------------------------------------------------------

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


def get_primary_screen_rect() -> tuple[int, int, int, int]:
    """返回主屏的 (left, top, width, height)。"""
    return 0, 0, int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def get_virtual_screen_rect() -> tuple[int, int, int, int]:
    """返回所有显示器拼起来的虚拟桌面 (left, top, width, height)。"""
    left = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    top = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    width = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    height = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if width <= 0 or height <= 0:
        return get_primary_screen_rect()
    return left, top, width, height


# ---------------------------------------------------------------------------
# 鼠标
# ---------------------------------------------------------------------------

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


user32.SendInput.argtypes = (wt.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
user32.SendInput.restype = wt.UINT
user32.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
user32.SetCursorPos.restype = wt.BOOL
user32.GetCursorPos.argtypes = (ctypes.POINTER(wt.POINT),)
user32.GetCursorPos.restype = wt.BOOL


def get_cursor_pos() -> tuple[int, int]:
    pt = wt.POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        return (0, 0)
    return int(pt.x), int(pt.y)


def _mouse_input(flags: int) -> _INPUT:
    inp = _INPUT()
    inp.type = INPUT_MOUSE
    inp.mi.dx = 0
    inp.mi.dy = 0
    inp.mi.mouseData = 0
    inp.mi.dwFlags = flags
    inp.mi.time = 0
    inp.mi.dwExtraInfo = 0
    return inp


def _send_mouse_move_absolute(x: int, y: int, guard: Optional[Callable[[], None]] = None) -> None:
    """发送真正的绝对鼠标移动输入（而不只是 SetCursorPos 改位置）。

    鼠标按住拖拽时，游戏需要收到的是 MOUSEEVENTF_MOVE 输入事件才会更新
    “当前悬停目标”。只改 cursor 位置时有些界面不把它当成拖拽移动。
    """
    left, top, width, height = get_virtual_screen_rect()
    if width <= 1 or height <= 1:
        return
    nx = int(round((int(x) - left) * 65535.0 / (width - 1)))
    ny = int(round((int(y) - top) * 65535.0 / (height - 1)))
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    inp = _mouse_input(flags)
    inp.mi.dx = nx
    inp.mi.dy = ny
    if guard:
        guard()
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if sent != 1:
        if guard:
            guard()
        user32.mouse_event(flags, nx, ny, 0, 0)


def _send_button(flag: int, guard: Optional[Callable[[], None]] = None) -> None:
    # 抬起操作要检查自己的返回值，不能沿用按下操作的结果。
    event = _mouse_input(flag)
    try:
        sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT))
    except OSError:
        sent = 0
    if sent != 1:
        if guard:
            guard()
        user32.mouse_event(flag, 0, 0, 0, 0)


def send_left_click(x: int, y: int, hold_ms: float = 12.0, settle_ms: float = 4.0,
                    *, guard: Optional[Callable[[], None]] = None) -> None:
    """把鼠标移到 (x, y) 并按一次鼠标左键。

    对按键间隔很敏感的游戏，先 SetCursorPos 等几毫秒再把 down/up 交给
    SendInput，比 pyautogui 默认的“瞬间移动+点击”更容易被游戏识别。
    """
    x = int(round(x))
    y = int(round(y))
    if guard:
        if is_key_down(0x01):
            raise RuntimeError("鼠标左键已被按住，已取消单击。")
        guard()
    if not user32.SetCursorPos(x, y):
        raise RuntimeError("无法移动鼠标，已取消单击。")
    if settle_ms > 0:
        time.sleep(settle_ms / 1000.0)
    if guard:
        pt = wt.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)) or max(abs(pt.x - x), abs(pt.y - y)) > 3:
            raise RuntimeError("鼠标偏离预期位置，已取消单击。")
        if is_key_down(0x01):
            raise RuntimeError("鼠标左键已被按住，已取消单击。")
        guard()
    try:
        _send_button(MOUSEEVENTF_LEFTDOWN, guard)
        if hold_ms > 0:
            time.sleep(hold_ms / 1000.0)
    finally:
        _send_button(MOUSEEVENTF_LEFTUP)


def _drag_bounds(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    """只查已锁定的句柄，避免每一步都按标题枚举整个桌面。"""
    pt, rect = wt.POINT(), wt.RECT()
    if (not hwnd or user32.GetForegroundWindow() != hwnd or user32.IsIconic(hwnd)
            or not user32.ClientToScreen(hwnd, ctypes.byref(pt))
            or not user32.GetClientRect(hwnd, ctypes.byref(rect))):
        return None
    return pt.x, pt.y, pt.x + rect.right, pt.y + rect.bottom


def send_left_drag(x1: int, y1: int, x2: int, y2: int, hold_ms: float = 120.0,
                   steps: int = 12, step_ms: float = 20.0, settle_ms: float = 60.0,
                   adjust_target: Optional[Callable[[], tuple[int, int]]] = None,
                   release_hold_ms: float = 150.0, *,
                   stop_event: Optional[threading.Event] = None,
                   target_window: Optional[str] = None,
                   expected_client: Optional[tuple[int, int, int, int]] = None,
                   expected_owner: Optional[tuple[int, int]] = None,
                   fast_adjust: bool = False, guided_adjust: bool = False) -> None:
    """按住左键从 (x1,y1) 拖到 (x2,y2) 再松开。

    拖币在第一段结束时按放大后的画面重新定位，短距离修正后停留再松手。
    只有开启 fast_adjust 的二次定位采用短路径，其他调用保持原有等待时间。
    """
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    steps = max(1, int(steps))
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("已停止，取消拖动。")
    hwnd = expected_owner[0] if expected_owner else find_window(target_window) if target_window else None

    def current_bounds():
        if expected_owner and _window_pid(hwnd) != expected_owner[1]:
            return None
        return _drag_bounds(hwnd) if hwnd else None

    bounds = current_bounds()
    if (target_window is not None or expected_owner) and not bounds:
        raise RuntimeError("游戏窗口不可用或失焦，已取消拖动。")
    if expected_client is not None:
        left, top, width, height = expected_client
        if bounds != (left, top, left + width, top + height):
            raise RuntimeError("识别后游戏窗口位置或尺寸已变化，已取消拖动。")

    def guard_window():
        if hwnd and current_bounds() != bounds:
            raise RuntimeError("游戏窗口移动、尺寸变化或失焦，已取消拖动。")

    def guard():
        guard_window()
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("已停止，取消拖动。")

    def check_point(x, y):
        if bounds and not (bounds[0] <= x < bounds[2] and bounds[1] <= y < bounds[3]):
            raise RuntimeError("拖动位置超出游戏窗口，已取消拖动。")

    def check_cursor(x, y):
        if hwnd:
            pt = wt.POINT()
            # 允许虚拟桌面归一化有少量舍入误差，拒绝被限位或手动移开的光标。
            if not user32.GetCursorPos(ctypes.byref(pt)) or max(abs(pt.x - x), abs(pt.y - y)) > 3:
                raise RuntimeError("鼠标偏离预期位置，已取消拖动。")

    def pause(ms, x, y):
        # 每段独立计时，检查和调度耗时只抵扣本段后续切片，绝不跨越鼠标动作。
        remaining = round(ms * 1_000_000)
        split = remaining > 15_000_000 and (hwnd or stop_event is not None)
        if split:
            deadline = time.perf_counter_ns() + remaining
        while remaining > 0:
            delay = min(remaining, 15_000_000) if split else remaining
            time.sleep(delay / 1_000_000_000)
            guard()
            check_cursor(x, y)
            if not split:
                break
            remaining = deadline - time.perf_counter_ns()

    def move(ax, ay, bx, by, count):
        for i in range(1, count + 1):
            x = round(ax + (bx - ax) * i / count)
            y = round(ay + (by - ay) * i / count)
            _send_mouse_move_absolute(x, y, guard)
            pause(step_ms, x, y)

    check_point(x1, y1)
    check_point(x2, y2)
    if hwnd and is_key_down(0x01):
        raise RuntimeError("鼠标左键已被按住，已取消拖动。")
    guard()
    if not user32.SetCursorPos(x1, y1):
        raise RuntimeError("无法移动鼠标，已取消拖动。")
    # 真正发出 MOVE 让游戏先识别起点悬停，再按下左键。
    _send_mouse_move_absolute(x1, y1, guard)
    pause(settle_ms, x1, y1)

    def before_press():
        nonlocal release_needed
        # 首次 SendInput 明确失败后，只有备用按下仍合法才需要抬起。
        release_needed = False
        check_cursor(x1, y1)
        if hwnd and is_key_down(0x01):
            raise RuntimeError("鼠标左键已被按住，已取消拖动。")
        guard()
        release_needed = True

    release_needed = False
    before_press()
    try:
        _send_button(MOUSEEVENTF_LEFTDOWN, before_press)
        pause(hold_ms, x1, y1)
        move(x1, y1, x2, y2, steps)
        if adjust_target is not None:
            guard()
            check_cursor(x2, y2)
            nx, ny = adjust_target()
            guard()
            check_cursor(x2, y2)
            nx, ny = int(round(nx)), int(round(ny))
            check_point(nx, ny)
            short_path = fast_adjust and guided_adjust and expected_client is not None
            if nx != x2 or ny != y2 or short_path:
                count = min(steps, 4) if fast_adjust else steps
                if short_path:
                    # 仅同批后续金币按实际剩余距离细调，每轴约 32 像素一步
                    # （以 1080p 为准）。偏移较大时仍保留完整的四步修正。
                    stride = max(1, round(32 * expected_client[3] / 1080))
                    distance = max(abs(nx - x2), abs(ny - y2))
                    count = max(1, min(count, (distance + stride - 1) // stride))
                move(x2, y2, nx, ny, count)
            x2, y2 = nx, ny
        if adjust_target is None or not fast_adjust:
            pause(settle_ms, x2, y2)
        pause(release_hold_ms, x2, y2)
        check_cursor(x2, y2)
        guard()
    except BaseException:
        # 窗口保持原位时退回起点。已切到其他窗口时只能松手，不能再移动。
        if release_needed:
            try:
                _send_mouse_move_absolute(x1, y1, guard_window)
            except RuntimeError:
                pass  # 切窗或移动后禁止回拖，保留原始中止原因。
        raise
    finally:
        if release_needed:
            _send_button(MOUSEEVENTF_LEFTUP)


def _keyboard_input(vk: int, keyup: bool = False) -> _INPUT:
    inp = _INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki.wVk = int(vk)
    try:
        inp.ki.wScan = int(user32.MapVirtualKeyW(int(vk), 0))
    except Exception:
        inp.ki.wScan = 0
    inp.ki.dwFlags = KEYEVENTF_KEYUP if keyup else 0
    inp.ki.time = 0
    inp.ki.dwExtraInfo = 0
    return inp


def send_key_tap(vk: int, hold_ms: float = 60.0,
                 *, guard: Optional[Callable[[], None]] = None) -> None:
    """用 SendInput 发送一个普通按键（按下 -> 等待 -> 抬起）。

    选中干员后按 X 出售。提供 guard 时，在发送按下事件前复核运行状态。
    """
    vk = int(vk)
    if is_key_down(vk):
        raise RuntimeError("出售键已被按住，已取消按键。")
    down = _keyboard_input(vk)
    up = _keyboard_input(vk, True)

    def send(event):
        try:
            sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT))
        except OSError:
            sent = 0
        if sent != 1:
            if guard and not event.ki.dwFlags:
                guard()
            user32.keybd_event(vk, 0, event.ki.dwFlags, 0)

    if guard:
        guard()
    try:
        send(down)
        if hold_ms > 0:
            time.sleep(hold_ms / 1000.0)
    finally:
        send(up)


# ---------------------------------------------------------------------------
# 窗口枚举
# ---------------------------------------------------------------------------

_WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.GetWindowTextLengthW.argtypes = (wt.HWND,)
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = (wt.HWND, wt.LPWSTR, ctypes.c_int)
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetForegroundWindow.restype = wt.HWND
user32.GetForegroundWindow.argtypes = ()
user32.IsWindowVisible.argtypes = (wt.HWND,)
user32.IsWindowVisible.restype = wt.BOOL
user32.IsIconic.argtypes = (wt.HWND,)
user32.IsIconic.restype = wt.BOOL
user32.ClientToScreen.argtypes = (wt.HWND, ctypes.POINTER(wt.POINT))
user32.ClientToScreen.restype = wt.BOOL
user32.GetClientRect.argtypes = (wt.HWND, ctypes.POINTER(wt.RECT))
user32.GetClientRect.restype = wt.BOOL
user32.GetWindowThreadProcessId.argtypes = (wt.HWND, ctypes.POINTER(wt.DWORD))
user32.GetWindowThreadProcessId.restype = wt.DWORD


def _window_title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 2)
    user32.GetWindowTextW(hwnd, buf, n + 2)
    return buf.value.strip()


def enum_visible_windows() -> list[tuple[int, str]]:
    """枚举当前可见、有标题的顶层窗口（按 Z 顺序，越靠前越先列入）。"""
    found: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    @_WNDENUMPROC
    def _cb(hwnd, _lparam):
        try:
            if user32.IsWindowVisible(hwnd):
                title = _window_title(hwnd)
                if title:
                    key = (int(hwnd), title)
                    if key not in seen:
                        seen.add(key)
                        found.append(key)
        except Exception:
            pass
        return True

    user32.EnumWindows(_cb, 0)
    return found


def window_titles() -> list[str]:
    """去重后的可见窗口标题列表（用于目标窗口下拉框）。"""
    result: list[str] = []
    seen: set[str] = set()
    for _hwnd, title in enum_visible_windows():
        if title not in seen:
            seen.add(title)
            result.append(title)
    return result


def find_window(title_substring: str) -> Optional[int]:
    """根据标题（先找完全相等，再找包含）查找窗口句柄。"""
    wanted = (title_substring or "").strip().lower()
    if not wanted:
        return None
    windows = enum_visible_windows()
    for hwnd, title in windows:
        if title.strip().lower() == wanted:
            return hwnd
    for hwnd, title in windows:
        if wanted in title.lower():
            return hwnd
    return None


def get_client_origin(title_substring: str) -> Optional[tuple[int, int]]:
    """目标窗口客户区左上角的屏幕坐标；窗口不存在或最小化时返回 None。"""
    return _client_origin(find_window(title_substring))


def _client_origin(hwnd: Optional[int]) -> Optional[tuple[int, int]]:
    if hwnd is None or user32.IsIconic(hwnd):
        return None
    pt = wt.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


def get_client_size(title_substring: str) -> Optional[tuple[int, int]]:
    """目标窗口客户区的 (宽, 高)，物理像素；窗口不存在或最小化时返回 None。"""
    return _client_size(find_window(title_substring))


def _client_size(hwnd: Optional[int]) -> Optional[tuple[int, int]]:
    if hwnd is None or user32.IsIconic(hwnd):
        return None
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        return None
    return width, height


def get_foreground_title() -> str:
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    return _window_title(int(hwnd))


def is_foreground(title_substring: str) -> bool:
    # 与客户区定位使用同一标题优先级，拒绝浏览器标题等部分匹配的前台窗口。
    hwnd = find_window(title_substring)
    return bool(hwnd and hwnd == user32.GetForegroundWindow())


def foreground_pid() -> int:
    return _window_pid(user32.GetForegroundWindow())


def _window_pid(hwnd: Optional[int]) -> int:
    pid = wt.DWORD(0)
    if hwnd:
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


# ---------------------------------------------------------------------------
# 热键：解析、格式化、全局监听
# ---------------------------------------------------------------------------

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B

_MOD_VKS = {
    "ctrl": (VK_CONTROL, 0xA2, 0xA3),
    "alt": (VK_MENU, 0xA4, 0xA5),
    "shift": (VK_SHIFT, 0xA0, 0xA1),
    "win": (VK_LWIN, 0x5C),
}

_NAMED_VKS: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": VK_LWIN,
    "numlock": 0x90,
    "scrolllock": 0x91,
    "volumeup": 0xAF,
    "volumedown": 0xAE,
    "volumemute": 0xAD,
    "plus": 0xBB,
    "minus": 0xBD,
    "comma": 0xBC,
    "period": 0xBE,
    "slash": 0xBF,
    "semicolon": 0xBA,
    "quote": 0xDE,
    "backquote": 0xC0,
    "bracketleft": 0xDB,
    "bracketright": 0xDD,
    "backslash": 0xDC,
}
for _i in range(1, 25):
    _NAMED_VKS[f"f{_i}"] = 0x6F + _i

_VK_TO_NAME = {
    0x08: "Backspace", 0x09: "Tab", 0x0D: "Enter", 0x13: "Pause", 0x14: "CapsLock",
    0x1B: "Esc", 0x20: "Space", 0x21: "PageUp", 0x22: "PageDown", 0x23: "End",
    0x24: "Home", 0x25: "Left", 0x26: "Up", 0x27: "Right", 0x28: "Down",
    0x2D: "Insert", 0x2E: "Delete", 0x90: "NumLock", 0x91: "ScrollLock",
    0xAF: "VolumeUp", 0xAE: "VolumeDown", 0xAD: "VolumeMute",
    0xBB: "Plus", 0xBD: "Minus", 0xBC: "Comma", 0xBE: "Period", 0xBF: "Slash",
    0xBA: "Semicolon", 0xDE: "Quote", 0xC0: "Backquote",
    0xDB: "BracketLeft", 0xDD: "BracketRight", 0xDC: "Backslash",
}
for _i in range(1, 25):
    _VK_TO_NAME[0x6F + _i] = f"F{_i}"

_MOD_ORDER = ("ctrl", "alt", "shift", "win")


@dataclass(frozen=True)
class HotkeySpec:
    vk: int
    mods: frozenset = frozenset()


def vk_to_name(vk: int) -> str:
    if 0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39:
        return chr(vk)
    if vk in _VK_TO_NAME:
        return _VK_TO_NAME[vk]
    # 未命名的键统一写十进制。旧配置中带 A-F 的十六进制值仍可读取。
    return f"VK_{vk}"


def _token_to_vk(token: str) -> int:
    t = token.strip().lower()
    if not t:
        raise ValueError("热键为空")
    if t in _NAMED_VKS:
        return _NAMED_VKS[t]
    if len(t) == 1 and t.isascii() and t.isalnum():
        return ord(t.upper())
    if t.startswith("vk_") or t.startswith("vk:"):
        return int(t[3:], 16 if any(c in t[3:] for c in "abcdefABCDEF") else 10)
    raise ValueError(f"不认识的按键：{token}")


def parse_hotkey(text: str) -> HotkeySpec:
    """把 'F8' / 'Ctrl+Shift+E' / 'Space' 解析成 HotkeySpec。"""
    raw = (text or "").strip().replace(" ", "")
    if not raw:
        raise ValueError("热键为空")
    parts = [p for p in raw.split("+") if p]
    if not parts:
        raise ValueError("热键为空")
    mods: set[str] = set()
    for p in parts[:-1]:
        low = p.lower()
        if low in ("ctrl", "control"):
            mods.add("ctrl")
        elif low == "alt":
            mods.add("alt")
        elif low == "shift":
            mods.add("shift")
        elif low in ("win", "super", "meta"):
            mods.add("win")
        else:
            raise ValueError(f"不能识别的修饰键：{p}")
    vk = _token_to_vk(parts[-1])
    if not 1 <= vk <= 254:
        raise ValueError("热键的虚拟键码无效")
    if any(vk in group for group in _MOD_VKS.values()):
        raise ValueError("热键的主键不能是修饰键")
    return HotkeySpec(vk=int(vk), mods=frozenset(mods))


def format_hotkey(spec: HotkeySpec) -> str:
    parts = [m.capitalize() if m != "ctrl" else "Ctrl" for m in _MOD_ORDER if m in spec.mods]
    return "+".join(parts + [vk_to_name(spec.vk)])


def normalize_hotkey_text(text: str) -> str:
    """尽量把用户文本规范成好看的写法；无法解析时原样返回。"""
    try:
        return format_hotkey(parse_hotkey(text))
    except Exception:
        return (text or "").strip()


def hotkey_from_vk(vk: int, mods: set[str] | frozenset[str]) -> str:
    return format_hotkey(HotkeySpec(int(vk), frozenset(mods)))


def is_key_down(vk: int) -> bool:
    try:
        return bool(user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


def current_modifiers() -> set[str]:
    mods: set[str] = set()
    for name, vks in _MOD_VKS.items():
        if any(is_key_down(v) for v in vks):
            mods.add(name)
    return mods


class HotkeyMonitor(threading.Thread):
    """用 GetAsyncKeyState 轮询全局热键（不拦截按键，不装钩子）。

    dispatch(kind) 会在监控线程中被调用，kind 为 "start" 或 "stop"。
    """

    def __init__(self, dispatch: Callable[[str], None]):
        super().__init__(name="hotkey-monitor", daemon=True)
        self.dispatch = dispatch
        self._lock = threading.Lock()
        self._specs: dict[str, Optional[HotkeySpec]] = {"start": None, "stop": None}
        self._stop_event = threading.Event()
        self._skip_held = False
        self.enabled = True
        self.app_pid = os.getpid()

    def set_hotkeys(self, start_text: str, stop_text: str) -> tuple[HotkeySpec, HotkeySpec]:
        start = parse_hotkey(start_text)
        stop = parse_hotkey(stop_text)
        if start == stop:
            raise ValueError("开始和停止热键不能相同。")
        with self._lock:
            self._specs = {"start": start, "stop": stop}
            self._skip_held = self.is_alive()
        return start, stop

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        held = set()
        stop_key = None
        while not self._stop_event.wait(0.012):
            with self._lock:
                specs = self._specs
                skip_held, self._skip_held = self._skip_held, False
            # 主键只采样一次。松开 Ctrl 时仍按住 F8，不应再触发普通 F8。
            keys = {s.vk for s in specs.values() if s is not None}
            down = {vk for vk in keys if is_key_down(vk)}
            pressed, held = down - held, down
            # 已触发停止后，改变修饰键也不能在停止主键松开前再次启动。
            if stop_key in down:
                continue
            stop_key = None
            if skip_held or not self.enabled or not pressed:
                continue
            modifiers = current_modifiers()
            for kind in ("stop", "start"):
                spec = specs[kind]
                if spec is None or spec.vk not in pressed or spec.mods != modifiers:
                    continue
                # 在助手的输入框打字时，忽略普通字符键。
                if not spec.mods and spec.vk < 0x70 and foreground_pid() == self.app_pid:
                    continue
                if kind == "stop":
                    stop_key = spec.vk
                try:
                    self.dispatch(kind)
                except Exception:
                    pass
                break


# ---------------------------------------------------------------------------
# 截图后端
# ---------------------------------------------------------------------------


class WindowsBackend:
    """Engine 实际使用的 Windows 后端。"""

    _stop_event = _target_window = _owner = None
    _expected_origin = _expected_size = None

    def for_run(self, stop_event: threading.Event, target_window: Optional[str]):
        """运行副本独享停止信号、窗口句柄和识别时的物理坐标。"""
        bound = copy.copy(self)
        bound._stop_event = stop_event
        bound._target_window = target_window
        bound._owner = bound._expected_origin = bound._expected_size = None
        return bound

    def _resolve(self, title):
        if not self._target_window or title != self._target_window:
            return find_window(title)
        # 前台、几何、截图和输入共用首次定位的窗口，不能自动改绑同名窗口。
        if self._owner is None:
            hwnd = find_window(title)
            pid = _window_pid(hwnd)
            if not pid:
                return None
            self._owner = (hwnd, pid)
        else:
            hwnd, pid = self._owner
            if _window_pid(hwnd) != pid:
                return None
        return hwnd

    def _guard_input(self, point=None):
        if self._target_window:
            bounds = _drag_bounds(self._resolve(self._target_window))
            if not bounds:
                raise RuntimeError("游戏窗口不可用或失焦，已取消输入。")
            left, top, right, bottom = bounds
            origin, size = (left, top), (right-left, bottom-top)
            if ((self._expected_origin and self._expected_origin != origin)
                    or (self._expected_size and self._expected_size != size)):
                raise RuntimeError("游戏窗口位置或尺寸已变化，已取消输入。")
            self._expected_origin, self._expected_size = origin, size
            if point and not (left <= point[0] < right and top <= point[1] < bottom):
                raise RuntimeError("鼠标位置超出游戏窗口，已取消输入。")
        if self._stop_event is not None and self._stop_event.is_set():
            raise InterruptedError("已停止，取消输入。")

    def grab_shop(self, bbox):
        # Keep other workflows on their original backend. If a display driver
        # refuses direct rectangular capture, fall back to the original grab.
        if not getattr(self, '_shop_fallback', False):
            self._guard_input()
            try:
                import shop_capture
                frame = shop_capture.capture(bbox)
            except (OSError, ImportError, AttributeError):
                self._shop_fallback = True
            else:
                self._guard_input()
                return frame
        return self.grab(bbox)

    def grab(self, bbox: tuple[int, int, int, int]) -> np.ndarray:
        left, top, width, height = (int(v) for v in bbox)
        self._guard_input()
        img = ImageGrab.grab(bbox=(left, top, left + width, top + height), all_screens=True)
        self._guard_input()
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr)

    def click(self, x: int, y: int) -> None:
        send_left_click(int(x), int(y), guard=lambda: self._guard_input((x, y)))

    def drag(self, x1: int, y1: int, x2: int, y2: int, **options) -> None:
        if self._stop_event is not None:
            self._guard_input((x1,y1))
            options.setdefault('stop_event', self._stop_event)
            options.setdefault('target_window', self._target_window)
            if self._owner:
                options['expected_owner'] = self._owner
                options.setdefault('expected_client', (*self._expected_origin, *self._expected_size))
        send_left_drag(int(x1), int(y1), int(x2), int(y2), **options)

    def key_tap(self, vk: int) -> None:
        self._guard_input()
        send_key_tap(int(vk), guard=self._guard_input)

    def move_cursor(self, x: int, y: int) -> None:
        self._guard_input((x,y))
        if not user32.SetCursorPos(int(x), int(y)):
            raise RuntimeError("鼠标未能移开，停止复核。")

    def cursor_pos(self) -> tuple[int, int]:
        return get_cursor_pos()

    def client_origin(self, title_substring: str) -> Optional[tuple[int, int]]:
        origin = _client_origin(self._resolve(title_substring))
        if title_substring == self._target_window:
            self._expected_origin = origin
        return origin

    def client_size(self, title_substring: str) -> Optional[tuple[int, int]]:
        size = _client_size(self._resolve(title_substring))
        if title_substring == self._target_window:
            self._expected_size = size
        return size

    def is_foreground(self, title_substring: str) -> bool:
        hwnd = self._resolve(title_substring)
        return bool(hwnd and hwnd == user32.GetForegroundWindow())
