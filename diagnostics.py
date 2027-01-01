"""奖励现场只读查看器。仅处理备战区横条，不访问桌面、游戏窗口或输入后端。"""
from __future__ import annotations

import io
import json
import re
import threading
from contextlib import suppress
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

import reward_bench as bench


_MAX_RECORDS = 60
_MAX_BYTES = 128 * 1024**2
_LOCK = threading.Lock()
_JSON = "识别记录.json"
_STAGES = {"before": "领奖前", "after": "领奖后", "early": "提前采样"}
_DIRECTORY = re.compile(r"\d{8}_\d{6}_\d{6}")
# 图框、表格字色和表格底色分别针对深色和浅色背景。
_COLORS = {
    "原有": ("#4be6ac", "#06734e", "#e4f8ef"),
    "新增": ("#ff6674", "#b32236", "#ffeff0"),
    "精锐": ("#ffce4b", "#895100", "#fff3ce"),
    "空位": ("#61b5ff", "#1858af", "#e7f2ff"),
    "待确认": ("#c1c9d4", "#495767", "#edf0f4"),
}


def _slots(snapshot, original, stage, added, elites):
    slots = []
    for i in range(10):
        hit = snapshot.hits.get(i)
        occupied = i in snapshot.occupied
        empty = i in snapshot.empty
        mark = "待确认"
        if occupied:
            if stage == "after" and added == i:
                mark = "新增"
            elif stage != "early" and i in elites:
                mark = "精锐"
            elif stage != "after" or (original is not None and i in original.occupied):
                mark = "原有"
                if stage == "after" and hit and i in original.hits and original.hits[i].id != hit.id:
                    mark = "待确认"
        elif empty:
            mark = "空位"
        label = hit.label if hit else ("有人 · 未匹配" if occupied else mark)
        name, _, skin = label.partition(" · ")
        slots.append({
            "slot": i+1, "state": mark, "occupied": occupied, "empty": empty,
            "label": label, "name": name, "skin": skin,
            "model": int(hit.id) if hit else None,
            "votes": int(hit.votes) if hit else None,
            "pose": int(hit.pose) if hit else None,
            "error_px": round(float(hit.error), 3) if hit else None,
            "badge": i in snapshot.weak_badges, "texture": i in snapshot.textured,
        })
    return slots


@lru_cache(maxsize=1)
def _font():
    try:
        return ImageFont.truetype("msyh.ttc", 15)
    except OSError:
        return None


def _marked(image, slots):
    """标签画在图下，避免挡住等阶标和脚底。"""
    w, h = image.size
    out = Image.new("RGB", (w, h+30), "#12263e")
    out.paste(image)
    draw = ImageDraw.Draw(out)
    font = _font()
    for (x, _, width, _), item in zip(bench.DEFAULT_BOXES, slots):
        left = max(0, round((x - bench.LEFT) * w / bench.WIDTH))
        right = min(w-1, round((x + width - bench.LEFT) * w / bench.WIDTH)-1)
        color = _COLORS[item["state"]][0]
        draw.rectangle((left, 0, right, h-1), outline=color, width=3)
        number = str(item["slot"])
        text = number
        if font:
            name = item["name"]
            while len(name) > 1 and font.getlength(number + "  " + name + "…") > right-left-5:
                name = name[:-1]
            text += "  " + name + ("…" if name != item["name"] else "")
        draw.text(((left+right)//2, h+14), text, font=font, anchor="mm", fill=color)
    return out


def _folders(root):
    if not root.exists():
        return []
    if root.is_symlink() or root.is_junction():
        raise OSError("诊断目录为链接，已跳过读写")
    return sorted((p for p in root.iterdir()
                   if _DIRECTORY.fullmatch(p.name) and p.is_dir()
                   and not p.is_symlink() and not p.is_junction()), reverse=True)


def _save(root, result, name):
    existing = _folders(root)
    if len(existing) >= _MAX_RECORDS:
        raise OSError(f"已保留 {_MAX_RECORDS} 条现场，请将旧记录移出奖励诊断目录")
    files = {}
    for stage, image in result["_images"].items():
        marked = _marked(image, result["frames"][stage])
        for kind, content in (("原图", image), ("标注", marked)):
            buffer = io.BytesIO()
            content.save(buffer, "PNG", compress_level=2)
            files[_STAGES[stage] + "_" + kind + ".png"] = buffer.getvalue()
    # 最后写入记录，避免窗口刷新时打开仅写入一半的图片。
    metadata = {k: v for k, v in result.items() if k not in ("_images", "path", "warning")}
    files[_JSON] = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
    used = sum(p.stat().st_size for folder in existing for p in folder.iterdir()
               if p.is_file() and not p.is_symlink())
    if used + sum(map(len, files.values())) > _MAX_BYTES:
        raise OSError("诊断目录将超过容量上限，请先移出部分旧记录")
    folder = root / name
    folder.mkdir(parents=True, exist_ok=False)
    created = []
    try:
        for file, data in files.items():
            path = folder / file
            with path.open("xb") as output:
                created.append(path)
                output.write(data)
    except (OSError, ValueError):
        # 仅清理本次独占新建的文件。清理失败时仍向界面报告原始写入错误。
        with suppress(OSError):
            if not (root.is_symlink() or root.is_junction() or folder.is_symlink() or folder.is_junction()):
                for path in reversed(created):
                    with suppress(OSError):
                        path.unlink(missing_ok=True)
                folder.rmdir()
        raise
    result["path"] = str(folder)


def record(root_path, before, after, reason, added=None, elites=(), success=False, early=None):
    """在工作线程中创建独立快照。写盘异常只影响存档，界面仍可查看最新记录。"""
    now = datetime.now()
    result = {
        "time": now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "reason": str(reason), "success": bool(success), "path": "", "warning": "",
        "added": int(added)+1 if added is not None else None,
        "elites": sorted(int(i)+1 for i in elites), "frames": {}, "_images": {},
    }
    for stage, snapshot in (("before", before), ("after", after), ("early", early)):
        if snapshot is None:
            continue
        result["frames"][stage] = _slots(snapshot, before, stage, added, {i-1 for i in result["elites"]})
        rgb = getattr(snapshot, "rgb", None)
        if rgb is None:
            rgb = snapshot.gray
        result["_images"][stage] = Image.fromarray(rgb).convert("RGB")
    if not success:
        try:
            with _LOCK:
                _save(Path(root_path) / "奖励诊断", result, now.strftime("%Y%m%d_%H%M%S_%f"))
        except (OSError, ValueError) as error:
            result["warning"] = f"未能保存完整现场，已保留本次预览。{error}"
    return result


def _load(folder):
    file = folder / _JSON
    if file.is_symlink() or file.stat().st_size > 256*1024:
        raise ValueError("记录文件异常")
    result = json.loads(file.read_bytes())
    result.update(path=str(folder), warning="", _images={})
    for stage, slots in result["frames"].items():
        if len(slots) != 10:
            raise ValueError("格位数量不完整")
        path = folder / (_STAGES[stage] + "_原图.png")
        if path.is_symlink():
            raise ValueError("截图文件为链接")
        with Image.open(path, formats=["PNG"]) as image:
            if image.width > 4096 or image.height > 1024:
                raise ValueError("截图尺寸异常")
            result["_images"][stage] = image.convert("RGB")
    return result


def _score(item):
    if not item or item["votes"] is None:
        return "—"
    origin="实战 " if item.get("pose")==3 else ""
    return f"{origin}{item['votes']} 点 / {item['error_px']:.2f} px"


def _change(previous, current):
    if not previous or not current:
        return "待确认", "缺少画面"
    if current["state"] in ("精锐", "新增"):
        return current["state"], current["state"]
    if previous["occupied"] and current["empty"]:
        return "待确认", "原位已空"
    if previous["empty"] and current["occupied"]:
        return "待确认", "疑似新增"
    if previous["model"] is not None and current["model"] is not None and previous["model"] != current["model"]:
        return "待确认", "外观变化"
    if previous["state"] == "待确认" or current["state"] == "待确认":
        return "待确认", "待确认"
    return current["state"], current["state"]


_BG, _INK, _SUB = "#eef4fb", "#122033", "#536981"


class _Viewer(tk.Toplevel):
    def __init__(self, parent, root_path, latest):
        super().__init__(parent)
        self.title("奖励识别调试  /  备战区十格对比")
        self.configure(bg=_BG)
        self.directory = Path(root_path) / "奖励诊断"
        self.latest = latest
        self.current = None
        self.photos = []
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.scale = min(1.6, max(1., self.winfo_fpixels("1i") / 96), max(1., sw/1080))
        w, h = min(sw-42, self.px(1120)), min(sh-100, self.px(910))
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{max(0,(sh-h)//2-28)}")
        self.minsize(min(640, w), min(420, h))
        bar = tk.Frame(self, bg="#12314e", padx=14, pady=11)
        bar.pack(fill="x")
        self.label(bar, "奖励识别调试", 17, True, "#ffffff", "#12314e").pack(side="left")
        tk.Button(bar, text="刷新", font=self.font(13, True), bg="#2f6bff", fg="white",
                  activebackground="#1b54e0", activeforeground="white", relief="flat",
                  padx=14, cursor="hand2", command=self.refresh).pack(side="right")
        self.marked = tk.BooleanVar(self, True)
        tk.Checkbutton(bar, text="标注", variable=self.marked, command=self.render,
                       font=self.font(13), bg="#12314e", fg="white", selectcolor="#12314e",
                       activebackground="#12314e", activeforeground="white").pack(side="right", padx=9)
        self.picker = ttk.Combobox(bar, state="readonly", font=self.font(13))
        self.picker.pack(side="right", padx=(14, 0), fill="x", expand=True)
        self.picker.bind("<<ComboboxSelected>>", self.select)
        self.picker.bind("<MouseWheel>", lambda event: "break")
        wrap = tk.Frame(self, bg=_BG)
        wrap.pack(fill="both", expand=True)
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(wrap, bg=_BG, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(wrap, command=self.canvas.yview)
        xscroll = ttk.Scrollbar(wrap, orient="horizontal", command=self.canvas.xview)
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.content = tk.Frame(self.canvas, bg=_BG)
        self.window = self.canvas.create_window(0, 0, anchor="nw", window=self.content)
        self.content.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.content_width = w-22
        self._pending = None
        self.canvas.bind("<Configure>", self.resize)
        self.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<F5>", self.refresh)
        self.refresh()
        if callable(self.latest):
            self.after(800, self.poll)

    def poll(self):
        # Follow the newest event without stealing focus or leaving the history
        # row the user is reading.
        if self.picker.current() == 0 and self.latest() is not self._last:
            self.refresh()
        self.after(800, self.poll)

    def px(self, v):
        return round(v*self.scale)

    def font(self, size, bold=False):
        return ("Microsoft YaHei UI", -self.px(size), "bold" if bold else "normal")

    def label(self, parent, value, size=13, bold=False, fg=_INK, bg=_BG, **kwargs):
        return tk.Label(parent, text=value, font=self.font(size, bold), bg=bg, fg=fg,
                        justify="left", anchor="w", **kwargs)

    def resize(self, event):
        width = max(self.px(760), event.width)
        self.canvas.itemconfigure(self.window, width=width)
        if self.content_width != width:
            self.content_width = width
            if self._pending:
                self.after_cancel(self._pending)
            self._pending = self.after(70, self.finish_resize)

    def finish_resize(self):
        self._pending = None
        self.render()

    def refresh(self, event=None):
        item = self.latest() if callable(self.latest) else self.latest
        self._last = item
        self.items = [item] if item else []
        options = [f"最近一次    {item['time']}"] if item else []
        self.notice = "暂无记录。一次领奖结束后，按 F5 刷新。"
        try:
            for folder in _folders(self.directory):
                if (folder / _JSON).is_file() and (not item or str(folder) != item["path"]):
                    self.items.append(folder)
                    dt = datetime.strptime(folder.name, "%Y%m%d_%H%M%S_%f")
                    options.append("历史现场    " + dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
        except (OSError, ValueError) as exc:
            self.notice = f"无法读取历史现场。{exc}"
        self.picker.configure(values=options or ["暂无记录"])
        self.picker.current(0)
        self.select()

    def select(self, event=None):
        self.current = None
        if self.items:
            data = self.items[self.picker.current()]
            try:
                self.current = _load(data) if isinstance(data, Path) else data
                self.render()
                self.canvas.yview_moveto(0)
                return
            except (ValueError, KeyError, TypeError, AttributeError, OSError, Image.DecompressionBombError) as exc:
                self.current = None
                self.notice = f"无法读取这条记录。{exc}"
        self.render()

    def render(self):
        for child in self.content.winfo_children():
            child.destroy()
        self.photos.clear()
        record = self.current
        width = self.content_width - 32
        if not record:
            self.label(self.content, self.notice, 15, True, wraplength=width).pack(anchor="w", padx=16, pady=20)
            return
        outcome = "出售已确认" if record["success"] else "需复核"
        message = f"{outcome}    {record['reason']}"
        self.label(self.content, message, 15, True, wraplength=width).pack(fill="x", padx=16, pady=(10, 3))
        if record["warning"]:
            self.label(self.content, record["warning"], fg="#a54421", wraplength=width).pack(fill="x", padx=16)
        legend = tk.Frame(self.content, bg=_BG)
        legend.pack(fill="x", padx=16, pady=5)
        for mark, (_, fg, bg) in _COLORS.items():
            self.label(legend, mark, 12, True, fg, bg, padx=9, pady=2).pack(side="left", padx=(0, 5))
        self.label(legend, "匹配点越多、误差越小，匹配越可靠。", 12, False, _SUB).pack(side="right")
        for stage in ("before", "after"):
            self.frame_view(record, stage, width)
        grid = tk.Frame(self.content, bg="white")
        grid.pack(fill="x", padx=16, pady=(8, 3))
        cols = ("格位", "领奖前", "匹配点 / 误差", "领奖后", "匹配点 / 误差", "判断")
        for j, (name, weight) in enumerate(zip(cols, (2, 6, 4, 6, 4, 3))):
            grid.columnconfigure(j, weight=weight, uniform="cols")
            self.label(grid, name, 13, True, "white", "#254564", padx=6, pady=4).grid(row=0, column=j, sticky="nsew")
        frames = record["frames"]
        for i in range(10):
            pre, post = [frames[key][i] if key in frames else None for key in ("before", "after")]
            state, text = _change(pre, post)
            vals = (str(i+1), pre["label"] if pre else "—", _score(pre),
                    post["label"] if post else "—", _score(post), text)
            for j, val in enumerate(vals):
                _, fg, bg = _COLORS[state]
                if j != 5:
                    fg = _SUB if j in (2, 4) else _INK
                    bg = "#f7fafd" if i % 2 else "white"
                self.label(grid, val, 13, j == 5, fg, bg, padx=6, pady=3,
                           wraplength=int(width*.24)-23 if j in (1, 3) else 0
                           ).grid(row=i+1, column=j, sticky="nsew")
        if "early" in frames:
            self.frame_view(record, "early", width)
        source = record["path"] or "仅本次预览"
        self.label(self.content, source, 12, False, _SUB, wraplength=width).pack(fill="x", padx=16, pady=(5, 14))

    def frame_view(self, record, stage, width):
        name = _STAGES[stage]
        image = record["_images"].get(stage)
        if image is None:
            self.label(self.content, f"{name}    缺少可用画面", 13, False, _SUB, "white",
                       padx=10, pady=12).pack(fill="x", padx=16, pady=4)
            return
        if self.marked.get():
            image = _marked(image, record["frames"][stage])
        self.label(self.content, name, 13, True).pack(anchor="w", padx=16, pady=(4, 2))
        img = image.resize((width, round(width*image.height/image.width)), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img, master=self)
        self.photos.append(photo)
        tk.Label(self.content, image=photo, borderwidth=0).pack(padx=16)


def show(parent, root_path, latest=None):
    """非模态窗口。F5 重新取得最近一次记录及磁盘历史。"""
    return _Viewer(parent, root_path, latest)
