"""离线记录测试。可另运行 python test_diagnostics.py --window 测试窗口和历史切换。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import diagnostics as d
import reward_bench as rb
from front_library import Match
from test_reward import scene


def _pair():
    before, after = (rb.inspect(scene(slots)) for slots in ([0, 2], [0, 2, 4]))
    before.rgb = scene([0, 2])
    after.rgb = scene([0, 2, 4])
    after.hits[0] = before.hits[0] = Match("老鲤 · 默认", 8, 20, .452)
    after.hits[2] = before.hits[2] = Match("山 · 乌云", 9, 25, 1.243)
    after.hits[4] = Match("老鲤 · 默认", 8, 12, .621)
    return before, after


class Diagnostics(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.before, self.after = _pair()

    def test_failure_round_trip(self):
        record = d.record(self.root, self.before, self.after, "选中反馈不足", 4, {2}, early=self.before)
        self.assertFalse(record["warning"])
        folder = Path(record["path"])
        self.assertEqual(len(list(folder.glob("*.png"))), 6)
        saved = json.loads((folder / "识别记录.json").read_bytes())
        self.assertEqual(saved["reason"], "选中反馈不足")
        self.assertEqual(saved["added"], 5)
        self.assertEqual(saved["elites"], [3])
        slots = saved["frames"]["after"]
        self.assertEqual([x["state"] for x in slots[:5]], ["原有", "空位", "精锐", "空位", "新增"])
        self.assertEqual(slots[4]["votes"], 12)
        self.assertEqual(slots[4]["error_px"], .621)
        self.assertEqual(slots[4]["name"], "老鲤")
        self.assertEqual(slots[4]["skin"], "默认")
        read = d._load(folder)
        np.testing.assert_array_equal(np.asarray(read["_images"]["after"]), self.after.rgb)
        with Image.open(folder / "领奖后_标注.png") as marked:
            self.assertGreater(marked.height, self.after.rgb.shape[0])
            self.assertEqual(marked.getpixel((rb.DEFAULT_BOXES[4][0]-rb.LEFT, 5)), (255,102,116))

    def test_missing_frame_and_write_error(self):
        result = d.record(self.root, None, self.after, "无基准")
        self.assertNotIn("before", result["frames"])
        self.assertEqual(result["frames"]["after"][0]["state"], "待确认")
        with patch.object(d, "_save", side_effect=PermissionError("只读")):
            result = d.record(self.root, self.before, None, "中断")
        self.assertIn("只读", result["warning"])
        self.assertEqual(result["path"], "")
        self.assertIn("before", result["_images"])

    def test_success_in_memory(self):
        result = d.record(self.root, self.before, self.after, "已售出", 4, success=True)
        self.assertEqual(result["path"], "")
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(result["frames"]["after"][4]["state"], "新增")
        original = self.after.rgb.copy()
        self.after.rgb.fill(0)
        np.testing.assert_array_equal(np.asarray(result["_images"]["after"]), original)

    def test_quota_preserves_existing_files(self):
        first = d.record(self.root, self.before, self.after, "首次")
        folder = Path(first["path"])
        mine = folder / "自己的文件.txt"
        mine.write_text("保留", encoding="utf-8")
        for limit in ("_MAX_RECORDS", "_MAX_BYTES"):
            with patch.object(d, limit, 1):
                result = d.record(self.root, self.before, self.after, "复核")
                self.assertTrue(result["warning"])
                self.assertFalse(result["path"])
                self.assertEqual(mine.read_text(encoding="utf-8"), "保留")
                self.assertEqual(d._load(folder)["reason"], "首次")


def _window_test():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    with tempfile.TemporaryDirectory() as tmp:
        before, after = _pair()
        latest = None
        view = d.show(root, tmp, lambda: latest)
        root.update()
        assert view.current is None
        d.record(tmp, before, after, "未看到选中反馈", 4, {2}, early=before)
        latest = d.record(tmp, before, after, "已确认出售", 4, {2}, success=True)
        view.refresh()
        root.update()
        assert view.current is latest and len(view.photos) == 2
        view.picker.current(1)
        view.select()
        root.update()
        assert len(view.photos) == 3
        for size in ("680x510", "1240x870"):
            view.geometry(size)
            root.update()
            view.marked.set(not view.marked.get())
            view.render()
            root.update()
            print(size, "window", view.winfo_geometry(), "content", view.canvas.bbox("all"))
            assert view.content.winfo_reqwidth() <= view.content_width + 5
        view.destroy()
        root.destroy()
        assert not errors, errors
        print("Window preview and history OK")

def tearDownModule():
    # Release destroyed Tcl interpreters on their creator thread before
    # another test module starts workers which can trigger cyclic GC.
    import gc
    gc.collect()


if __name__ == "__main__":
    if "--window" in sys.argv:
        _window_test()
    else:
        unittest.main()
