"""Mapping and teardown in an isolated, transparent Tk interpreter."""
import gc
import tkinter as tk
import unittest
import weakref

import workspace_art
from tk_traces import on_destroy, watch_write


class ChromeTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.configure(bg='#f3f7fa')
        self.root.attributes('-alpha', 0.0)
        self.errors = []
        self.root.report_callback_exception = lambda *e: self.errors.append(e)

    def tearDown(self):
        self.root.destroy()
        self.assertFalse(self.errors)

    def test_deferred_corners_follow_color_and_survive_remap(self):
        button = tk.Button(self.root, text='测试', bg='white')
        button.pack()
        before = self.root.image_names()
        workspace_art.soften(button, 7)
        button.configure(bg='red')
        button._round()
        self.assertFalse(button._corners)
        self.assertEqual(self.root.image_names(), before)
        mapped = []
        button.bind('<Map>', lambda e: mapped.append('map'), add='+')
        self.root.deiconify()
        self.root.update()
        corners = list(button._corners)
        self.assertEqual(len(corners), 4)
        self.assertTrue(all(c.winfo_ismapped() for c in corners))
        self.assertEqual(button._colors[1], 'red')
        self.assertTrue(all(c.bind('<Button-1>') for c in corners))
        button.pack_forget()
        self.root.update()
        button.configure(bg='blue')
        button._round()
        button.pack()
        self.root.update()
        self.assertEqual(button._colors[1], 'blue')
        self.assertEqual(button._corners, corners)
        self.assertEqual(mapped, ['map','map'])
        self.assertEqual(len(self.root.image_names()), len(before)+4)

    def test_only_the_owner_triggers_cleanup_and_releases_its_tag(self):
        callbacks = []
        variable = tk.StringVar(self.root)
        dialog = tk.Toplevel(self.root)
        dialog.withdraw()
        seen = []
        dialog.bind('<Destroy>', lambda e: seen.append(str(e.widget)), add='+')
        original = set(dialog.bindtags())
        on_destroy(dialog, lambda: callbacks.append('destroy'))
        watch_write(dialog, variable, lambda *_: callbacks.append('write'))
        tags = set(dialog.bindtags()) - original
        self.assertEqual(len(tags), 2)
        frame = tk.Frame(dialog)
        frame.destroy()
        variable.set('before')
        self.assertEqual(callbacks, ['write'])
        dialog.destroy()
        variable.set('after')
        self.assertEqual(callbacks, ['write', 'destroy'])
        self.assertEqual(seen, [str(frame), str(dialog)])
        self.assertFalse(variable.trace_info())
        for tag in tags:
            self.assertFalse(self.root.tk.call('bind', tag, '<Destroy>'))
            self.assertFalse(self.root.tk.call('info', 'commands', tag))
        ref = weakref.ref(dialog)
        del frame, dialog
        gc.collect()
        self.assertIsNone(ref())


def tearDownModule():
    gc.collect()
