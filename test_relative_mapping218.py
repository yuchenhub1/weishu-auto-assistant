"""In-memory form and window geometry. All platform and save calls are mocked."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import auto_clicker
import core
import viewport
from test_shot_mapping218 import Value


class ToggleMapping(unittest.TestCase):
    def app(self, origin=(65,40), size=(1280,720), reference=(1920,1080)):
        self.enterContext(patch('auto_clicker.winapi.get_client_origin',return_value=origin))
        self.warning = self.enterContext(patch('auto_clicker.messagebox.showwarning'))
        backend = SimpleNamespace(client_size=lambda title:size,client_origin=lambda title:origin)
        return SimpleNamespace(root=None,backend=backend,var_target=Value('frozen'),
            var_relative=Value(False),calibration_size=list(reference),refresh_box_size=[194,66],
            _is_busy_ui=lambda:False,_save_config_silent=Mock(return_value=True),_log=Mock(),
            _parse_optional_int=lambda v,n:int(v),var_click_x=Value('1801'),var_click_y=Value('727'),
            var_region=Value('362,800,1312,279'),var_bench_region=Value('273,589,1230,192'),
            var_coin_region=Value('786,542,586,127'),var_money_region=Value('1788,808,44,26'))

    @staticmethod
    def fields(app):
        return (app.var_region,app.var_bench_region,app.var_coin_region,app.var_money_region)

    def test_scaled_absolute_and_back_keeps_physical_edges(self):
        for origin in ((65,40),(-1200,66)):
            with self.subTest(origin=origin):
                app = self.app(origin)
                view = viewport.Scaled(app.backend,'frozen',(1920,1080))
                def physical(field):
                    x,y,w,h = core.parse_region_text(field.get())
                    l,t = view.physical(origin[0]+x,origin[1]+y)
                    r,b = view.physical(origin[0]+x+w,origin[1]+y+h)
                    return l,t,r-l,b-t
                expected = [physical(f) for f in self.fields(app)]
                auto_clicker.AutoClickerApp._on_toggle_relative(app)
                self.assertEqual([core.parse_region_text(f.get()) for f in self.fields(app)],expected)
                self.assertEqual((int(app.var_click_x.get()),int(app.var_click_y.get())),
                                 (origin[0]+1201,origin[1]+485))
                self.assertEqual(app.refresh_box_size,[129,44])
                app.var_relative.set(True)
                auto_clicker.AutoClickerApp._on_toggle_relative(app)
                self.assertEqual([physical(f) for f in self.fields(app)],expected)
                self.assertEqual(view.physical(origin[0]+int(app.var_click_x.get()),
                                               origin[1]+int(app.var_click_y.get())),
                                 (origin[0]+1201,origin[1]+485))
                self.warning.assert_not_called()
                self.assertEqual(app._save_config_silent.call_count,2)

    def test_without_reference_only_translates(self):
        app = self.app(reference=())
        auto_clicker.AutoClickerApp._on_toggle_relative(app)
        self.assertEqual(core.parse_region_text(app.var_region.get()),(427,840,1312,279))
        self.assertEqual((app.var_click_x.get(),app.var_click_y.get()),('1866','767'))

    def test_invalid_aspect_or_failed_save_reverts_form(self):
        for size in ((1280,800),(1280,720)):
            with self.subTest(size=size):
                app = self.app(size=size)
                app._save_config_silent.return_value = False
                original = [f.get() for f in self.fields(app)]
                auto_clicker.AutoClickerApp._on_toggle_relative(app)
                self.assertTrue(app.var_relative.get())
                self.assertEqual([f.get() for f in self.fields(app)],original)
                self.assertEqual((app.var_click_x.get(),app.var_click_y.get()),('1801','727'))
                self.assertEqual(app.refresh_box_size,[194,66])
                self.assertEqual(app._save_config_silent.called,size==(1280,720))


if __name__ == '__main__':
    unittest.main()
