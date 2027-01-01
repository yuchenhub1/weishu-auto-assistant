"""Regression for the two 22:13 fund transitions. No desktop input."""
import unittest
import fund_cycle as fc
import reward_bench as bench
import viewport
import test_v212

class SwitchGeometry(unittest.TestCase):
    def scenario(self,origin):
        f=test_v212.Funds()
        f.setUp()
        f.b.layout=bench.Layout(origin,(1920,1080))
        grab=f.b.grab
        def shifted(box):
            if box==f.b.layout.bounds():
                return grab(box)
            x,y,w,h=box
            return grab((x-origin[0],y-origin[1],w,h))
        f.b.grab=shifted
        return f

    def test_window_offset_both_directions(self):
        for origin in [(646,152),(-1840,45),(98,-960),(0,0)]:
            with self.subTest(origin=origin):
                f=self.scenario(origin)
                f.b.held={0:9,1:0,6:1,7:1,9:9}
                f.c.mode=fc.STACK
                f.e._read_money.return_value=(18,.93)
                f.c.update(18)
                self.assertEqual(f.c.mode,fc.ECON)
                self.assertEqual(f.b.clicks,[7,6])
                f.e._read_money.return_value=(91,.93)
                f.c.update(91)
                self.assertEqual(f.c.mode,fc.STACK)
                self.assertEqual(f.b.clicks,[7,6,1])
                self.assertEqual(f.b.held,{0:9,9:9})

    def test_saved_boxes_and_physical_scaling(self):
        f=self.scenario((646,152))
        f.cfg.reward_boxes=[list(b) for b in bench.DEFAULT_BOXES]
        f.b.client_size=lambda _: (1908,1073)
        f.e.backend=viewport.for_window(f.b,'game',(1920,1080))
        layout=f.e._reward_layout(f.cfg)
        self.assertFalse(layout.fits(f.cfg.bench_region_tuple()))
        region=f.cfg.bench_screen_region(layout.origin)
        self.assertEqual(region,(919,741,1230,192))
        self.assertTrue(layout.fits(region))
        self.assertEqual(layout.target(6),(1724,832))
        self.assertEqual(layout.target(7),(1846,832))
        self.assertEqual(f.e.backend.physical(*layout.target(7)),(1838,828))

    def test_absolute_and_missing_regions(self):
        cfg=test_v212.settings()
        cfg.relative_to_window=False
        self.assertEqual(cfg.bench_screen_region((646,152)),cfg.bench_region_tuple())
        cfg.bench_region_left=None
        self.assertIsNone(cfg.bench_screen_region((646,152)))

    def test_incomplete_region_still_stops_before_sale(self):
        f=self.scenario((646,152))
        f.cfg.bench_region_width=975
        with self.assertRaisesRegex(RuntimeError,'十格'):
            f.c.update(19)
        self.assertFalse(f.b.keys or f.b.clicks)

    def test_f8_protected_operators_survive_shifted_start(self):
        f=self.scenario((646,152))
        import run_session
        f.e.session=run_session.Session(f.e,f.cfg,[0,1,2],[0,1,2],['A','B','C'],{})
        f.e.session.record(f.b.layout.capture(f.b))
        f.c.update(19)
        self.assertEqual(f.c.mode,fc.ECON)
        self.assertFalse(f.b.clicks or f.b.keys)
