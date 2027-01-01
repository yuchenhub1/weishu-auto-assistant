"""Money OCR regression. Only the small numeric strips are kept."""
import unittest
from pathlib import Path
import cv2,numpy as np,core
folder=Path(__file__).parent/'assets/money_digits'
T=core.load_money_digit_templates(sorted(folder.glob('*.png')))
def render(n):
 text=str(n)
 im=np.zeros((27,45,3),np.uint8)
 for i,c in enumerate(text):
  a=cv2.imdecode(np.fromfile(folder/(c+'.png'),np.uint8),0)
  w=8 if c=='1' else 14
  x=(45-17*len(text))//2+17*i+(17-w)//2
  im[3:23,x:x+w]=cv2.resize(a,(w,20),interpolation=cv2.INTER_AREA)[:,:,None]/255*np.array([255,200,0])
 return im


class Clip:
    def __init__(self,image):
        self.image=image

    def grab(self,bbox):
        x,y,w,h=bbox
        return self.image[y:y+h,x:x+w]


class Funds214(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent/'tests/funds.npz') as z:
            cls.data=dict(z)

    def test_exact_manual_preview(self):
        shot=self.data['preview']
        self.assertEqual(shot.shape,(23,45,3))
        amount,score=core.read_money_amount(shot,T)
        self.assertEqual(amount,49)
        self.assertGreaterEqual(score,.8)
        self.assertIsNone(core.read_money_amount(shot,T,.99))
        source=Clip(np.pad(shot,((4,4),(0,0),(0,0))))
        self.assertEqual(core.read_funds(source,(0,4,45,23),False,T,.8)[0],49)

    def test_wide_zero_is_kept(self):
        for follow in (True,False):
            for box in ((58,22,45,23),(58,18,44,26)):
                self.assertEqual(core.read_funds(Clip(self.data['forty']),box,follow,T,.8)[0],40)

    def test_bright_and_dark_readings(self):
        for key,n in [('flash',27),('dim',36)]:
            self.assertEqual(core.read_funds(Clip(self.data[key]),(58,22,45,23),False,T,.8)[0],n)

    def test_incomplete_or_unrelated(self):
        image=render(40)
        image[:,22:]=0
        for shot in [image,render(40)[:,:,::-1],np.zeros_like(image),np.full_like(image,[255,200,0])]:
            self.assertIsNone(core.read_money_amount(shot,T))

    def test_zero_to_ninety_nine(self):
        for scale in (1.,.67,1.333,2.):
            for n in range(100):
                with self.subTest(scale=scale,n=n):
                    shot=cv2.resize(render(n),None,fx=scale,fy=scale)
                    self.assertEqual(core.read_money_amount(shot,T)[0],n)

    def test_preview_save_and_retest(self):
        # Headless UI. Exercise real preview, save callback and OCR without any OS input.
        import auto_clicker as ui
        from unittest.mock import MagicMock,patch
        from tempfile import TemporaryDirectory
        app=MagicMock()
        app._is_busy_ui.return_value=False
        app._get_origin_or_zero.return_value=(0,0)
        app._money_digit_threshold=.8
        app.px=lambda n:n
        app.follow_money_digits=True
        box=(1788,812,45,23)
        app.var_money_region.get.return_value=core.format_region_text(*box)
        app._view_backend.return_value.grab.return_value=np.pad(self.data["preview"],((2,2),(0,0),(0,0)))
        with TemporaryDirectory() as tmp, patch.object(ui,"tk") as tk, patch.object(ui,"ImageTk"), patch.object(ui,"messagebox") as msg:
            path=Path(tmp)/"config.json"
            def save():
                l,t,w,h=core.parse_region_text(app.var_money_region.set.call_args.args[0])
                core.save_config_file(path,core.ClickerConfig(money_region_left=l,money_region_top=t,
                    money_region_width=w,money_region_height=h,follow_money_digits=app.follow_money_digits))
            app._save_config_silent.side_effect=save
            win=tk.Toplevel.return_value
            win.winfo_reqwidth.return_value=400
            win.winfo_reqheight.return_value=200
            win.winfo_screenwidth.return_value=1920
            win.winfo_screenheight.return_value=1080
            def confirm():
                for call in app._button.call_args_list:
                    if "使用此区域" in call.args[1]:
                        call.args[2]()
                        return
                self.fail("缺少确认按钮")
            win.wait_window.side_effect=confirm
            ui.AutoClickerApp._show_region_preview_confirm(app,"资金数字区域",app.var_money_region,box,(0,0),None)
            self.assertTrue(any("当前读数  49" in c.kwargs.get("text","") for c in tk.Label.call_args_list))
            cfg=core.load_config_file(path)
            self.assertEqual(cfg.money_region_tuple(),box)
            self.assertFalse(cfg.follow_money_digits)
            ui.AutoClickerApp._test_money_reading(app)
            msg.showwarning.assert_not_called()
            self.assertIn("49",msg.showinfo.call_args.args[1])
            self.assertEqual(app._view_backend.return_value.grab.call_args.args[0],(1788,810,45,27))
