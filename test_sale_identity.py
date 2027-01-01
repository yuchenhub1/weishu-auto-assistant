"""Offline panel crops taken from the supplied recording, without input devices."""
import unittest
import cv2
import numpy as np
import sale_identity as sid


class SaleIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(sid._ROOT/'validation.npz') as data:
            cls.titles = data['title']
            cls.stats = data['stats']

    def frame(self, i):
        rgb = np.zeros((1080,1920,3),np.uint8)
        rgb[300:345,:300] = self.titles[i]
        rgb[385:495,:120] = self.stats[i]
        return rgb

    def test_operators(self):
        for i,name in enumerate(('诗怀雅','烛煌','帕拉斯','耶拉','荒芜拉普兰德')):
            with self.subTest(name=name):
                self.assertTrue(sid.verify(self.frame(i),name))
                self.assertFalse(sid.verify(self.frame(i),'拉普兰德'))
                self.assertFalse(sid.verify(self.frame(i),'琳琅诗怀雅'))

    def test_unavailable(self):
        for invalid in (None, self.frame(5), np.zeros((1080,1920,3),np.uint8),
                        self.frame(0)[:360], self.frame(0)[:,:,0]):
            self.assertFalse(sid.verify(invalid,'诗怀雅'))
            self.assertFalse(sid.verify(invalid,''))
        damaged = self.frame(0)
        damaged[385:495] = 0
        self.assertFalse(sid.verify(damaged,'诗怀雅'))

    def test_scaled(self):
        for width in (1280,1920,2560):
            frame = cv2.resize(self.frame(0),(width,width*9//16))
            self.assertTrue(sid.verify(frame,'诗怀雅 · 默认'))

    def test_unknown(self):
        self.assertFalse(sid.verify(self.frame(0),'模板_20261229.png'))
        self.assertEqual(sid.canonical('Pith(卫戍协议) · 默认'),'Pith')
