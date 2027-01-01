"""Offline six-card purchases with real text strips and price badges."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import core
import game_ui
import run_session
import shop_names
import shop_prices
import shop_slots


def preset(name):
    key = '录像_' + name
    return core.TemplateImage(name, shop_names.load()[key], stack_name=name, shop_text=key)


class DuplicateCards(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset, token)
        self.shot = np.zeros((279, 1313, 3), np.uint8)
        self.templates = [preset('诗怀雅'), preset('雪猎')]
        self.cfg = core.ClickerConfig(strategy={'reserve': 15})
        self.session = run_session.Session(None, self.cfg, [0, 1], [0, 1], ['诗怀雅', '雪猎'], {})

    def place(self, slot, price, damage=0, index=0):
        x = 219*slot + 7
        text = self.templates[index].rgb
        h, w = text.shape[:2]
        self.shot[254-h:254, x:x+w] = text
        self.shot[254-h:254-h+damage, x:x+min(111, w)] = 80
        x = 106 + 219*slot
        if price is not None:
            self.shot[7:47, x-25:x+25] = shop_prices._badges()[price][:, :, None]

    def choose(self, funds=17, indices=(0,), counts=None, full=False, last=False):
        return self.session.choose(self.shot, self.templates, indices, counts or {}, full, funds, last)

    def slot(self, hit):
        return hit.center[0]*6 // self.shot.shape[1]

    def test_same_name_expensive_copy_cannot_hide_discount(self):
        self.place(1, 5)
        self.place(4, 1, damage=6)
        best = core.best_match(self.shot, self.templates[:1])
        self.assertEqual(self.slot(best), 1)
        with patch('shop_names.prepare', wraps=shop_names.prepare) as prepare:
            hit, cost = self.choose()
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual((hit.template_index, self.slot(hit), cost), (0, 4, 1))
        self.assertLess(hit.score, best.score)
        self.assertEqual(shop_slots.verify(self.shot, self.templates[0], hit), hit)
        self.shot[:, 875:1094] = 0
        self.assertEqual(shop_slots.verify(self.shot, self.templates[0], hit).template_index, -1)
        self.assertEqual(self.choose()[0].template_index, -1)

    def test_unknown_and_unaffordable_then_free(self):
        self.place(0, None)
        self.place(2, 2, damage=3)
        self.place(5, 0, damage=7)
        for reserve, funds, last in [(15, 15, False), (0, 0, True), (0, 0, False)]:
            self.session.reserve = reserve
            hit, cost = self.choose(funds, last=last)
            self.assertEqual((self.slot(hit), cost), (5, 0))
        self.shot[:65] = 0
        self.assertEqual(self.choose(10, last=True)[0].template_index, -1)
        self.session.reserve = 15
        self.assertEqual(self.choose(99)[0].template_index, -1)
        self.assertEqual(self.choose(None)[0].template_index, -1)

    def test_discount_keeps_score_order_pair_priority_and_threshold(self):
        self.place(1, 5)
        self.place(4, 1, damage=8)
        self.place(5, 1, damage=2, index=1)
        self.assertEqual(self.choose(indices=[0, 1])[0].template_index, 1)
        for full in (False, True):
            hit, cost = self.choose(indices=[0, 1], counts={0: 2}, full=full)
            self.assertEqual((hit.template_index, self.slot(hit), cost), (0, 4, 1))
        self.cfg.threshold = .99
        self.assertEqual(self.choose(indices=[0, 1], counts={0: 2}, full=True)[0].template_index, -1)

    def test_custom_capture_uses_its_own_pixels_and_same_slot(self):
        rng = np.random.default_rng(217)
        self.templates[0] = core.TemplateImage('custom', rng.integers(0, 256, (38, 73, 3), np.uint8))
        self.place(1, 4)
        self.place(3, 2, damage=3)
        hit, cost = self.choose()
        self.assertEqual((hit.template_index, self.slot(hit), cost), (0, 3, 2))
        self.assertEqual(shop_slots.verify(self.shot, self.templates[0], hit).center, hit.center)
        self.shot[:, 657:875] = 0
        self.assertLess(shop_slots.verify(self.shot, self.templates[0], hit).score, self.cfg.threshold)

    def test_scaled_verify_does_not_jump_to_better_copy(self):
        self.place(0, 5)
        self.place(3, 1, damage=7)
        self.shot = cv2.resize(self.shot, None, fx=100/90, fy=100/90)
        game_ui.active.set((100, 1920))
        hit, cost = self.choose()
        self.assertEqual((self.slot(hit), cost), (3, 1))
        self.assertEqual(shop_slots.verify(self.shot, self.templates[0], hit).center, hit.center)

    def test_affordable_winner_needs_no_more_search(self):
        self.place(1, 2)
        self.place(5, 0, damage=3)
        with patch('shop_slots.alternatives') as alternatives:
            hit, cost = self.choose()
            self.assertEqual((self.slot(hit), cost), (1, 2))
            alternatives.assert_not_called()

    def test_stale_purchase_rechecks_selected_price_and_cell(self):
        self.place(1, 5)
        self.place(4, 1, damage=5)
        hit, cost = self.choose()

        def still_same():
            return core.Engine._same_purchase(self.shot, self.shot, hit, self.templates[0],
                                              self.cfg.threshold, cost, True)

        self.assertTrue(still_same())
        self.place(4, 3, damage=5)
        self.assertFalse(still_same())
        self.shot[:, 875:1094] = 0
        self.place(1, 1)
        self.assertFalse(still_same())

    def test_solid_template_cannot_reappear_through_slot_fallback(self):
        self.place(3, 1)
        original, _ = self.choose()
        blank = core.TemplateImage('blank', np.full((37, 63, 3), (55, 99, 123), np.uint8))
        self.assertFalse(blank.has_signal)
        self.assertFalse(shop_slots.alternatives(self.shot, blank, original, {}, .85))
        self.assertFalse(list(shop_slots._literal(self.shot, blank, [3], 0)))
        self.assertEqual(shop_slots.verify(self.shot, blank, original).template_index, -1)


if __name__ == '__main__':
    unittest.main()
