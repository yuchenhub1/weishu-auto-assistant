"""Offline guard for a game-rendered pointer whose OS hotspot has already moved."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import core
import game_ui
import screen_test
import shop_cursor
import shop_names
import shop_slots
from test_refresh217 import Replay
from test_v212 import Shop


KEY = '叠层_摆渡人'


def fixture(slot=3, *, covered=True, offset=45):
    image = np.zeros((279, 1313, 3), np.uint8)
    strip = shop_names.load()['录像_摆渡人']
    left = round(slot*1313/6)+7
    image[143:251, left:left+193] = strip
    if covered:
        # Render only the bright diagonal. No mouse events or screenshot reads.
        patch_ = image[224:264, left+offset:left+offset+38]
        patch_[shop_cursor._TIP>0] = 255
    return image


class CursorGuard(unittest.TestCase):
    def setUp(self):
        token = game_ui.active.set(None)
        self.addCleanup(game_ui.active.reset, token)

    def test_only_qualifying_text_unbought_in_all_six_slots(self):
        for i in range(6):
            hidden = fixture(i)
            with self.subTest(slot=i):
                self.assertEqual(shop_cursor.covered_slot(hidden, (KEY,)), i)
                self.assertIsNone(shop_cursor.covered_slot(hidden, (KEY,), {i}))
                self.assertIsNone(shop_cursor.covered_slot(hidden, ('叠层_忍冬',)))
                self.assertIsNone(shop_cursor.covered_slot(fixture(i, covered=False), (KEY,)))
                self.assertIsNone(shop_cursor.covered_slot(fixture(i, offset=138), (KEY,)))
        self.assertIsNone(shop_cursor.covered_slot(fixture(), ()))
        self.assertIsNone(shop_cursor.covered_slot(fixture()[:40], (KEY,)))

    def test_shared_pact_different_visible_name_is_not_a_reason_to_wait(self):
        other = shop_names.load()['录像_忍冬'][-35:, 28:111]
        for slot in range(6):
            hidden = fixture(slot)
            left = round(slot*1313/6)+7
            # Leave the expected pacts in place, but change the name.
            hidden[216:251, left+28:left+111] = other
            tip = hidden[224:264, left+45:left+83]
            tip[shop_cursor._TIP>0] = 255
            self.assertTrue(list(shop_cursor.arrows(hidden[-198:])))
            self.assertIsNone(shop_cursor.covered_slot(hidden, (KEY,)))

    def test_arrow_beside_the_text_does_not_block_refresh(self):
        for offset in (96, 100, 105):
            image = fixture(offset=offset)
            self.assertTrue(list(shop_cursor.arrows(image[-198:])))
            self.assertIsNone(shop_cursor.covered_slot(image, (KEY,)))

    def test_short_name_can_be_obscured_by_the_cursor_body(self):
        image = np.zeros((279, 1313, 3), np.uint8)
        text = shop_names.load()['录像_锏']
        image[251-len(text):251, 663:856] = text
        patch_ = image[208:, 708:778]
        patch_[shop_cursor._POINTER[:len(patch_)]>0] = 193
        patch_[:40, :38][shop_cursor._TIP>0] = 255
        self.assertEqual(shop_cursor.covered_slot(image, ('录像_锏',)), 3)

    def test_reward_already_owns_the_row(self):
        hidden = fixture()
        with patch('core.reward_pending', return_value=True):
            self.assertIsNone(shop_cursor.covered_slot(hidden, (KEY,)))
        with patch('core.reward_pending', side_effect=AssertionError('duplicate check')):
            self.assertEqual(shop_cursor.covered_slot(hidden, (KEY,), checked_shop=True), 3)

    def test_display_scale_and_ui_scale(self):
        for ui, width in ((90, 1280), (90, 2560), (100, 1920), (100, 3840)):
            with self.subTest(ui=ui, width=width):
                factor = width/1920*ui/90
                image = cv2.resize(fixture(), None, fx=factor, fy=factor)
                game_ui.active.set((ui, width))
                self.assertEqual(shop_cursor.covered_slot(image, (KEY,)), 3)

    def test_partial_name_does_not_authorize_purchase_or_expose_star(self):
        template = core.TemplateImage('A', shop_names.load()[KEY], shop_text=KEY)
        hidden, fresh = fixture(), fixture(covered=False)
        original = core.best_match(fresh, [template])
        self.assertGreater(original.score, .95)
        self.assertLess(shop_slots.verify(hidden, template, original).score, .85)
        res = screen_test.analyze(hidden, core.ClickerConfig(game_ui_mode='off'))
        label = [m for m in res.marks if m.lane=='card'][3]
        self.assertIn('指针遮挡', label.text)
        self.assertNotIn('★', label.text)
        self.assertEqual(label.color, screen_test.AMBER)
        self.assertTrue(any('移开' in note for note in res.notes))

    def run_shop(self, hidden_frames, *, stop=False):
        api = Replay()
        api.cfg.template_kind=['operator']
        api.cfg.game_ui_mode='off'
        api.limit=2
        api.moves=[]
        api.reads=0
        hidden, clean = fixture(), fixture(covered=False)
        template = core.TemplateImage('A', shop_names.load()[KEY], shop_text=KEY)
        def move(x,y):
            api.moves.append((x,y))
            if stop:
                api.engine.request_stop()
        def grab(rect):
            api.now += api.capture
            api.reads += 1
            if api.reads > 120:
                raise AssertionError('unbounded retry')
            api.frame[800:1079,361:1674] = hidden if api.reads <= hidden_frames else clean
            return Shop.grab(api,rect).copy()
        api.grab=grab
        api.move_cursor=move
        with patch('time.perf_counter',api.clock), patch('shop_recovery.monotonic',api.clock), \
                patch('core.front_library.load',return_value=None), patch('core.load_templates',return_value=[template]), \
                patch('core.find_reward_option_centers',return_value=[]), patch('shop_recovery.state',return_value='normal'), \
                patch('run_session.Session.reconcile'), patch('run_session.Session.buy'), \
                patch.object(api.engine,'_remember_purchase'):
            api.engine.run()
        return api

    def test_lingering_game_arrow_defers_until_rechecked(self):
        api = self.run_shop(6)
        self.assertFalse(api.engine.state.last_error)
        self.assertEqual(api.moves, [(1530,430)])
        self.assertEqual(len(api.clicks),2)
        self.assertTrue(all(1018<=x<1236 and y>=800 for x,y in api.clicks))
        self.assertGreaterEqual(api.reads,8)
        self.assertFalse(api.refresh)

    def test_no_movement_over_clear_shop(self):
        api = self.run_shop(0)
        self.assertFalse(api.engine.state.last_error)
        self.assertFalse(api.moves)
        self.assertEqual(len(api.clicks), 2)
        self.assertFalse(api.refresh)

    def test_persistent_overlay_and_emergency_stop(self):
        for stop in (False,True):
            with self.subTest(stop=stop):
                api = self.run_shop(121,stop=stop)
                self.assertEqual(api.moves, [(1530,430)])
                self.assertFalse(api.clicks)
                if stop:
                    self.assertFalse(api.engine.state.last_error)
                else:
                    self.assertIn('持续被游戏指针遮挡', api.engine.state.last_error)


if __name__ == '__main__':
    unittest.main()
