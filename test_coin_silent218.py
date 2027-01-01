"""Settlement after delayed or lost clicks. No desktop input."""
import unittest

import numpy as np

import coin_probe
import test_catalog


class SilentCheck(unittest.TestCase):
    def setUp(self):
        self.case = test_catalog.CatalogTest()
        self.case.setUp()
        self.b = self.case.b
        self.b.normal[542:669,786:1372] = 65

    def test_five_hidden_with_lost_click_stops_at_first(self):
        self.b.coins=set(range(5))
        self.b.click=lambda x,y:self.b.clicks.append((x,y))
        with self.assertRaisesRegex(RuntimeError,'第 1 格单击无响应'):
            self.case.settle()
        self.assertEqual(len(self.b.clicks),1)
        self.assertEqual(self.b.coins,set(range(5)))
        self.assertFalse(self.b.moves)

    def test_wholly_covered_lost_click_after_confirmed_coin(self):
        self.b.coins={0,1}
        click=self.b.click
        def lose_second(x,y):
            if self.b.state=='normal' and len(self.b.clicks)>=2:
                self.b.clicks.append((x,y))
            else:
                click(x,y)
        self.b.click=lose_second
        with self.assertRaisesRegex(RuntimeError,'第 2 格单击无响应'):
            self.case.settle()
        self.assertEqual(len(self.b.clicks),3)
        self.assertFalse(self.b.moves)

    def test_two_clear_final_observations_can_clear_a_transient_cover(self):
        self.b.coins.clear()
        grab=self.b.grab
        count=0
        def observe(box):
            nonlocal count
            if self.b.clicks:
                count+=1
                if count>=10:
                    self.b.normal[542:669,786:1372]=(202,185,171)
            return grab(box)
        self.b.grab=observe
        self.assertIsNone(self.case.probe().test(0))
        self.assertEqual(count,11)
        self.assertEqual(len(self.b.clicks),1)

    def test_only_one_clear_frame_is_not_enough(self):
        self.b.coins.clear()
        grab=self.b.grab
        count=0
        def observe(box):
            nonlocal count
            if self.b.clicks:
                count+=1
                if count==11:
                    self.b.normal[542:669,786:1372]=(202,185,171)
            return grab(box)
        self.b.grab=observe
        with self.assertRaisesRegex(RuntimeError,'未确认空格'):
            self.case.probe().test(0)
        self.assertEqual(len(self.b.clicks),1)

    def test_silent_gold_glint_or_relief_is_not_floor(self):
        t=test_catalog.builtins()[-1].rgb
        floor=np.full((127,586,3),(202,185,171),np.uint8)
        self.assertIsNotNone(coin_probe._exposed_floor(floor,0))
        for tile in (t, np.full_like(t,(255,246,216)),
                     np.full_like(t,(150,178,204)), np.full_like(t,65)):
            image=floor.copy()
            image[38:94,28:84]=tile
            self.assertIsNone(coin_probe._exposed_floor(image,0))
        image=floor.copy()
        image[45:78:2,38:76:2]-=12
        self.assertIsNone(coin_probe._exposed_floor(image,0))

    def test_ready_gives_the_last_normal_frame(self):
        self.assertTrue(np.array_equal(self.case.probe().ready(),self.b.normal))

    def test_ground_above_a_shifted_item_is_not_empty(self):
        # A vertical crop error can expose the floor but put the actual item
        # just below the sampled rim. Check both colour and neutral texture.
        strip=np.full((127,586,3),(202,185,171),np.uint8)
        strip[63:89,40:72]=(186,155,78)
        self.assertIsNone(coin_probe._exposed_floor(strip,0))
        strip[63:89,40:72]=(188,187,184)
        strip[63:89:2,40:72]=72
        self.assertIsNone(coin_probe._exposed_floor(strip,0))
        strip[:]=(202,185,171)
        strip[70:88,32:50]=(186,155,78)
        self.assertIsNone(coin_probe._exposed_floor(strip,0))


if __name__=='__main__':
    unittest.main()
