"""Offline tests. Replay with python test_coin_passive.py --video 原录像.mp4 复测.csv"""
import unittest
from unittest.mock import Mock, patch

import numpy as np

import coin_passive
from test_coin_vision import builtins


class PassiveCoins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = builtins()

    def setUp(self):
        self.floor = np.full((127,586,3),(202,185,171),np.uint8)
        self.flare = self.floor.copy()
        self.flare[42:88,32:80] = (255,246,187)
        self.dark = self.floor.copy()
        self.dark[45:85,32:75] = 14
        self.coin = self.floor.copy()
        self.coin[38:94,28:84] = self.templates[-1].rgb

    def scan(self, frames, **kwargs):
        self.grab = Mock(side_effect=frames)
        self.wait = Mock(return_value=False)
        return coin_passive.scan(self.grab,self.templates,.70,self.wait,**kwargs)

    def test_clear_floor_two_frames_only(self):
        r = self.scan([self.floor]*2)
        self.assertEqual(r.empty, frozenset(range(5)))
        self.assertFalse(r.uncertain or r.points)
        self.wait.assert_called_once_with(.08)

    def test_steady_visible_coin_returns_immediately(self):
        r = self.scan([self.coin]*2)
        self.assertEqual(len(r.points),1)
        self.assertEqual(r.empty, frozenset(range(1,5)))
        self.assertFalse(r.uncertain)
        self.wait.assert_called_once_with(.08)

    def test_look_again_after_two_flashes_or_dark_cover(self):
        for image in (self.flare,self.dark):
            with self.subTest(pixel=image[55,55].tolist()):
                r = self.scan([image,image,self.coin,self.coin],selected=0)
                self.assertEqual(len(r.points),1)
                self.assertEqual(self.grab.call_count,4)
                self.assertNotIn(0,r.empty)

    def test_permanent_cover_cannot_credit_selected_slot(self):
        for image in (self.flare,self.dark):
            r = self.scan([image]*8,selected=0)
            self.assertIn(0,r.uncertain)
            self.assertNotIn(0,r.empty)
            self.assertFalse(r.points)
            self.assertLessEqual(self.grab.call_count,3)

    def test_skip_extra_samples_after_manual_probe_or_unrelated_cover(self):
        for kwargs in (dict(recover=False),dict(selected=3)):
            r = self.scan([self.flare]*2,**kwargs)
            self.assertEqual(r.uncertain,{0})
            self.wait.assert_called_once_with(.08)

    def test_no_lingering_candidate_after_glint(self):
        r = self.scan([self.coin,self.flare,self.flare,self.flare])
        self.assertFalse(r.points)
        self.assertIn(0,r.uncertain)

    def test_never_take_a_new_item_from_an_already_clear_cell(self):
        both = self.coin.copy()
        both[38:94,145:201] = self.templates[-1].rgb
        r = self.scan([self.flare,self.flare,both,both])
        self.assertEqual([x*5//586 for x,y,s in r.points],[0])
        self.assertEqual(r.uncertain,{1})

    def test_late_matching_pair_requires_one_strong_read(self):
        weak = [(56,60,.74)]
        with patch('coin_vision.locate',side_effect=[[],[],weak,weak]):
            r = self.scan([self.flare,self.flare,self.coin,self.coin])
        self.assertFalse(r.points)
        self.assertIn(0,r.uncertain)

    def test_scene_change_and_resized_capture_abort(self):
        for next_frame in (np.zeros_like(self.floor), self.floor[:-1]):
            with self.assertRaisesRegex(RuntimeError,'装备栏'):
                self.scan([self.coin,next_frame])

    def test_oscillation_does_not_return_old_coordinates(self):
        with self.assertRaisesRegex(RuntimeError,'不一致'):
            self.scan([self.coin,self.flare]*4)
        self.assertEqual(self.grab.call_count,8)

    def test_stop_interrupts_before_recovery_sample(self):
        capture = Mock(return_value=self.flare)
        with self.assertRaises(InterruptedError):
            coin_passive.scan(capture,self.templates,.70,Mock(side_effect=[False,True]))
        self.assertEqual(capture.call_count,2)


class EconomicRecovery(unittest.TestCase):
    """Drive only the project's in-memory mock window and mock drag backend."""
    def test_two_obscured_samples_then_one_identified_drag_without_opening_slot(self):
        from test_last_coin import LastCoin
        case = LastCoin()
        case.setUp()
        original = case.b.grab
        samples = 0

        def grab(rect):
            nonlocal samples
            rgb = original(rect)
            if rect==(786,542,586,127) and not case.b.moves:
                samples += 1
                if samples<=2:
                    rgb = rgb.copy()
                    rgb[38:94,145:201] = (255,246,187)
            return rgb

        case.b.grab = grab
        self.assertTrue(case.run_drag())
        self.assertEqual(samples,4)
        self.assertEqual([i for i,_ in case.b.moves],[1])
        self.assertFalse(case.b.clicks)
        case.e._fund_guard.coin.assert_called_once()

    def test_obscured_cell_without_evidence_cannot_issue_input_or_credit(self):
        from test_last_coin import LastCoin
        case = LastCoin()
        case.setUp()
        case.b.coins.clear()
        case.b.normal[580:636,931:987] = 14
        self.assertTrue(case.run_drag())
        self.assertFalse(case.b.clicks or case.b.moves)
        case.e._fund_guard.coin.assert_not_called()


def _original(read, templates):
    """Reference for the previous routine-purchase path at a five-frame interval."""
    import coin_vision
    last = coin_vision.locate(read(),templates,.70)
    for _ in range(5):
        now = coin_vision.locate(read(),templates,.70)
        if len(last)==len(now) and all(
                any(np.hypot(x-u,y-v)<586*.032 for u,v,_ in last) for x,y,_ in now):
            return now
        last = now
    raise RuntimeError('旧流程未取得一致结果')


def _samples(video):
    """Take 0, 5, ..., 35 and the separate +4 settlement sample, in one pass."""
    import cv2
    from pathlib import Path
    from test_coin_vision import LABELS
    labels = {i*150:(a.partition('/')[0],'-',a.partition('/')[2] or '-')
              for i,a in enumerate(LABELS)}
    extra = Path(__file__).with_name('coin_holdout.txt').read_text().splitlines()
    labels.update({int(n):(a,g,o) for n,a,g,o in (line.split() for line in extra)})
    cap = cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        if (not cap.isOpened() or int(cap.get(7))!=16195 or round(cap.get(5))!=60
                or (int(cap.get(3)),int(cap.get(4)))!=(1920,1080)):
            raise ValueError('需要原始 1920×1080、60 帧、共 16195 帧的短片。')
        pos = 0
        for start, truth in sorted(labels.items()):
            images = []
            for delta in (0,4,5,10,15,20,25,30,35):
                while pos<=start+delta:
                    if not cap.grab():
                        raise ValueError(f'原片第 {pos} 帧不可用')
                    pos += 1
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'原片第 {pos-1} 帧解码失败')
                images.append(bgr[542:669,786:1372,::-1].copy())
            yield start,truth,images
    finally:
        cap.release()


def report(samples, out):
    import csv
    import coin_decision
    templates = builtins()

    def slots(keys):
        return ''.join(str(i+1) for i in sorted(keys)) or '-'

    def points(hits):
        return slots(x*5//586 for x,_,_ in hits)

    with open(out,'w',newline='',encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow('首帧 金币标注 亮光 遮挡 原候选 原等待毫秒 新候选 确认空格 未确认 新等待毫秒 中止原因 切组判币 切组判空 切组待核'.split())
        for start, truth, images in samples:
            pair = iter(images[:2])
            decisions = coin_decision.scan(lambda:next(pair),templates,.70,lambda _:False)
            sequence = [images[0],*images[2:]]
            stream = iter(sequence)
            reads = 0

            def capture():
                nonlocal reads
                reads += 1
                return next(stream)

            previous = _original(capture,templates)
            old_ms = (reads-1)*80
            stream = iter(sequence)
            reads = 0
            try:
                fresh = coin_passive.scan(capture,templates,.70,lambda _:False)
                states = (points(fresh.points),slots(fresh.empty),slots(fresh.uncertain))
                reason = ''
            except RuntimeError as error:
                states = ('','','')
                reason = str(error)
            writer.writerow([start,*truth,points(previous),old_ms,*states,(reads-1)*80,reason,
                             *(slots(i for i,r in enumerate(decisions) if r.status==s)
                               for s in ('coin','empty','check'))])


if __name__ == '__main__':
    import sys
    if len(sys.argv)==4 and sys.argv[1]=='--video':
        import cv2
        cv2.setNumThreads(1)
        report(_samples(sys.argv[2]),sys.argv[3])
    else:
        unittest.main()
