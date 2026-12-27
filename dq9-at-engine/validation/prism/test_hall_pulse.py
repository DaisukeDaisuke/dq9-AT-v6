import unittest
from dataclasses import replace

import numpy as np

from field import Field, Monster
from field_slide import Slide, Support
from shrine import Tape
from tests.test_field import GROUP12, NODES, RULES, bits, step
from .hall_pulse import measure
from .hall_tracks import Foot, restrict_births
from .route_chain import compare_tracks


def clip(onset=20, *, abrupt=False, colour=(220, 220, 220), x=36):
    frames = np.full((46, 192, 512, 3), 50, np.uint8)
    for f in range(onset, len(frames)):
        alpha = 1 if abrupt else min(1, (f-onset)*.11)
        frames[f, 96:104, 256+x-4:256+x+4] = 50+(np.array(colour)-50)*alpha
    return frames


def foot(track=1, x=36):
    return Foot(track, (x, 110), xywh=(x-10, 90, 20, 20))


class HallPulseTests(unittest.TestCase):
    def test_partial_ramp_at_first_hit_without_a_species(self):
        frames = clip(colour=(220, 65, 200))[:, :, 256:]
        events = {f: [foot()] for f in (24, 27, 30, 33)}
        ev = measure(frames, 0, events)[1]
        self.assertEqual(ev['status'], 'candidate')
        self.assertEqual(ev['window'], (16, 22))
        self.assertIn('B-G', ev['signals'])
        self.assertLess(ev['window'][1], ev['first'])

    def test_step_edge_and_duplicate_association_abstain(self):
        for x, frames in [(36, clip(abrupt=True)), (8, clip(x=8)), (175, clip())]:
            events = {f: [foot(x=x)] for f in (26, 29, 32, 35)}
            self.assertEqual(measure(frames[:, :, 256:], 0, events)[1]['status'], 'insufficient')
        events = {f: [foot(1), foot(2, 40)] for f in (26, 29, 32, 35)}
        self.assertEqual([r['status'] for r in measure(clip()[:, :, 256:], 0, events).values()],
                         ['shared', 'shared'])

    def test_same_at_different_births_and_joint_track_constraints(self):
        def state(t1, t2):
            return Field(actors=(Monster(1, 2, 12, 2, t1, (0, 0, 0), (0, 0, 1), tracks=(1,)),
                                 Monster(2, 1, 12, 4, t2, (0, 0, 1), (1, 0, 0), tracks=(2,))))
        early, late = state(10, 30), state(20, 40)
        left, right = Support(1 << 11), Support(1 << 11)
        rows = {0: {early: left, late: right}}
        kept, report = restrict_births(rows, {1: (9, 10), 2: (30, 32)})
        self.assertEqual(list(kept[0]), [early])
        self.assertIs(kept[0][early], left)
        self.assertEqual(report['before'], report['after'])
        self.assertEqual(restrict_births(rows, {1: (9, 10), 2: (40, 42)})[0], {})

    def compare(self, frames, end=35):
        model = Slide(Tape(1, 256), NODES, [GROUP12], RULES)
        ticks = {300+i: replace(step(i), pts=300+i) for i in range(1, end+1)}
        roots = {0: {Field(): Support(bits(*range(1, 10)))},
                 1: {Field(clock=500): Support(bits(*range(10, 30)))}}
        samples = {f: [dict(foot=foot().xy, xywh=foot().xywh, species=56)] for f in (26, 29, 32, 35)}
        info = {}
        compare_tracks(info, model, roots, {0: ticks, 1: ticks}, samples, {end: []}, 0, 300, frames, 1, end)
        return info

    def test_pixels_to_original_birth_then_delayed_label_with_decode_offset(self):
        info = self.compare(clip())
        pulse = info['pulse']
        self.assertEqual(pulse['status'], 'SUPPORTED')
        self.assertEqual(pulse['current'], [4, 9])
        self.assertLess(set(pulse['current']), set(info['tracked']['current']))
        check, = pulse['birth_checks']
        self.assertEqual(check['possible'], {1: [310, 320]})
        self.assertEqual(check['matched'], {1: [320]})
        self.assertEqual(pulse['fragments'][1]['confirmed'], 332)
        self.assertEqual(pulse['images_through'], 335)

    def test_no_future_pixels_and_no_fallback_on_contradiction(self):
        # The final three frames complete the 16-frame fit but are not yet available.
        short = self.compare(clip(23), end=32)
        self.assertEqual(short['pulse']['status'], 'NO_EVIDENCE')
        self.assertNotIn('current', short['pulse'])
        self.assertEqual(self.compare(clip(23))['pulse']['status'], 'SUPPORTED')
        conflict = self.compare(clip(5))
        self.assertEqual(conflict['pulse']['failed_stage'], 'birth_window')
        self.assertEqual(conflict['pulse']['status'], 'CONTRADICTION')
        self.assertEqual(conflict['tracked'], self.compare(clip())['tracked'])
