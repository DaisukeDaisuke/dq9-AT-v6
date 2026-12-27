"""Arithmetic boundaries and a short observed Qi6 F06 entry, not truth data."""
import os
from pathlib import Path
import unittest

from player.map_cues import Cue
from player.pin_motion import PI, Pose, advance, angle_delta, infer, interval, pixel
from rom.rom_assets import Assets


class Projection(unittest.TestCase):
    def test_closed_inverse(self):
        for scale in (2048, 4096, 8192, 9830):
            for p in range(-160, 161):
                a, b = interval(p, scale)
                self.assertEqual([pixel(x, scale) for x in (a-1, a, b, b+1)], [p-1, p, p, p+1])
        self.assertEqual(interval(0, 4096), (-4095, 4095))
        self.assertEqual(interval(-1, 4096), (-8191, -4096))

    def test_signed_turn(self):
        self.assertEqual(angle_delta(0, PI), PI)
        self.assertEqual(angle_delta(PI, 0), -PI)
        self.assertEqual(angle_delta(2*PI-1, 1), 2)
        self.assertEqual(angle_delta(1, 2*PI-1), -2)


@unittest.skipUnless(os.getenv('DQ9_ROM'), 'requires the JPN ROM')
class Entry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = Assets(Path(os.environ['DQ9_ROM']))
        cls.entry, = (e for e in cls.assets.entries['F06'] if e['source'] == 'F05')

    def test_latched_command_and_old_speed(self):
        state = Pose.entrance(self.entry)
        positions = []
        for _ in range(5):
            state = advance(state, self.assets.dpad[4], self.assets.sincos)
            positions.append((state.x, state.z))
        self.assertEqual(positions, [(123248, 263372), (123248, 263372), (123135, 263259),
                                     (122909, 263033), (122570, 262694)])

    def test_pre_touch_crossing(self):
        # Pin and touch measurements from the real 30 Hz Qi6 cut, f730..742.
        pins = [(30, 64)]*4+[(29, 64)]+[(29, 63)]*5+[(29, 62)]*3
        rays = [None]*5+[13697, 14209, 14154, 14389, 14510, 14566, 14578, 14584]
        cues = [Cue(i, p, None, a) for i, (p, a) in enumerate(zip(pins, rays, strict=True), 730)]
        paths, _ = infer(cues, self.entry, 4096, self.assets, biases=(0,), width=48, beam=48)
        up_left = next(p for p in paths if p.start == 730 and p.commands[0] == self.assets.dpad[4])
        touch_only = next(p for p in paths if p.start == 735)
        self.assertLess(up_left.score, touch_only.score)
        self.assertEqual(pixel(up_left.poses[5].x, 4096), 29)
        with self.assertRaises(ValueError):
            infer(cues[:2]+cues[3:], self.entry, 4096, self.assets, biases=(0,))
