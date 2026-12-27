"""Regression of the two west alternatives, using the JPN hall and SaCQ seed."""
import os
from pathlib import Path
import unittest

from field import Field, in_retention_box, length, project, sub
from player.pin_motion import pixel
from field_slide import Slide, Support, cut_widths
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources, union
from shrine import Tape
from .check_first_hall import prefix_counts
from .first_hall import CUTS, DPAD, END, KEY, RUNS, SEEDS, forecast, start
from .pin_chest import schedule
from .pin_hall import tail_widths


class WestBoundaries(unittest.TestCase):
    """Local regression values from west_draws, not measured player truth."""

    def test_retirement_before_last_attempt(self):
        enemy = (-28539, 12288, -57156)
        self.assertFalse(in_retention_box(enemy, (-8383, 9420, -159573)))
        self.assertTrue(in_retention_box(enemy, (-8600, 9420, -159545)))

    def test_same_pixel_opposite_segment_decision(self):
        home = (-32768, 12288, -126976)
        target = (-28672, 12288, -57344)
        outside = (-8163, 9420, -159606)
        inside = (-8188, 9420, -159604)
        for point in (outside, inside):
            self.assertEqual(tuple(pixel(v, 4096) for v in point[::2]), (-1, -38))
        self.assertEqual(length(sub(outside, home)), 40968)
        self.assertEqual(length(sub(inside, home)), 40951)
        self.assertIsNone(project(outside, home, target))
        self.assertEqual(project(inside, home, target), target)


class ChestTiming(unittest.TestCase):
    def test_native_spacing_replaces_samples(self):
        peaks = [4420, 4422, 4424, 4426, 4428, 4430, 4432, 4434, 4437, 4439,
                 4442, 4444, 4447, 4449, 4451, 4453, 4455, 4457, 4459, 4461]
        for phase in (0, 1):
            for delay in (0, 1):
                slots = schedule(peaks, phase, delay)
                steps = [s for s in slots.values() if s is not None]
                self.assertEqual(len(steps), 19)
                self.assertEqual(sum(t for t, _ in steps), 41)
                self.assertEqual(steps.count((3, 50)), 3)
                self.assertEqual(len(slots)-len(steps), 1+phase)
                clock = 0
                opportunities = 0
                for f in range(2150, 2250):
                    value = slots.get(f, (2, 33))
                    if value is not None:
                        clock += value[1]
                        opportunities += clock >= 1000
                    if clock >= 3000:
                        break
                self.assertEqual((f, opportunities), (2240+phase, 60))


@unittest.skipUnless(os.getenv('DQ9_ROM'), 'requires the JPN ROM')
class HallLink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rom = Path(os.environ['DQ9_ROM'])
        assets = Assets(rom)
        cls.model = Slide(Tape(SEEDS[RUNS[KEY]], 22000), *resources(rom, [7402])[7402],
                          load_behaviours(rom), motion=Motion(assets))
        entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
        walk = start(cls.model, entry)
        cls.ticks = []
        for f in range(CUTS[0], END+1):
            pad = DPAD[sum(c <= f for c in CUTS)-1]
            cls.ticks.append(walk.step(cls.model, f, assets.dpad[pad], 0, None, None, 0))
        cls.links = [dict(A=a, Z=a+d+32) for a in (15475, 16129) for d in (5, 23)]
        cls.entries = {link['Z'] for link in cls.links}

    def test_joint_species(self):
        # Reviewed first visible samples only. Position matching is separately
        # checked against the video by check_first_hall.
        tracks = [[(f, None)] for f in (1992, 2082, 2172)]
        trials = forecast(self.model, self.ticks, self.entries)
        result = prefix_counts(dict(links=self.links*2, trials=trials), tracks)
        self.assertEqual({r['Z']: r['counts'] for r in result}, {
            15512: [61, 0, 0, 0], 15530: [61, 0, 0, 0],
            16166: [61, 31, 23, 3], 16184: [61, 0, 0, 0]})

    def test_local_projection(self):
        mask = union(1 << z for z in self.entries)
        first, second = self.ticks[:90], self.ticks[90:180]
        rows, _ = self.model.join({Field(clock=66): Support(mask)}, first, first[-1].xyz, ())
        ends, _ = self.model.join(rows, second, second[-1].xyz, ())
        expected = {}
        for (_, width), bits in cut_widths(ends).items():
            expected[width] = expected.get(width, 0) | bits
        self.assertTrue(expected)
        self.assertEqual(tail_widths(ends), expected)
