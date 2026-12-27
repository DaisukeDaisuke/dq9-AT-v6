"""Regression checks for the real SaCQ passage and its counterfactual commands."""
import os
from pathlib import Path
import unittest

from field import Model, Unresolved
from field_slide import Slide
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources
from shrine import Tape
from .hall_fade import level, paths, summarize
from .hall_metal import KEY, RUNS, SEEDS, bound, commands, common_clocks, compare


class Fade(unittest.TestCase):
    def test_recorded_levels(self):
        levels = [3, 5, 8, 10, 13, 16]
        self.assertEqual(paths(levels, (33, 50)), [(33, 33, 50, 33, 50, 50)])
        self.assertEqual(level(249), 16)  # the control gate can still be closed
        self.assertEqual(summarize(paths(levels, (33, 50)))['clocks'], [216])
        self.assertEqual(summarize(paths(levels))['counts'], [61, 62])
        hidden = paths(levels, (33, 50), missing=True)
        self.assertEqual(summarize(hidden)['clocks'], [232, 249])
        self.assertEqual(paths([5, 4, 6, 5, 8, 10, 13, 16]), [])


@unittest.skipUnless(os.getenv('DQ9_ROM'), 'requires the JPN ROM')
class Hall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rom = Path(os.environ['DQ9_ROM'])
        assets = Assets(rom)
        cls.entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
        args = (Tape(SEEDS[RUNS[KEY]], 16500), *resources(rom, [7402])[7402], load_behaviours(rom))
        cls.model = Slide(*args, motion=Motion(assets))
        cls.verifier = Model(*args, motion=Motion(assets))

    def test_joint_deadlines(self):
        linked = {16185, 4022}
        achieved = {}
        for name in ('continuous', 'gap', 'skip30'):
            ts = commands(self.model, self.entry, name)
            rows = compare(self.model, self.verifier, ts, linked | {16186})
            self.assertEqual(len(rows), 61*3)
            achieved[name] = set(common_clocks(rows, linked))
            for row in rows:
                if row['Z'] == 16186:
                    continue
                birth, = row['births']
                self.assertEqual((birth['node'], birth['f']), (10, row['deadline']))
                self.assertEqual(row['hit'], tuple(row['clock']) in achieved[name])
                self.assertEqual(row['hit'], birth['B'] == row['Z']+66)
        self.assertFalse(achieved['continuous'] & achieved['gap'])
        self.assertEqual(len(achieved['continuous'] | achieved['gap']), 61)
        self.assertEqual(achieved['skip30'], achieved['continuous'] | {(0, 9)})
        maximum = bound(self.model, 16185, ts)['max_clock_count']
        self.assertEqual(maximum, 610)
        self.assertEqual(sum(hi-lo+1 for lo, hi in achieved['skip30']), maximum)
        # 4022 alone has closely spaced metal reads; do not reuse the proof.
        with self.assertRaises(Unresolved):
            bound(self.model, 4022, ts)

    def test_matched_phase_controls(self):
        ts = commands(self.model, self.entry, 'continuous')
        rows = compare(self.model, self.verifier, ts, [16185, 16186])
        for c in (99, 264, 330):
            def trial(z, clock):
                return next(r for r in rows if r['Z'] == z and r['clock'][0] <= clock <= r['clock'][1])
            a, b = trial(16185, c+17), trial(16186, c)
            self.assertTrue(a['hit'] and b['hit'])
            self.assertEqual(a['births'], b['births'])
            self.assertFalse(trial(16185, c)['hit'])
