"""The separation estimate decides what to read, not which AT is right."""
from types import SimpleNamespace
import unittest

import numpy as np

from field import Field, Monster
from field_slide import Edge, Support
from .auto_passage import parse_args
from .occupancy_edge import anchors, targets
from .requery import refine, verify


class OccupancyEdgeTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((7, 192, 256, 3), np.uint8)
        self.patch = np.random.default_rng(19).integers(0, 256, (19, 19, 3), dtype=np.uint8)
        self.frames[3, 81:100, 31:50] = self.frames[6, 81:100, 3:22] = self.patch
        self.spots = {f: [dict(x=x, y=90, id=4, segment=3, bound=[10])] for f, x in [(3, 40), (6, 12)]}
        self.track = {3: (self.spots[3][0], 'full'), 6: (self.spots[6][0], 'z')}

    def test_no_reference_across_a_gap_or_inside_the_same_edge(self):
        self.assertEqual(list(anchors(self.track, 6, 'x')), [3])
        self.assertEqual(list(anchors(self.track, 12, 'x')), [])
        self.track[3][0]['x'] = 18
        self.assertEqual(list(anchors(self.track, 6, 'x')), [])

    def test_round_trip_rejects_ambiguous_return(self):
        self.assertIsNotNone(verify(self.frames, self.track, 6, 'x', outgoing=True))
        # A second near-copy at +18 px competes on the return trip only.
        self.frames[6, 81:100, 22:40] = self.patch[:, 1:]
        self.assertIsNone(verify(self.frames, self.track, 6, 'x', outgoing=True))

    def test_split_needs_disjoint_answers_in_both_directions(self):
        key = 2, 1, 'x'
        q = dict(f=3, node=19)
        def ask(yes, no):
            return targets([(q, 3, 12)], {key: yes}, {key: no}, {1: self.track}, [{'f':3}, {'f':6}])
        self.assertEqual(ask(3, 12)[key]['separated'], 2)
        self.assertEqual(ask(12, 3)[key]['separated'], 2)
        self.assertFalse(ask(15, 12))  # both explanations remain for every failing AT
        self.assertFalse(ask(0, 15))   # an incompatible measurement cannot distinguish ATs

    def test_evidence_filters_actual_terminal_bits_not_occupancy_majority(self):
        model = SimpleNamespace(nodes=[dict(id=19), dict(id=20)])
        report = dict(cuts=[dict(f=3), dict(f=6)], paths=[dict(start=3, poses=[(0, 0)]*4)],
                      queries=[dict(f=6, questions=[dict(track=1, mode='z')])])
        rows = {0: {}}
        for i, (x, bits) in enumerate([(-6, 1), (-1, 6)]):
            m = Monster(i, i, 1, 0, 1, (x*4096, 0, 0), (0, 0, 4096), tracks=(1,))
            field = Field(actors=(m,))
            root = Support(bits)
            rows[0][field] = Support(bits, (Edge(root, bits),), field)
        def solve(targeted):
            return refine(model, rows, report, self.spots, SimpleNamespace(frames=self.frames),
                          48, targeted=targeted)
        self.assertEqual(solve(False)[0], 7)
        bits, report_out = solve(True)
        self.assertEqual(bits, 1)
        self.assertEqual(report_out['removed'], [1, 2])
        probe, = report_out['probes']
        self.assertEqual(probe['image']['earlier'], 3)
        self.assertEqual(probe['target']['node'], 19)
        self.assertEqual(probe['target']['remaining_by_original_group'],
                         dict(occupied=1, vacant=0, either=0))
        self.frames[3] = 0
        self.assertEqual(solve(True)[0], 7)  # same split, no independent pixels

    def test_cli_refines_only_hybrid_west_passages_by_default(self):
        inputs = ['rom', 'enc', 'dev', 'video', 'out']
        self.assertTrue(parse_args(inputs).requery)
        self.assertTrue(parse_args(inputs+['--hybrid-edge', '--edge-history']).requery)
        for flags in (['--no-requery'], ['--maps', 'F05'], ['--legacy'], ['--dag-edge'], ['--probe']):
            self.assertFalse(parse_args(inputs+flags).requery)
