"""Small path counterexamples for the retrospective experiment. No ROM."""
from collections import defaultdict
import unittest

import numpy as np

from field import Field, Unresolved
from field_slide import Edge, Support
from foot_domain import intersect
from .requery import occupancy, sweep, verify
from .requery_scale import benchmark


def branch(parent, field, width=0):
    left = Support(parent.bits, (Edge(parent, parent.bits),), field)
    return Edge(left, parent.bits << width, width)


class RequeryTests(unittest.TestCase):
    def test_merged_paths_keep_the_terminal_label_for_each_width(self):
        entry = Support(1 << 5)
        p = Support(entry.bits, (branch(entry, Field()),))
        shared = Support(p.bits, (branch(p, Field(clock=1)),))
        a, b = branch(shared, Field(clock=2), 2), branch(shared, Field(clock=3), 4)
        root = Support(a.mask | b.mask, (a, b))
        rows = {0: {Field(clock=4): root}}
        seen = defaultdict(int)

        def collect(level, lane, state, bits, domain):
            seen[level, state.clock] |= bits
            return domain

        bits, _ = sweep(rows, 3, collect)
        self.assertEqual(bits, (1<<7) | (1<<9))
        self.assertEqual(seen, {(1, 1): bits, (2, 2): 1<<7, (2, 3): 1<<9, (3, 4): bits})
        self.assertEqual(benchmark(rows, 3)['checked'], 6)
        with self.assertRaisesRegex(Unresolved, 'requery_budget'):
            sweep(rows, 3, collect, budget=1)

    def test_joint_conditions_are_not_independent_occupancy_masks(self):
        # One AT, two paths. Either cut can have clock 1 but not both.
        p = Support(1<<10)
        chains = [Support(p.bits, (branch(p, Field(clock=k)),)) for k in (1, 2)]
        edges = tuple(branch(chain, Field(clock=2-i)) for i, chain in enumerate(chains))
        rows = {0: {Field(): Support(p.bits, edges)}}

        def require(cuts):
            def keep(level, lane, state, bits, domain):
                if level not in cuts or state.clock == 1:
                    return domain
            return sweep(rows, 3, keep)[0]

        self.assertEqual(require({1}) & require({2}), p.bits)
        self.assertEqual(require({1, 2}), 0)
        self.assertEqual(rows[0][Field()].bits, p.bits)

    def test_span_from_later_view_is_preserved_in_retroactive_test(self):
        p = Support(1<<3)
        low = intersect((), 1, 0, (130, 132))
        high = intersect((), 1, 0, (134, 136))
        shared = Support(p.bits, (branch(p, Field()),))
        rows = {0: {Field(scales=low): shared, Field(scales=high): shared}}

        def keep(level, lane, state, bits, domain):
            return domain if level == 2 else intersect(domain, 1, 0, (134, 135))
        self.assertEqual(sweep(rows, 2, keep, camera=True)[0], p.bits)
        del rows[0][Field(scales=high)]
        self.assertEqual(sweep(rows, 2, keep, camera=True)[0], 0)

    def test_two_historical_spans_must_share_one_projection(self):
        p = Support(1 << 4)
        mid = Support(p.bits, (branch(p, Field()),))
        rows = {0: {Field(): Support(p.bits, (branch(mid, Field()),))}}

        def keep(level, lane, state, bits, domain):
            spans = {1: (130, 132), 2: (134, 136)}
            return intersect(domain, 1, 0, spans[level]) if level in spans else domain
        self.assertEqual(sweep(rows, 3, keep, camera=True)[0], 0)

    def test_exponential_edge_paths_share_a_quadratic_number_of_keys(self):
        # 2**40 width sequences, but at a fixed depth only the tail sum
        # distinguishes visits to the same physical predecessor.
        node = Support(1)
        for _ in range(40):
            choice = Support(node.bits, (Edge(node, node.bits),), Field())
            node = Support(node.bits | (node.bits<<1),
                           (Edge(choice, choice.bits), Edge(choice, choice.bits<<1, 1)))
        rows = {0: {Field(): node}}
        bits, stats = sweep(rows, 41, lambda *args: ())
        self.assertEqual(bits, (1<<41)-1)
        self.assertLessEqual(stats['keys'], 2*41**2)

    def test_either_is_not_forced_or_a_third_outcome(self):
        masks = {frozenset(): 0b011, frozenset([17]): 0b110}
        node, yes, no = next(occupancy(masks, 0b111))
        self.assertEqual((node, yes & ~no, no & ~yes, yes & no), (17, 4, 1, 2))

    def test_later_patch_must_be_clear_on_the_requested_axis_and_continuous(self):
        frames = np.zeros((16, 192, 256, 3), np.uint8)
        patch = np.random.default_rng(2).integers(0, 256, (19, 19, 3), dtype=np.uint8)
        frames[0, 21:40, :19] = frames[6, 21:40, 40:59] = patch
        track = {0: (dict(x=9, y=30), 'z'), 3: (dict(x=29, y=30), 'coarse'),
                 6: (dict(x=49, y=30), 'x')}
        self.assertEqual(verify(frames, track, 0, 'x')['later'], 6)
        self.assertIsNone(verify(frames, track, 0, 'z'))
        del track[3]
        self.assertIsNone(verify(frames, track, 0, 'x'))
