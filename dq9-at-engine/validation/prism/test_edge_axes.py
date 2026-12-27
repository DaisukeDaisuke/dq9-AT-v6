"""Image-only edge selection and the handoff to the existing history DAG."""
from dataclasses import replace
import unittest

import numpy as np

from field import Field
from field_slide import Slide, Support, feedback
from micro_slide import interpretations
from shrine import Tape
from tests.test_field import GROUP12, NODES, P, RULES, WEST, step
from .dag_edge import bind_forecast, query, regions
from .edge_axes import EdgeAxes, tracked_axis
from .micro import observations
from .seeded_passage import update


class EdgeAxisTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((21, 192, 256, 3), np.uint8)
        self.patch = np.random.default_rng(10).integers(0, 256, (19, 19, 3), dtype=np.uint8)
        self.spot = dict(id=1, segment=3, x=45, y=182, bound=[56])
        self.earlier = dict(self.spot, x=48, y=181)
        self.axes = EdgeAxes(self.frames, {3: [self.earlier]})

    def put(self, f, x, y):
        self.frames[f, y-9:y+10, x-9:x+10] = self.patch

    def select(self):
        o, = observations(dict(f=6, spots=[self.spot]), {}, 48, 'all')
        coarse, _ = regions(o, self.spot['x'], self.spot['y'])
        return (o, coarse, *self.axes.select(6, self.spot, o, coarse))

    def test_bottom_keeps_both_horizontal_constraints_not_depth(self):
        self.put(6, 45, 182)
        self.put(3, 49, 166)
        o, coarse, actual, mode, info = self.select()
        self.assertEqual((mode, info['match']), ('x', [49, 166]))
        self.assertEqual(actual, replace(o, relative=o.relative[:2]+coarse.relative[2:]))
        self.assertTrue(actual.span)
        self.frames[7:] = 255  # later frames cannot make a patch more credible
        self.assertEqual(self.select()[2:], (actual, mode, info))
        self.earlier['x'] = 61  # colour peak jumped to a different part
        self.assertEqual(self.select()[2:4], (coarse, 'coarse'))

    def test_left_edge_keeps_depth_and_can_reacquire_x_on_entry(self):
        self.spot.update(x=15, y=100)
        self.earlier.update(x=16, y=95)
        self.put(6, 15, 100)
        self.put(3, 10, 96)
        o, coarse, actual, mode, _ = self.select()
        self.assertEqual(mode, 'z')
        self.assertEqual(actual, replace(o, relative=coarse.relative[:2]+o.relative[2:], span=()))
        self.earlier['x'] = 11
        self.assertEqual(self.select()[2:4], (o, 'full'))
        self.assertTrue(tracked_axis(240, 244, 245, 255))
        self.assertFalse(tracked_axis(240, 244, 238, 255))
        self.assertFalse(tracked_axis(22, 14, 14, 255))

    def test_peak_rebounding_after_an_outward_jump_is_not_entry(self):
        self.spot.update(segment=0, x=17, y=164)
        self.earlier.update(segment=0, x=9, y=158)
        self.put(6, 17, 164)
        self.put(3, 11, 157)
        self.assertEqual(self.select()[3], 'full')
        self.axes.spots[0] = [dict(self.earlier, x=28)]
        self.assertEqual(self.select()[3], 'z')
        self.assertFalse(tracked_axis(240, 246, 245, 255, 227))

    def test_uncut_axis_survives_without_history_but_not_a_disjoint_match(self):
        self.spot.update(x=90, y=182)
        self.earlier.update(x=91, y=172)
        self.assertEqual(self.select()[3], 'x')
        self.put(6, 90, 182)
        self.put(3, 68, 174)
        _, _, actual, mode, info = self.select()
        self.assertEqual((mode, info['reason']), ('coarse', 'matched'))
        self.assertFalse(actual.span)
        self.axes.spots.clear()
        self.assertEqual(self.select()[3], 'x')

    def test_flat_duplicate_clipped_and_disconnected_patches_abstain(self):
        self.assertEqual(self.select()[-1]['reason'], 'flat')
        self.put(6, 45, 182)
        for x in (49, 73):
            self.put(3, x, 166)
        _, coarse, actual, mode, info = self.select()
        self.assertEqual((actual, mode, info['reason']), (coarse, 'coarse', 'weak_or_ambiguous'))
        self.spot['x'] = 8
        self.assertEqual(self.select()[-1]['reason'], 'cut_patch')
        self.earlier['segment'] = 0
        self.assertEqual(self.select()[-1]['reason'], 'no_previous')
        self.earlier.update(segment=3, id=2)
        self.assertEqual(self.select()[-1]['reason'], 'no_previous')

    def test_central_measurements_bypass_edge_policy_even_with_a_forecast(self):
        model = Slide(Tape(1, 256), NODES, [GROUP12], RULES)
        spot = dict(self.spot, x=60, y=35, segment=6)
        obs = observations(dict(f=6, spots=[spot]), {}, 48, 'all')
        seq = [replace(step(i, WEST), pts=i) for i in range(1, 7)]
        root = {Field(): Support((1<<64)-1)}
        result, _, plan, _ = query(model, {0: root}, {0: seq}, 0, 6, obs, [spot], axes=object())
        self.assertEqual(result, obs)
        self.assertEqual(plan['questions'][0]['mode'], 'full')
        spot['segment'] = 3
        self.assertEqual(query(model, {0: root}, {0: seq}, 0, 6, obs, [spot], axes=object()),
                         (obs, {}, None, None))

    def test_single_site_still_uses_image_axes_and_feedback(self):
        model = Slide(Tape(1, 256), NODES, [GROUP12], RULES)
        seq = [replace(step(i, WEST), pts=i) for i in range(1, 21)]
        root = {Field(): Support((1<<64)-1)}
        parents = update(model, root, seq[:-1], [()])
        self.spot.update(x=45, y=10, segment=17)
        self.earlier.update(x=46, y=12, segment=17)
        self.axes.spots = {17: [self.earlier]}
        self.put(20, 45, 10)
        self.put(17, 46, 12)
        obs = observations(dict(f=20, spots=[self.spot]), {}, 48, 'all')
        ticks = seq[-1:]
        chosen, _, plan, forecast = query(model, {0: parents}, {0: ticks}, 19, 20, obs,
                                          [self.spot], axes=self.axes)
        report, = plan['questions']
        self.assertEqual((len(report['sites']), report['mode']), (1, 'x'))
        self.assertEqual(chosen[0].span, obs[0].span)
        opts = interpretations([chosen], 20, 100)
        bound = bind_forecast(model, forecast[0], P, opts)
        self.assertTrue(bound)
        self.assertEqual(feedback(bound), feedback(update(model, parents, ticks, opts)))
