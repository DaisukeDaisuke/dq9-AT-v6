import unittest
from dataclasses import replace
from types import SimpleNamespace

from field import Field, Model, Unresolved
from field_slide import Slide, Support, feedback
from shrine import Tape, numbers
from tests.test_field import GROUP12, M, NODES, NORTH, P, Q, RULES, S, WEST, bits, sight, step
from tests.test_field_slide import expand
from .hall_tracks import Foot, fits, fragments, node_support, predictions, solve


def hit(x, label=None):
    return dict(foot=(x, 110), species=label)


class HallTrackTests(unittest.TestCase):
    def test_backfill_geometry_until_label_and_keep_two_identical_bodies(self):
        samples = {f: [hit(60+f, 56 if f else None), hit(180-f, 56)] for f in (0, 3, 6, 9)}
        events = fragments(samples)
        self.assertEqual([[(p.track, p.label) for p in feet] for feet in events.values()], [
            [(1, 0), (2, 0)], [(1, 0), (2, 0)], [(1, 0), (2, 56)], [(1, 56), (2, 0)]])
        self.assertFalse(fragments({0: [hit(20, 56)], 3: [hit(21, 56)], 12: [hit(22, 56)]}))

    def test_crossings_break_continuity_and_conflicting_templates_withhold_label(self):
        self.assertFalse(fragments({0: [hit(80, 56), hit(90, 56)], 3: [hit(86, 56)], 6: [hit(85, 56)]}))
        mixed = fragments({0: [hit(20, 56)], 3: [hit(21, 1)], 6: [hit(22, 56)]})
        self.assertEqual([feet[0].label for feet in mixed.values()], [0, 0, 0])

    def test_fixed_horizon_arguments(self):
        from .auto_passage import parse_args
        from contextlib import redirect_stderr
        from io import StringIO
        args = ['rom', 'enc', 'dir', 'video', 'out', '--hall-bank', 'bank']
        self.assertIsNone(parse_args(args).hall_horizon)
        self.assertEqual(parse_args(args+['--hall-horizon', '150']).hall_horizon, 150)
        self.assertEqual(parse_args(args+['--hall-horizon', '450']).hall_horizon, 450)
        for n in (-3, 0, 4, 451):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args+['--hall-horizon', str(n)])

    def test_one_camera_per_frame_and_physical_positions_not_held_nodes(self):
        def actor(track, z):
            return SimpleNamespace(pos=(0, 0, z*Q), tracks=(track,))
        state = Field(actors=(actor(1, 6), actor(2, -6)))
        feet = [Foot(1, (218, 110)), Foot(2, (38, 110))]
        self.assertTrue(fits(state, (0, 0, 0), feet))
        self.assertFalse(fits(state, (0, 0, 0), [feet[0], Foot(2, (218, 110))]))
        self.assertFalse(fits(Field(actors=(actor(1, 0),)), (0, 0, 0), feet[:1]))

    def setUp(self):
        tape = Tape(1, 256)
        self.slide = Slide(tape, NODES, [GROUP12], RULES)
        self.ref = Model(tape, NODES, [GROUP12], RULES)
        self.bits = bits(*range(1, 40))
        self.root = {Field(): Support(self.bits)}
        self.steps = [step(i, WEST if i <= 20 else NORTH, pickup=(0, 2) if i == 21 else (0,))
                      for i in range(1, 41)]

    def test_delayed_read_after_another_birth_and_reconverging_offsets(self):
        # Bind S without a species at birth, then let M and the sweep draw.
        early, _ = self.slide.join(self.root, self.steps[:20], P, [sight(0, S, 1, 1)])
        self.assertTrue(early)
        self.assertTrue(all(not f.actors[0].seen for f in early))
        later, _ = self.slide.join(early, self.steps[20:], P, [sight(56, M, 2)])
        prior = predictions(self.slide, {0: later}, 1)
        self.assertGreater(len(prior), 1)
        for sp in prior:
            end, _ = self.slide.join(later, [], P, [sight(sp, S)])
            ref, back = self.ref.join({Field(): self.bits}, self.steps, P, [sight(sp, S), sight(56, M, 2)])
            self.assertEqual(expand(end), ref)
            self.assertEqual(feedback(end, entry=True), {None: back[Field()]})
            self.assertEqual(node_support(self.slide, {0: end})[1],
                             [dict(birth_id=16, held_id=16, count=prior[sp])])
            again, _ = self.slide.join(end, [], P, [sight(0, S)])
            self.assertEqual(expand(again), ref)  # geometry never erases a known label
            self.assertFalse(self.slide.join(again, [], P, [sight(56 if sp != 56 else 1, S)])[0])
            self.assertFalse(self.slide.join(again, [], P, [sight(0, M)])[0])

    def test_reacquisition_is_not_a_birth_and_simultaneous_feet_are_distinct(self):
        one, _ = self.slide.join(self.root, self.steps[:20], P, [sight(0, S, 1, 1)])
        again, _ = self.slide.join(one, [], P, [sight(0, S, 2, 1)])
        self.assertTrue(again)
        self.assertTrue(all(len(state.actors) == 1 for state in again))
        self.assertFalse(self.slide.join(one, [], P, [sight(0, S, 1, 1), sight(0, S, 2, 1)])[0])
        both, _ = self.slide.join(one, self.steps[20:], P, [sight(0, S, 1), sight(0, M, 2)])
        labels = [sight(56, S, 1), sight(56, M, 2)]
        end, _ = self.slide.join(both, [], P, labels)
        self.assertTrue(end)
        expected, _ = self.ref.join({Field(): self.bits}, self.steps, P, labels)
        self.assertEqual(expand(end), expected)

    def test_same_species_after_seven_seconds_keeps_first_read_and_advances_silent_tail(self):
        from .route_chain import compare_tracks
        import numpy as np
        # The first enemy binds at S. Only M fits the second, much closer
        # sighting. Both must have been drawn as 56 on a single history.
        ticks = {i: replace(step(i, WEST if i <= 20 else NORTH), pts=i,
                            generate=i <= 26 or 227 <= i <= 240, move=i <= 26 or 227 <= i <= 240,
                            pickup=(2,) if i == 249 else (0,)) for i in range(1, 250)}
        samples = {f: [hit(36, 56)] for f in (20, 23, 26)}
        samples.update({f: [hit(94, 56)] for f in (240, 243, 246)})
        def run():
            info = {}
            compare_tracks(info, self.slide, {0: self.root}, {0: ticks}, samples, {26: []},
                           0, 0, np.empty((250, 0, 0)), 0, 249)
            return info
        info = run()
        tr = info['tracked']
        self.assertEqual(tr['status'], 'SUPPORTED')
        self.assertEqual([c['f'] for c in tr['cuts']], [20, 23, 26, 240, 243, 246, 249])
        self.assertEqual(tr['cuts'][-1]['tracks'], [])
        self.assertLess(tr['cuts'][-2]['count'], tr['cuts'][-2]['before_label'])
        expected = (self.bits << 5) & self.slide.species[12, 56] & (self.slide.species[12, 56] << 3)
        self.assertEqual(tr['current'], list(numbers(expected << 2)))

        self.assertNotIn('label_probe', info)
        # The diagnostic must preserve the strict failure, all positions,
        # and the second label, even though the species was withheld once.
        samples.update({f: [hit(36, 99)] for f in (20, 23, 26)})
        info = run()
        self.assertEqual(info['tracked']['status'], 'CONTRADICTION')
        self.assertNotIn('current', info['tracked'])
        self.assertEqual(info['tracked']['failed_at'], 26)
        probe = info['label_probe']
        self.assertTrue(probe['conditional'])
        self.assertEqual((probe['withheld_at'], probe['track'], probe['observed']), (26, 1, 99))
        self.assertEqual([c['tracks'] for c in probe['cuts']], [[1]]*3 + [[2]]*3 + [[]])
        self.assertEqual(probe['cuts'][-2]['labels'][0]['observed'], 56)
        self.assertEqual(probe['current'], list(numbers(((self.bits << 5) & self.slide.species[12, 56]) << 2)))

        samples.update({f: [hit(94, 99)] for f in (240, 243, 246)})
        failed = run()['label_probe']
        self.assertEqual((failed['status'], failed['failed_at']), ('CONTRADICTION', 246))
        self.assertNotIn('current', failed)

    def test_dense_short_fragment_is_independent_of_sparse_result(self):
        import numpy as np
        from .route_chain import compare_tracks, dense_samples
        frames = np.zeros((29, 1, 512), dtype=np.uint8)
        frames[:, 0, 256] = np.arange(len(frames))
        def locate(image, allowed):
            self.assertIn(image[0, 0], (20, 21, 23, 24, 26, 27))
            return [hit(36, 56)] if image[0, 0] <= 21 else []
        sparse = {f: [hit(36, 56)] if f == 22 else [] for f in (19, 22, 25, 28)}
        dense = dense_samples(frames, sparse, SimpleNamespace(locate=locate), {56})
        self.assertEqual(fragments(sparse), {})
        ticks = {i: replace(step(i), pts=i) for i in range(1, 29)}
        info = {}
        compare_tracks(info, self.slide, {0: self.root}, {0: ticks}, sparse, {}, 0, 0,
                       frames, 19, 28, dense=dense)
        self.assertEqual(info['tracked']['status'], 'UNRESOLVED')
        self.assertEqual(info['dense']['fragments'][1]['confirmed'], 22)
        self.assertEqual(info['dense']['current'], list(numbers((self.bits << 2) & self.slide.species[12, 56])))

    def test_same_endpoint_and_no_prediction_as_evidence(self):
        ticks = {i: replace(step(i), pts=i) for i in range(1, 27)}
        samples = {f: [hit(36, 56)] for f in (20, 23, 26)}
        def run(end):
            return solve(self.slide, {0: self.root}, {0: ticks}, samples, {end}, 0, lambda rows: {})
        with self.assertRaisesRegex(Unresolved, 'no_confirmed'):
            run(23)
        report = run(26)
        self.assertEqual(report['status'], 'SUPPORTED')
        last = report['cuts'][-1]
        self.assertEqual(report['fragments'][1], dict(first=20, confirmed=26, last=26))
        self.assertGreater(last['before_label'], report['count'])
        self.assertEqual(last['labels'][0]['predicted'][56], report['count'])
        self.assertEqual(report['current'], list(numbers((self.bits << 2) & self.slide.species[12, 56])))
        self.assertEqual(last['nodes'][1][0]['birth_id'], 16)
        samples[26] = [hit(36, 99)]
        disputed = run(26)
        self.assertEqual(disputed['count'], last['before_label'])
        self.assertEqual(disputed['cuts'][-1]['unlabelled'][1], last['labels'][0]['predicted'])
        samples.update({f: [hit(36)] for f in (20, 23, 26)})
        self.assertEqual(run(26), disputed)
        samples.update({f: [hit(36, 99)] for f in (20, 23, 26)})
        self.assertEqual(run(26)['failed_stage'], 'label')
