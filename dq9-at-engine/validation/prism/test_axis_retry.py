from dataclasses import replace
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from field import Field, Pose, Sight, Tick, Unresolved, spawn_ok
from field_slide import Support
from micro_slide import Observation, interpretations
from player.follow_trail import Formation
from player.map_cues import touch
from player.pin_motion import Pose as Leader
from .axis_retry import AxisRetry, arrow_only, without
from .display_clock import schedule
from .pin_passage import ticks
from .micro import FREE
from .party_spots import companions, measured


class AxisTests(unittest.TestCase):
    def setUp(self):
        self.obs = Observation(1, (22,), (-100, -20, 5, 500), (10, 50))
        self.s = self.obs.choices(7)[0]
        self.other = Sight(51, (-5, 20, -2, 12), 3, 2, (3, 8))

    def test_x_withholds_box_and_camera_together_not_deadline(self):
        self.assertEqual(without(self.s, "x"), replace(self.s, relative=FREE[:2] + (5, 500), span=()))
        self.assertEqual(without(self.s, "z"), replace(self.s, relative=(-100, -20) + FREE[2:]))
        self.assertEqual(without(self.s, "xz"), replace(self.s, relative=FREE, span=()))

    def test_two_alternatives_keep_both_parent_edges_not_a_double_omission(self):
        retry = AxisRetry(None, [])
        a, b = Support(0b11), Support(0b110)

        def join(cases):
            ((one, two),) = cases
            self.assertEqual((one.species, one.track, one.first), (22, 1, 7))
            if one == self.s:
                return {}
            self.assertEqual(two, self.other)
            self.assertNotEqual(one.relative, FREE)
            return {0: {Field(): a if one.span else b}}

        rows = retry.retry(7, [self.obs, self.other], {(self.s, self.other)}, join, 128)
        node = rows[0][Field()]
        self.assertEqual(node.bits, 0b111)
        self.assertEqual({edge.parent for edge in node.edges}, {a, b})
        self.assertEqual(retry.log[0]["count"], 3)
        self.assertEqual(len(retry.log[0]["alternatives"]), 4)

    def test_no_rescue_by_dropping_a_sighting_or_faking_a_species(self):
        retry = AxisRetry(None, [], limit=1)
        obs = replace(self.obs, species=(22, 51))
        options = interpretations([[obs]], 7, 16)

        def reject(cases):
            self.assertEqual({case[0].species for case in cases}, {22, 51})
            return {}

        self.assertFalse(retry.retry(7, [obs], options, reject, 16))
        with self.assertRaisesRegex(Unresolved, "east_measurement_budget"):
            retry.retry(8, [obs], options, reject, 16)
        with self.assertRaisesRegex(Unresolved, "observation_budget"):
            AxisRetry(None, []).retry(7, [obs], options, reject, 2)

    def test_connected_stroke_not_independent_blue_object(self):
        image = np.zeros((192, 256, 3), np.uint8)
        cv.line(image, (127, 107), (55, 107), (245, 160, 5), 4)
        cv.circle(image, (199, 61), 10, (245, 160, 5), -1)
        spots = [
            dict(id=i, x=x, y=y, segment=2, bound=[22]) for i, (x, y) in enumerate([(81, 107), (199, 61)])
        ]
        self.assertEqual(arrow_only(image, spots), {(0, 2)})
        self.assertFalse(arrow_only(image, [dict(spots[0], bound=[22, 51])]))
        retry = AxisRetry({7: image}, [])
        cases = retry.measure(7, spots, [self.obs, self.other], {(self.s, self.other)})
        self.assertEqual(cases, {(without(self.s, "xz"), self.other)})
        self.assertEqual(retry.log, [dict(f=7, reason="touch_shaft", tracks=[1])])

    def test_off_centre_ring_is_an_independent_input(self):
        image = np.zeros((192, 256, 3), np.uint8)
        cv.line(image, (136, 84), (60, 84), (245, 160, 5), 4)
        self.assertIsNone(touch(image))
        mask = np.zeros(image.shape[:2], bool)
        self.assertIsNotNone(touch(image, origin=(136, 84), shaft=mask))
        self.assertTrue(mask[84, 100])


class CadenceTests(unittest.TestCase):
    def test_only_sustained_three_picture_runs(self):
        changes = [0.0] * 15
        for i in (1, 4, 7, 10, 12, 14):
            changes[i] = 10
        self.assertEqual(schedule(changes), {1: 0, 2: 3, 3: 3, 4: 0, 5: 3})
        changes[5] = 1.0
        self.assertEqual(schedule(changes), {})

    def test_repeated_image_does_not_become_a_field_update(self):
        model = SimpleNamespace(
            nodes=[dict(xyz=(0, 0, 0))],
            coords=[(0, 0, 0)],
            target_facing=lambda yaw: (0, 0, 4096),
            motion=None,
        )
        entry = dict(raw=(0, 0, 0), facing=0)
        poses = tuple(Leader(0, z, 0, 0, 0, True) for z in (0, 100, 100, 200))
        path = SimpleNamespace(poses=poses, contact=None, start=8)
        seq = ticks(model, path, entry, None, cadence={8: 3, 9: 0, 10: 3})
        self.assertEqual(list(seq), [8, 10])
        self.assertEqual(seq[10].before.xyz, seq[8].xyz)
        self.assertEqual([(t.ticks, t.true_ms, t.effective_ms) for t in seq.values()], [(3, 50, 50)] * 2)


class PartyTests(unittest.TestCase):
    def test_lane_local_party_before_and_after_motion(self):
        entry = dict(raw=(0, 0, 0), facing=0)
        motion = SimpleNamespace(table=[(0, 4096)] * 4096, bearing=lambda x, z: 0)
        line = Formation(entry, 4, motion)
        solo = Formation(entry, 1, motion)
        last = ((0, 0, 0),) * 3
        for i in range(1, 61):
            p = Leader(0, i * 786, 0, 393, 0, True)
            t = Tick(i, (0, 0, p.z), (0, 0, 4096), 0, 1, before=Pose((0, 0, p.z - 786), (0, 0, 4096), 0))
            self.assertIs(solo.attach(t, p), t)
            tick = line.attach(t, p)
            self.assertEqual(tick.before.party, last)
            last = tick.party
        self.assertGreater(last[0][2], last[1][2])
        self.assertGreater(last[1][2], last[2][2])
        self.assertGreater(last[2][2], 0)
        self.assertTrue(spawn_ok(last[2], t, ()))
        self.assertFalse(spawn_ok(last[2], tick, ()))
        self.assertEqual(Formation(entry, 4, motion).positions(), ((0, 0, 0),) * 3)

    def test_companion_requires_sustained_motion_on_every_lane(self):
        def seq(offset):
            return {
                f: SimpleNamespace(xyz=(0, 0, f * 1024), party=((offset, 0, f * 1024),))
                for f in range(0, 18, 3)
            }

        spots = {
            f: [dict(x=160, y=90, id=1, segment=0), dict(x=40, y=32, id=2, segment=0)]
            for f in range(0, 18, 3)
        }
        lane = seq(8192)
        held = companions(spots, {0: lane}, 2)
        self.assertEqual([r["id"] for r in held], [1])
        self.assertEqual(measured(spots, held)[0], spots[0][1:])
        self.assertFalse(companions(spots, {0: lane, 1: seq(-8192)}, 2))
        self.assertFalse(companions(spots, {0: dict.fromkeys(lane, lane[0])}, 2))
        self.assertFalse(companions({0: spots[0]}, {0: lane}, 2))
