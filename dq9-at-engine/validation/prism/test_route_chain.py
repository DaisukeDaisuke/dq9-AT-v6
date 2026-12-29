import os
from types import SimpleNamespace
import unittest

import numpy as np

from field import Field, Unresolved
from field_slide import Edge, Support, merge
from map_load import Atlas
from rom.rom_assets import Assets
from .east_entry import identify
from .requery import retained, sweep
from .route_chain import hall_frames, project, shrine_loads, sightings
from .seeded_passage import bits_of, handoff


class RouteChainTests(unittest.TestCase):
    def test_menu_and_landing_both_required(self):
        font = {
            c: np.random.default_rng(ord(c)).integers(0, 2, (10, 10), dtype=np.uint8)
            for c in "どこへ？ベクセリア"
        }
        zoom = dict(source="data/map/looladata.bin", name="ベクセリア")
        town = dict(source="M03")
        entries = [town, zoom]
        survey = SimpleNamespace(font=font, assets=SimpleNamespace(entries={"F05": entries}))
        frames = np.zeros((162, 192, 512, 3), np.uint8)
        for y, text in [(11, "どこへ？"), (69, zoom["name"])]:
            frames[12, y : y + 10, 404 : 404 + 10 * len(text)] = (
                np.hstack([font[c] for c in text])[:, :, None] * 220
            )
        with self.assertRaises(Unresolved):
            identify(survey, frames, 160, False)
        self.assertIs(identify(survey, frames, 160, True)[0], town)
        frames[120:125, :88, 368:400] = (220, 180, 20)
        self.assertEqual(
            identify(survey, frames, 160, False), (zoom, dict(kind="zoom", menu=12, landing=120))
        )
        entries.append(zoom.copy())
        with self.assertRaisesRegex(Unresolved, "ambiguous_zoom"):
            identify(survey, frames, 160, False)
        entries.pop()
        frames[12] = 0
        with self.assertRaises(Unresolved):
            identify(survey, frames, 160, True)

    @unittest.skipUnless(os.getenv("DQ9_ROM"), "JPN ROM required")
    def test_cartridge_entry_not_the_town_exit(self):
        entries = Assets(os.environ["DQ9_ROM"]).entries["F05"]
        (zoom,) = [e for e in entries if e.get("destination") == 3]
        self.assertEqual(
            (zoom["name"], zoom["raw"], zoom["facing"]), ("ベクセリア", [-117555, 11386, -185753], 0)
        )
        self.assertNotEqual(zoom["raw"], next(e["raw"] for e in entries if e["source"] == "M03"))

    def test_requery_keeps_only_joint_histories_then_hall_filters_both_maps(self):
        model = SimpleNamespace(shift=lambda bits, d: bits << d)
        east = {0: {Field(): Support(1 << 5)}, 1: {Field(): Support(1 << 7)}}
        west = handoff(model, east, [2])

        # Both paths reach west AT 10, but only the first satisfies the image.
        def leg(root, clock, width, bits):
            boundary = merge([Edge(root, bits)], Field(clock=clock))
            return Edge(boundary, bits << width, width)

        w = merge([leg(west, 1, 3, 1 << 7), leg(west, 2, 1, 1 << 9)])
        other = merge([leg(west, 1, 2, 1 << 9)])
        rows = {0: {Field(): w}, 1: {Field(): other}}

        def accept(level, lane, state, bits, domain):
            if level == 2 or state.clock == 1:
                return domain

        kept = retained(rows, 2, accept)
        self.assertEqual(bits_of(kept), sweep(rows, 2, accept, camera=True)[0])
        self.assertEqual(project({0: kept[0]})["F05"]["values"], [5])
        self.assertEqual(project({0: rows[0]})["F05"]["values"], [5, 7])
        with self.assertRaises(Unresolved):
            retained(rows, 2, accept, budget=1)
        tail = {
            i: {f: merge([leg(n, 3, 4, n.bits)]) for f, n in states.items()} for i, states in kept.items()
        }
        hall = handoff(model, tail, [27, 31], source="F06")
        # A hall constraint allows only entry 45, via west cut 10, exit 14.
        end = merge([leg(hall, 4, 8, 1 << 45)])
        feedback = project({2: {Field(): end}})
        self.assertEqual(feedback["F05"]["values"], [5])
        self.assertEqual(feedback["west_cut"]["values"], [10])
        self.assertEqual(feedback["F06"]["values"], [14])
        self.assertEqual(feedback["F06"]["widths"], [31])
        self.assertEqual(end.bits, 1 << 53)

    def test_first_shrine_has_one_width_per_exit_not_one_chosen_exit(self):
        atlas = Atlas()
        route = [('D04', 3), ('D04M01', 6), ('D04M02', 9)]
        first = shrine_loads(atlas, route, 'auto', 'walk')
        self.assertEqual([s['draws'] for s in first['loads']], [[2], [1], [0], [29]])
        self.assertEqual(first['load_draws'], [32])
        self.assertEqual(shrine_loads(atlas, route, 'first', 'zoom')['load_draws'], [32])
        for mode, kind in [('unknown', 'walk'), ('auto', 'zoom')]:
            self.assertEqual(shrine_loads(atlas, route, mode, kind)['load_draws'], list(range(27, 34)))
        model = SimpleNamespace(shift=lambda bits, d: bits << d)
        exits = {0: {Field(): Support(1 << 16152)}, 1: {Field(): Support(1 << 16153)}}
        hall = handoff(model, exits, first['load_draws'], source='F06')
        self.assertEqual(hall.bits, (1 << 16184) | (1 << 16185))
        filtered = merge([Edge(hall, 1 << 16184)])
        feedback = project({0: {Field(): filtered}})['F06']
        self.assertEqual((feedback['values'], feedback['widths'], feedback['lanes']), ([16152], [32], [0]))

    def test_hall_requires_ordered_rooms_and_stops_at_dark(self):
        frames = np.zeros((24, 192, 512, 3), np.uint8)

        def route(keys):
            items = iter(keys)
            reader = SimpleNamespace(locate=lambda *args, **kwargs: (next(items), None))
            return hall_frames(SimpleNamespace(reader=reader), frames, 0)

        with self.assertRaisesRegex(Unresolved, "unexpected_shrine_route"):
            route(["D04", "D04M02"])
        sequence, points = route(["dark", "D04", "D04M01", "D04M02", "D04M02", "dark", "D04M02"])
        self.assertEqual(sequence[-1], ("D04M02", 12))
        self.assertEqual(list(points), [12, 15])

    def test_stream_continues_past_the_old_clip_and_respects_explicit_endpoint(self):
        frame = np.zeros((1, 512, 3), np.uint8)
        def scan(limit):
            titles = iter(['D04', 'D04M01'] + ['D04M02']*400 + ['dark', 'D04M02'])
            reader = SimpleNamespace(locate=lambda *args, **kwargs: (next(titles), None))
            return hall_frames(SimpleNamespace(reader=reader), (frame for _ in range(1300)), 0, limit)[1]
        self.assertEqual(list(scan(None)), list(range(9, 1209, 3)))
        self.assertEqual(list(scan(450)), list(range(9, 462, 3)))

    @unittest.skipUnless(os.getenv('DQ9_ROM'), 'JPN ROM required')
    def test_hall_turn_survives_latched_pad_ranking(self):
        from player.map_cues import Cue
        from player.pin_motion import Pose, advance, infer, loss, pixel
        assets = Assets(os.environ['DQ9_ROM'])
        entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
        scale = assets.configs['D04M02']['scale']
        pose = Pose.entrance(entry)
        cues = []
        for f, key in enumerate([0]*48 + [4]*39 + [2]*57 + [4]*42 + [0]*45):
            pose = advance(pose, assets.dpad[key], assets.sincos)
            pin = (pixel(pose.x, scale), pixel(pose.z, scale)) if f%3 == 0 else None
            cues.append(Cue(f+100, pin, None, None))
        paths, _ = infer(cues, entry, scale, assets, biases=(0,), beam=48, width=8, pad_preview=6)
        self.assertEqual(len(paths), 8)
        for p in paths:
            self.assertEqual(p.start+len(p.commands), 100+len(cues))
            self.assertLess(max(abs(pose.x-p.poses[-1].x), abs(pose.z-p.poses[-1].z)), 4096)
            # Re-score only the committed poses. No preview cost or extra movement.
            poses = (p.poses[0],)*(p.start-100) + p.poses
            score = sum(loss(poses[i], poses[i+1], cues[i-1].pin if i else None, cue.pin, scale)
                        for i, cue in enumerate(cues))
            score += .15*sum(a != b for a, b in zip(p.commands, p.commands[1:]))
            self.assertAlmostEqual(p.score, score)

    def test_short_or_repeated_track_does_not_create_an_extra_birth(self):
        frames = np.zeros((33, 192, 512, 3), np.uint8)
        hits = iter([108, 108, 108, None, None, None, 108, 108, 108, 3, 3])

        def locate(*args):
            sp = next(hits)
            return [] if sp is None else [dict(species=sp, foot=[120, 100])]

        result = sightings(frames, range(0, 33, 3), SimpleNamespace(locate=locate), {108, 3})
        self.assertEqual(list(result), [6])
        self.assertEqual(result[6][0].species, (108,))
