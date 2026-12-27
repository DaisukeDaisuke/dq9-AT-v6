"""Post hoc check of the next two enemies on the same SaCQ hall histories.

The pause at the chest, the direction after interacting, the return walk
and the assignment of the two sightings are hypotheses, not input logs.
"""
import argparse
from dataclasses import replace
import json
from math import cos, radians, sin
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from field import Field, Model, Unresolved
from live import Route, relative_box
from monster_match import load_matcher
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources
from shrine import Tape
from vision.titles import load_font
from .first_hall import CUTS, DPAD, END, KEY, RIGHT_EDGE, RUNS, SEEDS, START, start


LAST = 2409


def observe(video, bank, reader):
    # Same phase as the previous f2172 lower-screen cut. Never assign a
    # birth time to a monster merely because it enters the field of view.
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(START), '-threads', '3', '-i', str(video),
           '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30,'
           f'trim=start_frame={END}:end_frame={LAST+1}', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    frames = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 192, 512, 3)
    matcher = load_matcher(bank)
    marks, sightings = {}, {31: [], 108: []}
    for f, frame in enumerate(frames, END):
        if f % 3:
            continue
        top, bottom = frame[:, :256], frame[:, 256:]
        name, pin = reader.locate(top, bottom, right_edge=RIGHT_EDGE)
        if name == 'D04M02' and pin:
            marks[f] = pin
        for hit in matcher.locate(bottom, [3, 31, 83, 108]):
            sp = hit['species']
            if (sp == 31 and 2292 <= f <= 2352) or (sp == 108 and 2388 <= f <= LAST):
                sightings[sp].append((f, hit['foot']))
    if len(frames) != LAST-END+1 or not marks or not all(sightings.values()):
        raise Unresolved('missing_chest_observations')
    return marks, sightings


def cadence(video):
    """Compare local peaks of absolute RGB change in disjoint regions.

    Use the native SaCQ 60 Hz stream. This is a display proxy only: an
    encoder can duplicate frames and the game can skip rendering.
    """
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(START), '-threads', '3', '-i', str(video),
           '-an', '-vf', 'crop=960:720:960:0,scale=256:192:flags=area,'
           'trim=start_frame=4416:end_frame=4466', '-fps_mode', 'passthrough',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    images = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(50, 192, 256, 3)
    changes = np.abs(np.diff(images.astype(np.int16), axis=0))
    peaks = {}
    for name, region in [('knight', changes[:, :43, 77:132]), ('chest', changes[:, 52:131, 101:152])]:
        scores = region.mean((1, 2, 3))
        peaks[name] = [n for n in range(4420, 4462) if scores[n-4417] > .25 and
                       scores[n-4418] < scores[n-4417] > scores[n-4416]]
    if peaks['knight'] != peaks['chest'] or len(peaks['knight']) < 2:
        raise Unresolved('no_common_cadence')
    return peaks['knight']


def schedule(peaks, phase, delay):
    """Replace, rather than add to, the 30 Hz updates in the measured span."""
    gaps = [b-a for a, b in zip(peaks, peaks[1:])]
    if not set(gaps) <= {2, 3} or phase not in (0, 1) or delay not in (0, 1):
        raise Unresolved('unexpected_native_spacing')
    slots = [(f+phase)//2 for f in peaks]
    # None means no new physical update for this video sample. A single
    # update can instead consume three ticks. Test the adjacent latch too.
    result = dict.fromkeys(range(slots[0]+1, slots[-1]+1))
    intervals = [2]+gaps[:-1] if delay else gaps
    for f, ticks in zip(slots[1:], intervals, strict=True):
        result[f] = (ticks, 50 if ticks == 3 else 33)
    return result


def walk(model, assets, marks, *, stop=2175, resume=2268, slow=None, coast=False, timings=None):
    entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
    player = start(model, entry)
    ticks, errors = {}, []
    for f in range(CUTS[0], LAST+1):
        step = (timings or {}).get(f, (3, 50) if f == slow else (2, 33))
        if step is None:
            if not stop < f < resume:
                raise Unresolved('unsampled_moving_input')
            continue
        if f < stop:
            key = DPAD[sum(c <= f for c in CUTS)-1]
        elif f < resume:
            key = None
        else:
            key = 2 if f < 2300 or 2317 <= f < 2378 else 4
        if f == stop and not coast:
            # Task 33 clears speed and sets a facing target. Assume north.
            player.state = replace(player.state, speed=0)
        goal = None if key is None else assets.dpad[key]
        ticks[f] = player.command(model, f, goal, ticks=step[0], ms=step[1])
    for f, pin in marks.items():
        pose = ticks[f] if f in ticks else ticks[f-1]
        errors.extend(abs(value-(lo+hi)/2)*assets.configs['D04M02']['scale']/4096**2
                      for value, (lo, hi) in zip(pose.xyz[::2], pin, strict=True))
    return ticks, max(errors)


def angles(sightings, positions):
    """One common horizontal rotation per corridor, as a sensitivity test."""
    ok = []
    for deg in range(-45, 46):
        theta = radians(deg)
        for f, foot in sightings:
            x, z = positions[f]
            u, v = x*cos(theta)-z*sin(theta), x*sin(theta)+z*cos(theta)
            _, x0, x1, z0, z1 = relative_box(dict(species=0, foot=foot))
            if not (x0 <= u <= x1 and z0 <= v <= z1):
                break
        else:
            ok.append(deg)
    return ok


def replay(model, ticks, z, clock, prefix, observations):
    state, bits = Field(clock=clock), 1 << z
    events, positions = [], {}
    for f, t in ticks.items():
        (state, bits), = model.advance(state, bits, t)
        if bits != 1 << (z+state.y):
            raise AssertionError('ambiguous or lost entry')
        for actor in state.actors:
            if actor.born == f:
                b = z+actor.b
                sp, = (s for s, w in model.by_id[actor.group]['entries'] if w and
                       model.species[actor.group, s] >> b & 1)
                events.append(dict(f=f, B=b, node=actor.birth, xyz=list(actor.pos), species=sp))
        # For the stated assignment, a different fourth/fifth species is
        # already inconsistent. Do not require simulating its later reaction.
        if any(event['species'] != sp for event, sp in zip(events[3:5], (31, 108))):
            break
        # Use the *current* location of each proposed actor, not its held node.
        for i, sp in enumerate((31, 108), 3):
            if len(events) <= i or not any(k == f for k, _ in observations[sp]):
                continue
            for actor in state.actors:
                if actor.born == events[i]['f']:
                    positions[f] = tuple(x-y for x, y in zip(actor.pos[::2], t.xyz[::2]))
    if events[:3] != prefix:
        raise AssertionError('three-birth history changed')
    hit = [b['species'] for b in events[3:5]] == [31, 108]
    fits = []
    if hit and all(f in positions for group in observations.values() for f, _ in group):
        for sp in (31, 108):
            fits.append(angles(observations[sp], positions))
    return dict(births=events, species=hit, angles=fits, match=bool(fits) and all(fits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('rom', 'video', 'bank', 'audit', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if not args.video.stem.endswith('['+RUNS[KEY]+']'):
        parser.error('wrong recording')
    cv.setNumThreads(1)
    assets = Assets(args.rom)
    marks, sightings = observe(args.video, args.bank, Route(assets, load_font(args.rom)))
    records = [r for r in json.loads(args.audit.read_text())['rows'] if r['yaw']]
    cases = {}
    for r in records:
        key = r['A'], r['Z'], tuple(r['clock'])
        if cases.setdefault(key, r['births']) != r['births']:
            raise Unresolved('ambiguous_prefix')
    if not cases:
        raise Unresolved('missing_three_enemy_histories')
    model = Model(Tape(SEEDS[RUNS[KEY]], max(z for _, z, _ in cases)+8000),
                  *resources(args.rom, [7402])[7402], load_behaviours(args.rom), motion=Motion(assets))
    print('pins', len(marks), 'sightings', sightings)
    peaks = cadence(args.video)
    print('native peaks', peaks)
    reports = []
    controls = [{}, dict(stop=2172, coast=True), dict(stop=2174), dict(stop=2176),
                dict(resume=2266), dict(resume=2270),
                dict(slow=2180), dict(slow=2220), dict(slow=2300)]
    for timing, opts in [(None, x) for x in controls] + [((phase, delay), x)
            for phase in (0, 1) for delay in (0, 1) for x in controls[:6]]:
        timings = schedule(peaks, *timing) if timing else None
        ticks, error = walk(model, assets, marks, timings=timings, **opts)
        rows = []
        for (a, z, cell), prefix in sorted(cases.items()):
            result = replay(model, ticks, z, cell[0], prefix, sightings)
            rows.append(dict(A=a, Z=z, clock=cell, **result))
        reports.append(dict(options=opts, timing=timing, max_pin_error=error, rows=rows))
        print(timing, opts, 'max px', error, 'species', [r['A'] for r in rows if r['species']],
              'position', [r['A'] for r in rows if r['match']])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(video=RUNS[KEY], pins=marks, observations=sightings,
                                        native_peaks=peaks, reports=reports, certified=False))+'\n')


if __name__ == '__main__':
    main()
