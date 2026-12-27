"""SaCQ: compare waiting at the junction with a position-triggered return.

The controller sees marker bands and a hypothesized visual cue, not the
actor's node, exact birth update, clock or AT. Enumerate *every* reachable
change of direction within each band. Counterfactual, not a captured run.
"""
import argparse
from collections import Counter
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path

from field import Field, Model, Unresolved
from field_slide import Slide
from player.movement import Motion, q
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources
from shrine import Tape
from .first_hall import KEY, RUNS, SEEDS, forecast
from .first_relative import start


@dataclass
class Lane:
    walk: object
    field: Field
    mask: int
    time: int = 0

    def step(self, model, goal):
        self.time += 1
        tick = self.walk.command(model, self.time, goal)
        (self.field, self.mask), = model.advance(self.field, self.mask, tick)

    def fork(self):
        return Lane(copy(self.walk), self.field, self.mask, self.time)


def band(lane, model, scale, axis, sign, low, high, goal, *, deadline=None):
    """Branches just before latching the new command. Include marker dwell."""
    seen = False
    while lane.time < 205:
        pixel = sign*q(lane.walk.xyz[axis], scale)
        if pixel > high:
            if not seen:
                raise Unresolved('missed_marker_band')
            return
        if lane.time == deadline:
            # Still returning. Count the common prefix once; do not simulate
            # alternate choices made after the birth we are testing.
            yield lane.fork()
            return
        if pixel >= low:
            seen = True
            yield lane.fork()
        lane.step(model, goal)
    raise Unresolved('unreached_marker_band')


def first_table(slide, entry, scale, entries):
    """Before seeing the first enemy: keep all clocks and linked entry bits."""
    walk = start(slide, entry)
    ticks, rows = [], []
    while q(walk.xyz[2], scale) >= 0:
        if q(walk.xyz[2], scale) <= 2:
            hold = copy(walk)
            cut = ticks+[hold.command(slide, k, None) for k in range(len(ticks)+1, 92)]
            for row in forecast(slide, cut, entries):
                rows.append(dict(release=len(ticks), **row))
        ticks.append(walk.command(slide, len(ticks)+1, slide.motion.dpad[0]))
        if len(ticks) > 91:
            raise Unresolved('junction_outside_window')
    return rows


def signature(lane, model, z):
    if lane.mask != 1 << (z+lane.field.y):
        raise AssertionError('lost entry support')
    result = []
    for a in lane.field.actors:
        b = z+a.b
        sp, = (s for s, w in model.by_id[a.group]['entries'] if w and model.species[a.group, s] >> b & 1)
        result.append((a.birth, a.held, b, sp))
    return tuple(result)


def study(model, entry, scale, z, clock, *, delays, tilts, east_bias=0):
    """Stress the time between first birth and departure, not a user timer.

    Drive the simulated cue only on a western mummy. Its visibility and
    response latency are assumptions. No cue -> no instruction to turn.
    """
    up, _, west, east = model.motion.dpad[:4]
    root = Lane(start(model, entry), Field(clock=clock), 1 << z)
    birth = (3000-clock+32)//33
    end = birth+91
    stationary, moving = Counter(), Counter()
    bounds = []
    returning = Counter()
    by_release = Counter()
    for at_cross in band(root, model, scale, 2, -1, -2, 0, up):
        wait = at_cross.fork()
        while wait.time < end:
            wait.step(model, None)
        stationary[signature(wait, model, z)] += 1
        for latency in delays:
            go = at_cross.fork()
            if go.time >= birth+latency:
                raise Unresolved('cue_before_stop')
            while go.time < birth+latency:
                go.step(model, None)
            first = signature(go, model, z)
            if len(first) != 1 or first[0][3] != 108 or go.field.actors[0].pos[0] >= 0:
                raise Unresolved('no_west_mummy_cue')
            if go.field.actors[0].born != birth:
                raise Unresolved('delayed_first_birth')
            for turn in band(go, model, scale, 0, 1, 12, 15, east+east_bias):
                for tilt in tilts:
                    for stop in band(turn.fork(), model, scale, 0, -1, -10, -8, west-tilt,
                                     deadline=end):
                        if stop.time == end:
                            returning[latency] += 1
                        while stop.time < end:
                            stop.step(model, None)
                        actors = signature(stop, model, z)
                        moving[actors] += 1
                        by_release[at_cross.time, actors] += 1
                        bounds.append([q(v, scale) for v in stop.walk.xyz[::2]])
    if not bounds:
        raise Unresolved('empty_route')

    def report(counts):
        return [dict(actors=actors, count=n) for actors, n in sorted(counts.items())]

    return dict(clock=clock, Z=z, delays=list(delays), tilts=list(tilts), east_bias=east_bias,
                stationary=report(stationary), moving=report(moving), returning=dict(returning),
                by_release=[dict(release=u, actors=a, count=n) for (u, a), n in sorted(by_release.items())],
                final_marker=[[min(axis), max(axis)] for axis in zip(*bounds)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'forecast', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = json.loads(args.forecast.read_text())
    if data['video'] != RUNS[KEY] or not data.get('review_wing'):
        p.error('expected SaCQ --review-wing forecast')
    entries = sorted({link['Z'] for link in data['links']})
    nominal, = {link['Z'] for link in data['links'] if link['margin'] == 48}
    assets = Assets(args.rom)
    entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
    cfg = assets.configs['D04M02']
    nodes, groups = resources(args.rom, [7402])[7402]
    if [(g['id'], g['delay']) for g in groups] != [(30, 3)]:
        raise Unresolved('unexpected_hall_table')
    inputs = (Tape(SEEDS[RUNS[KEY]], max(entries)+600), nodes, groups, load_behaviours(args.rom))
    motion = Motion(assets)
    slide = Slide(*inputs, motion=motion)
    model = Model(*inputs, motion=motion)
    rows = first_table(slide, entry, cfg['scale'], entries)
    print('first', len(rows), 'rows')
    for z in entries:
        print(z, Counter((b['node'], b['B'], b['species']) for r in rows if r['Z'] == z
                         for b in r['births']))
    results = []
    for c, delays, tilts, bias in [(216, range(9, 21), (256, 512, 768), 0),
                                   (216, (15,), (-256,), 0), (216, (15,), (512,), 128),
                                   (216, (15,), (512,), -128),
                                   (216, (25,), (512,), 0), (116, (15,), (512,), 0),
                                   (281, (15,), (512,), 0), (347, (15,), (512,), 0)]:
        report = study(model, entry, cfg['scale'], nominal, c, delays=delays, tilts=tilts,
                       east_bias=bias)
        results.append(report)
        print({k: v for k, v in report.items() if k != 'by_release'}, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(video=data['video'], certified=False, links=data['links'],
                                        map=cfg, first=rows, results=results))+'\n')


if __name__ == '__main__':
    main()
