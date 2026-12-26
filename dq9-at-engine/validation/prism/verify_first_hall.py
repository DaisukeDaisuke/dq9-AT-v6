"""Check every predicted birth against the explicit-offset field kernel.

Use the real recording's inferred D-pad schedule and only its linked entry
bits. This verifies the mask/edge bookkeeping, not the physical model.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from field import Field, Model
from live import Route
from player.movement import Motion
from reaction import load_behaviours
from relative_field import clock_cells
from rom.rom_assets import Assets
from run import resources, union
from shrine import Tape, numbers
from vision.titles import load_font
from .first_hall import KEY, RUNS, SEEDS, hall_walk, markers


def direct(model, ticks, clock, entries):
    rows = {Field(clock=clock): union(1 << z for z in entries)}
    result = {z: [] for z in entries}
    for t in ticks:
        following = defaultdict(int)
        for state, mask in rows.items():
            for child, bits in model.advance(state, mask, t):
                following[child] |= bits
                for actor in child.actors:
                    if actor.born != t.pts:
                        continue
                    for z in numbers(bits >> child.y):
                        read = z+actor.b
                        sp, = (s for s, w in model.by_id[actor.group]['entries']
                               if w and model.species[actor.group, s] >> read & 1)
                        result[z].append(dict(f=t.pts, node=actor.birth, xyz=list(actor.pos),
                                              B=read, species=sp))
        rows = following
    if set(numbers(union(mask >> f.y for f, mask in rows.items()))) != set(entries):
        raise AssertionError('lost entry support')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'video', 'forecast'):
        p.add_argument(name, type=Path)
    p.add_argument('--phase-control', action='store_true',
                   help='separate diagnostic only: compare one extra load draw to one 50 ms update')
    args = p.parse_args()
    data = json.loads(args.forecast.read_text())
    if data['video'] != RUNS[KEY] or not args.video.stem.endswith('['+RUNS[KEY]+']'):
        p.error('unexpected recording')
    assets = Assets(args.rom)
    _, points = markers(args.video, Route(assets, load_font(args.rom)))
    entries = {link['Z'] for link in data['links']}
    model = Model(Tape(SEEDS[RUNS[KEY]], max(entries)+5000), *resources(args.rom, [7402])[7402],
                  load_behaviours(args.rom), motion=Motion(assets))
    ticks, _ = hall_walk(model, assets, points)
    if [list(t.xyz) for t in ticks] != data['ticks']:
        raise AssertionError('trajectory changed')
    expected = {(tuple(r['clock']), r['Z']): r['births'] for r in data['trials']}
    cells = clock_cells(model.groups, [t.true_ms for t in ticks])
    if len(expected) != len(data['trials']) or len(expected) != len(cells)*len(entries):
        raise AssertionError('duplicate or missing trial')
    for cell in cells:
        # Check the high end against Slide's low representative as well.
        for clock in set(cell):
            for z, births in direct(model, ticks, clock, entries).items():
                if births != expected[cell, z]:
                    raise AssertionError((clock, z, births, expected[cell, z]))
    print('verified both clock endpoints:', len(expected), 'joint forecasts')
    if args.phase_control:
        z, = {link['Z'] for link in data['links'] if link['margin'] == 48}
        for c in range(33, 1000-17, 33):
            a = direct(model, ticks, c, [z+1])[z+1]
            b = direct(model, ticks, c+17, [z])[z]
            if a == b and [e['species'] for e in b] == [108, 108, 83]:
                print('indistinguishable births', (z+1, c), (z, c+17), [e['B'] for e in b])


if __name__ == '__main__':
    main()
