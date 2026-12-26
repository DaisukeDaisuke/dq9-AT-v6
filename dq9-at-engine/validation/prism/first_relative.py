"""Seed-free, observation-rooted probe on the four real first passages."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import time

import cv2 as cv

from field import Unresolved, holds
from micro_slide import interpretations
from player.movement import Motion, State, TAU, q
from reaction import load_behaviours
from relative_field import Relative, clock_cells, empty, export, joint_reads, project
from run import resources
from .first_walk import DEV, Survey, decode
from .micro import FREE, Walk, observations


def marker_error(sample, xyz, cfg):
    if len(sample.marker) != 1:
        return None
    return max(abs(v-o-q(x, cfg['scale']))
               for x, o, v in zip(xyz[::2], cfg['origin'], sample.marker[0], strict=True))


def start(model, entry):
    x, y, z = entry['raw']
    home = holds(model.nodes, entry['raw'], None, 'global')
    return Walk(State(x, z, entry['facing'] % TAU, 0), home, y)


def directions(model, samples, assets, name, entry):
    """Compare ray fits at identical samples, independent of AT and detections."""
    result = {}
    dpad = assets.dpad[2 if name == 'F05' else 0]
    for mode in ('old', 'angle'):
        counts = Counter()
        walk = start(model, entry)
        for row in samples:
            goal = getattr(row, mode)
            if goal is None:
                counts['no_ray'] += 1
            walk.step(model, row.f, dpad if goal is None else goal, 0, None, None, 0)
            err = marker_error(row, walk.xyz, assets.configs[name])
            if err is not None:
                counts['markers'] += 1
                counts['within2'] += err <= 2
                counts['within3'] += err <= 3
        result[mode] = dict(counts)
    return result


def diagnose(model, previous, walks, ticks, options):
    """Probe one disputed cut; these relaxed branches are not carried over."""
    def possible(change):
        try:
            for (bias, _), parents in previous.items():
                walk = walks[bias]
                if not walk.compatible:
                    continue
                for sights in options:
                    if model.join(parents, ticks[bias], walk.xyz, change(sights)):
                        return True
            return False
        except Unresolved:
            return None

    return dict(omit_frame=possible(lambda ss: ()),
                omit_position=possible(lambda ss: [replace(s, relative=FREE, span=()) for s in ss]),
                omit_scale=possible(lambda ss: [replace(s, span=()) for s in ss]),
                break_link=possible(lambda ss: [replace(s, track=s.track+10**9) for s in ss]))


def run_field(model, samples, assets, name, entry, args):
    head = next((i for i, r in enumerate(samples) if r.angle is not None), None)
    if head is None or any(r.spots for r in samples[:head]):
        raise Unresolved('missing_first_ray')
    samples = samples[head:]
    diagnostics = directions(model, samples, assets, name, entry)
    length = args.west_length if name == 'F06' and args.west_length is not None else args.length
    if len(samples) <= length:
        raise Unresolved('end_outside_passage')
    dpad = assets.dpad[2 if name == 'F05' else 0]
    walks = {b: start(model, entry) for b in args.bias}
    delta = [args.delta[i % len(args.delta)] for i in range(length+1)]
    cells = (clock_cells(model.groups, delta) if args.clock is None else
             [(c, c) for c in sorted(set(args.clock))])
    rows = {(b, lo): empty(lo) for b in walks for lo, _ in cells}
    ticks = defaultdict(list)
    track = {}
    cuts = []
    failure = None
    first = samples[0].f
    for row in samples[:length+1]:
        for bias in {b for b, c in rows}:
            walk = walks[bias]
            tick = walk.step(model, row.f, row.angle if row.angle is not None else dpad,
                             bias if row.angle is not None else 0, None, None, 0)
            ms = delta[row.f-first]
            ticks[bias].append(replace(tick, true_ms=ms, effective_ms=ms, tod=args.tod))
            err = marker_error(row, walk.xyz, assets.configs[name])
            if err is not None and err > args.marker:
                walk.compatible = False
        if not row.spots and row.f != first+length:
            continue
        obs = () if args.no_monsters else observations(
            dict(f=row.f, spots=row.spots), track, args.anchor, args.geometry)
        options = interpretations([obs], row.f, model.budget)
        previous = rows
        rows = {}
        for (bias, clock), parents in previous.items():
            walk = walks[bias]
            if not walk.compatible:
                continue
            results = {}
            for sights in options:
                for key, node in model.join(parents, ticks[bias], walk.xyz, sights).items():
                    if key in results:
                        results[key].parents.update(node.parents)
                    else:
                        results[key] = node
            if results:
                rows[bias, clock] = results
        cuts.append(dict(f=row.f, observed=[(s.track, s.species) for s in obs],
                         lanes=len(rows), states=sum(map(len, rows.values())),
                         bias=sorted({b for b, c in rows}), clock=sorted({c for b, c in rows}),
                         y=sorted({f.y for r in rows.values() for f, _ in r})))
        if not rows:
            failure = diagnose(model, previous, walks, ticks, options)
            break
        ticks.clear()
    if not track and not args.no_monsters:
        raise Unresolved('no_observations')
    roots = [n for bucket in rows.values() for n in bucket.values()]
    supported, bindings = project(model.nodes, roots)
    graph = export(model, rows) if rows and (track or args.save_dag) else None
    return dict(status='RELATIVE' if rows else 'CONTRADICTION', first=first,
                entry=entry, marker_audit_full_pass=diagnostics, cuts=cuts, clock_cells=cells,
                failure_probe=failure,
                fragments=[(i, *key) for key, i in track.items()],
                dag=graph if args.save_dag else None,
                joint=joint_reads(graph, len(track)) if graph else [],
                support={t: sorted(y) for t, y in supported.items()},
                bindings={i: sorted(x) for i, x in bindings.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--runs', nargs='+', choices=tuple(DEV), default=list(DEV))
    p.add_argument('--clock', type=int, nargs='+',
                   help='sensitivity check only: individual ms instead of partitioning all 0..999')
    p.add_argument('--bias', type=int, nargs='+', default=[-64, 0, 64])
    p.add_argument('--marker', type=float, default=3)
    p.add_argument('--anchor', type=int, default=48)
    p.add_argument('--geometry', choices=('first', 'all'), default='all')
    p.add_argument('--length', type=int, default=360, help='end index relative to first ray')
    p.add_argument('--west-length', type=int, help='separate end index in F06')
    p.add_argument('--delta', type=int, nargs='+', default=[33], help='conditional repeating ms pattern')
    p.add_argument('--tod', type=int, choices=(0, 1), default=1, help='0 night, 1 non-night')
    p.add_argument('--no-monsters', action='store_true')
    p.add_argument('--save-dag', action='store_true')
    p.add_argument('--budget', type=int, default=4096)
    args = p.parse_args()
    if (not 0 < min(args.delta) <= max(args.delta) <= 50 or args.length < 0 or
            (args.west_length is not None and args.west_length < 0) or
            args.marker < 0 or args.anchor < 0 or args.budget < 1):
        p.error('invalid timing, geometry or budget')
    cv.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    survey = Survey(args.rom, args.enc, args.dev)
    assets = survey.assets
    motion = Motion(assets)
    maps = resources(args.rom, [20005, 20006])
    rules = load_behaviours(args.rom)
    for key in args.runs:
        tic = time.perf_counter()
        transitions, fields = survey.read(key, decode(args.videos, key))
        result = dict(run=key, start=DEV[key]-24, transitions=transitions, options=vars(args), certified=False)
        if [k for k, f in transitions[:3]] != ['M03', 'F05', 'F06']:
            raise Unresolved(f'entry not identified: {key}')
        for zone, src, name in [(20005, 'M03', 'F05'), (20006, 'F05', 'F06')]:
            entry, = [e for e in assets.entries[name] if e['source'] == src]
            for group in maps[zone][1]:
                if survey.db[group['id']] != tuple(s for s, w in group['entries'] for _ in range(w)):
                    raise ValueError('ROM and PRISM tables differ')
            model = Relative(*maps[zone], rules, motion=motion, budget=args.budget)
            try:
                r = run_field(model, fields[name], assets, name, entry, args)
            except Unresolved as exc:
                r = dict(status='UNRESOLVED', reason=str(exc))
            result[name] = r
            cut = r.get('cuts', [{}])[-1]
            print(key, name, r['status'], cut.get('f'), cut.get('y'),
                  'joint tuples', len(r.get('joint', [])), r.get('reason', ''), flush=True)
        result['elapsed'] = time.perf_counter()-tic
        (args.out/(key+'.json')).write_text(json.dumps(result, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
