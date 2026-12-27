"""Forecast the first SaCQ hall from the connected field masks, without hall sightings.

Only the top screen is decoded for the hall. The D-pad breakpoints are a
hypothesis fitted to its marker, not an input log or a live prediction.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from field import Field, Unresolved
from field_slide import Slide, Support, cut_widths
from map_load import MapLoads
from player.movement import Motion
from player.node_domains import Q
from reaction import load_behaviours
from relative_field import clock_cells
from run import resources, union
from shrine import Tape, numbers
from .first_relative import marker_error, start
from .first_walk import DEV, Survey, decode
from .route_video import RIGHT_EDGE
from .seeded_passage import RUNS, SEEDS, birth_support, solve


KEY = 'SaCQ'
START = DEV[KEY]-24
CUTS = (1879, 1928, 1968, 2026, 2070, 2104, 2117)
DPAD = (0, 4, 2, 4, 0, 4, 0)
END = 2172
LOADS = Path(__file__).resolve().parents[2]/'examples/shrine-loads.json'


def west_exit(model, rows, walks, cut, box, samples, assets, fade, *, inspect_tail=None):
    """One join per surviving yaw lane. Project only at the map reset."""
    if cut != 1285 or any(s.spots for s in samples if s.f > cut):
        raise Unresolved('unexpected_west_tail')
    links = []
    for bias, states in rows.items():
        walk = walks[bias]
        ticks = []
        contact = None
        for row in samples:
            if row.f <= cut:
                continue
            if row.f != cut+len(ticks)+1:
                raise Unresolved('missing_west_sample')
            pad = row.angle is None
            t = walk.step(model, row.f, assets.dpad[0] if pad else row.angle,
                          0 if pad else bias, None, None, 0)
            ticks.append(replace(t, generate=contact is None))
            err = marker_error(row, walk.xyz, assets.configs['F06'])
            if err is not None and err > 3:
                raise Unresolved('west_marker')
            if contact is None and all(lo <= x <= hi for x, (lo, hi) in zip(walk.xyz, box, strict=True)):
                contact = row.f
            if contact is not None:
                walk.goal = None
                if row.f == contact+fade:
                    break
        else:
            raise Unresolved('missing_west_exit')
        if inspect_tail is not None:
            inspect_tail(model, bias, states, ticks, contact)
        tail, _ = model.join(states, ticks, walk.xyz, ())
        for (_, d), mask in cut_widths(tail).items():
            for a in numbers(mask):
                links.append((a, bias, contact, d, a+d))
    return sorted(set(links))


def top_frames(video):
    # Same fps phase as the western cut. The lower screen is not passed to Route.
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(START), '-threads', '2', '-i', str(video),
           '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30,'
           f'trim=start_frame=1407:end_frame={END+1},crop=256:192:0:0',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    frames = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(END+1-1407, 192, 256, 3)
    return enumerate(frames, 1407)


def markers(video, reader):
    route, points = [], {}
    for f, top in top_frames(video):
        if f % 3:
            continue
        name, marker = reader.locate(top, top, right_edge=RIGHT_EDGE)
        if name and name != 'dark' and (not route or route[-1][0] != name):
            route.append((name, f))
        if f >= 1884 and name == 'D04M02' and marker:
            points[f] = marker
    if [k for k, _ in route] != ['D04', 'D04M01', 'D04M02'] or len(points) != 97:
        raise Unresolved(f'hall_route_or_markers: {route}, {len(points)}')
    return route, points


def hall_walk(model, assets, points, cuts=CUTS):
    entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
    walk = start(model, entry)
    ticks, errors = [], []
    for f in range(cuts[0], END+1):
        i = sum(c <= f for c in cuts)-1
        tick = walk.step(model, f, assets.dpad[DPAD[i]], 0, None, None, 0)
        ticks.append(tick)
        if f in points:
            for x, (lo, hi) in zip(tick.xyz[::2], points[f], strict=True):
                errors.append((x-(lo+hi)/2)*assets.configs['D04M02']['scale']/Q**2)
    return ticks, dict(max_px=max(map(abs, errors)), sse=sum(e*e for e in errors))


def histories(model, ends, cells):
    """Return all joint reads, not one witness per terminal mask bit.

    A start clock and Z give a deterministic history under this schedule.
    Traverse supported edges only and reject lost or ambiguous histories.
    """
    result = {}
    stack = [(n, n.bits, ()) for n in ends.values()]
    while stack:
        node, bits, suffix = stack.pop()
        if node.boundary is not None:
            lo = node.boundary.clock
            for z in numbers(bits):
                events = []
                for b, age in suffix:
                    read = z+age
                    sp, = (s for s, w in model.by_id[b.group]['entries']
                           if w and model.species[b.group, s] >> read & 1)
                    events.append(dict(f=b.born, node=b.birth, xyz=b.pos, B=read, species=sp))
                if result.setdefault((lo, z), events) != events:
                    raise Unresolved('non_deterministic_forecast')
            continue
        for e in node.edges:
            parent = (bits & e.mask) >> e.width
            if not parent:
                continue
            path = tuple((b, age+e.width) for b, age in suffix)
            if e.birth is not None:
                path = ((e.birth, e.birth.b),)+path
            stack.append((e.parent, parent, path))
    return [dict(clock=[lo, cells[lo]], Z=z, births=events)
            for (lo, z), events in sorted(result.items())]


def forecast(model, ticks, entries):
    cells = dict(clock_cells(model.groups, [t.true_ms for t in ticks]))
    root = Support(union(1 << z for z in entries))
    parents = {Field(clock=c): root for c in cells}
    ends, _ = model.join(parents, ticks, ticks[-1].xyz, ())
    rows = histories(model, ends, cells)
    if {(r['clock'][0], r['Z']) for r in rows} != {(c, z) for c in cells for z in entries}:
        raise Unresolved('incomplete_forecast')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--fade', type=int, choices=range(9), default=8)
    p.add_argument('--review-wing', action='store_true',
                   help='add the manually reviewed, partly occluded wing at f1215')
    args = p.parse_args()
    cv.setNumThreads(1)
    video, = args.videos.glob('*'+KEY+'*.mp4')
    if not video.stem.endswith('['+RUNS[KEY]+']'):
        p.error('unexpected video ID')
    survey = Survey(args.rom, args.enc, args.dev)
    transitions, fields = survey.read(KEY, decode(args.videos, KEY))
    if [k for k, f in transitions] != ['M03', 'F05', 'F06', 'D04']:
        raise Unresolved('unexpected_passage')
    if args.review_wing:
        sample, = (row for row in fields['F06'] if row.f == 1215)
        # Centre of the visible blue patch, not a ground anchor or node ID.
        sample.spots.append(dict(id=88, segment=1215, x=15, y=55, bound=[88]))
    atlas = MapLoads(args.rom)
    loads = atlas.route(json.loads(LOADS.read_text()))
    maps = resources(args.rom, [20005, 20006, 7402])
    rules = load_behaviours(args.rom)
    route, points = markers(video, survey.reader)
    links, support = [], {}

    def tail(model, rows, walks, cut, box):
        if args.review_wing:
            support[margin] = birth_support(rows, range(1, 9))
        return west_exit(model, rows, walks, cut, box, fields['F06'], survey.assets, args.fade)

    for margin in (48, 64, 80):
        opts = argparse.Namespace(lower=605, width=20000, west_end=540, bias=(-64, 0, 64),
                                  marker=3, delta=(33,), tod=1, fade=8, budget=16384,
                                  anchor=margin, geometry='all', short_touch=True, uncollected=False)
        report = solve(maps, atlas, rules, survey, KEY, fields, opts, continue_west=tail)
        if not report.get('exit'):
            raise Unresolved(f'passage {margin}')
        for a, bias, contact, d, end in report['exit']:
            for load in loads['load_draws']:
                links.append(dict(margin=margin, A=a, bias=bias, contact=contact, draws=d,
                                  end=end, load=load, Z=end+load))
    entries = sorted({link['Z'] for link in links})
    model = Slide(Tape(SEEDS[RUNS[KEY]], max(entries)+16*(END-CUTS[0]+1)),
                  *maps[7402], rules, motion=Motion(survey.assets), budget=16384)
    ticks, error = hall_walk(model, survey.assets, points)
    trials = forecast(model, ticks, entries)
    report = dict(video=RUNS[KEY], start=START, route=route, cuts=CUTS, dpad=DPAD, end=END,
                  marker_error=error, fade=args.fade, loads=loads, links=links,
                  ticks=[t.xyz for t in ticks], trials=trials, certified=False)
    if args.review_wing:
        report['review_wing'] = True
        report['west_birth_support'] = support
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, separators=(',', ':'))+'\n')
    print(route, error, len(trials), 'joint forecasts')
    for r in trials:
        if r['clock'][0] <= 7*33 <= r['clock'][1]:
            print(r['Z'], [(b['f'], b['node'], b['B'], b['species']) for b in r['births']])


if __name__ == '__main__':
    main()
