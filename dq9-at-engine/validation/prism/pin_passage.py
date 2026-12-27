"""Offline pin-transition proposals -> observation-constrained AT DAG.

Do not treat the finite ranked proposals as exhaustive, or the retrospective
projection onto early cuts as a live decision. No player input log required.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2 as cv

from field import Field, Pose, Tick, Unresolved
from field_slide import Slide, Support
from map_load import MapLoads
from micro_slide import interpretations
from player.follow_trail import Formation
from player.map_cues import PinReader, read_cues, touch
from player.pin_motion import advance, infer, pixel
from player.movement import Motion  # enemy movement only
from reaction import load_behaviours
from relative_field import clock_cells
from run import resources
from shrine import Tape
from .first_walk import Survey, decode
from .micro import observations
from .seeded_passage import RUNS, SEEDS, Transfer, birth_support, bits_of, handoff, summary, update


# Same reviewed lower bounds and evaluation frames as 40-seeded-passage.
RUN = {'SaCQ': (605, 1285), 'Qi6': (84, 1279), 'xFM': (83, 1281)}


def capture(args, survey, *, frames=None):
    video, = args.videos.glob('*'+args.run+'*.mp4')
    if not video.stem.endswith('['+RUNS[args.run]+']'):
        raise ValueError('wrong recording ID')
    if frames is None:
        frames = decode(args.videos, args.run)
    transitions, fields = survey.read(args.run, frames, read_player=False)
    if [name for name, _ in transitions[:3]] != ['M03', 'F05', 'F06']:
        raise Unresolved('unexpected_passage')
    return field_inputs(survey, frames, fields, RUN[args.run][1], args.review_wing)


def field_inputs(survey, frames, fields, west_end, review_wing=False, *, landing=None, origin=(128,107)):
    result = {}
    for name, samples in fields.items():
        if not samples:
            raise Unresolved('missing_map_samples')
        first = begin = samples[0].f
        # The lower screen and the arrow can be visible before the map title.
        # Only examine a contiguous bright prefix; do not roll through black.
        while begin > max(0, first-10) and frames[begin-1, :, 256:].mean() > 95:
            begin -= 1
        if name == 'F05' and landing is not None:
            # Zoom can expose a continuous stroke before the ten-frame
            # pre-title window. Do not take the cyan beam itself as a ray.
            while (begin > landing+10 and frames[begin-1, :, 256:].mean() > 95
                   and touch(frames[begin-1, :, 256:], origin=origin) is not None):
                begin -= 1
        end = samples[-1].f if name == 'F05' else west_end
        if end > samples[-1].f:
            raise Unresolved('missing_video_tail')
        reader = PinReader(survey.assets, name)
        cues = read_cues(frames, range(begin, end+1), reader, origin=origin)
        if not any(c.pin for c in cues):
            raise Unresolved('no_rom_pin')
        spots = {s.f: s.spots for s in samples if s.spots and s.f <= end}
        if review_wing and name == 'F06':
            # Same retrospective colour patch as first_hall --review-wing.
            spots.setdefault(1215, []).append(dict(id=88, segment=1215, x=15, y=55, bound=[88]))
        result[name] = cues, spots
    return result


def ticks(model, path, entry, exit_box, *, party_size=1, cadence=None):
    """Attach generation poses without changing the proposed trajectory."""
    height = entry['raw'][1]
    home = min(range(len(model.nodes)), key=lambda n: sum((a-b)**2 for a, b in
               zip(entry['raw'], model.coords[n], strict=True)))

    def position(p):
        return p.x, height, p.z

    def pose(p, index):
        return Pose(position(p), model.target_facing(p.yaw), index)

    formation = Formation(entry, party_size, model.motion)
    previous = pose(path.poses[0], home)
    seq = {}
    after = path.poses[1:]
    if path.contact is not None:
        for _ in range(8):  # same old-actor tail; no generation after contact
            after += (advance(after[-1], None, model.motion.table),)
    for f, p in enumerate(after, path.start):
        active = path.contact is None or f <= path.contact
        k = cadence.get(f,2) if active and cadence else 2
        if not k:
            continue
        xyz = position(p)
        if exit_box is not None and path.contact is None and all(lo <= v <= hi for (lo, hi), v in zip(exit_box, xyz, strict=True)):
            raise Unresolved('unexpected_west_exit')
        point = tuple(x//4096 for x in xyz)
        home = min(range(len(model.nodes)), key=lambda n: sum(abs(a-b) for a, b in
                   zip(model.nodes[n]['xyz'], point, strict=True)))
        current = pose(p, home)
        ms = 50 if k == 3 else 33
        tick = Tick(f, xyz, current.facing, home, 1, before=previous, generate=active,
                    ticks=k, true_ms=ms, effective_ms=ms)
        seq[f] = formation.attach(tick, p)
        previous = current
    return seq


def describe(path, cues, scale):
    start = path.start-cues[0].f
    active = cues[start:start+len(path.commands)]
    pins = [c.pin for c in active]
    predicted = [(pixel(p.x, scale), pixel(p.z, scale)) for p in path.poses[1:]]
    edges = [i for i in range(1, len(pins)) if pins[i] and pins[i-1] and pins[i] != pins[i-1]]
    exact = sum(p == m for p, m in zip(predicted, pins, strict=True))
    matches = sum(predicted[i-1:i+1] == pins[i-1:i+1] for i in edges)
    return dict(start=path.start, contact=path.contact, cost=path.score, pins=sum(map(bool, pins)),
                exact=exact, crossings=len(edges), exact_crossings=matches, commands=path.commands,
                poses=[(p.x, p.z) for p in path.poses[1:]])


def leg(args, model, cues, spots, assets, name, entry, origin, box, *, probe_profiles=None,
        dag_edge=False, images=None, axes=None, geometry='all', on_conflict=None, axis_retry=None,
        cadence=None):
    if dag_edge:
        from .dag_edge import bind_forecast, query, visible_by
        queries = []
    east = name == 'F05'
    scale = assets.configs[name]['scale']
    paths, stats = infer(cues, entry, scale, assets, biases=range(-128, 129, 32),
                         beam=args.beam, width=args.width, exit_box=box if east else None, cadence=cadence)
    if not paths:
        raise Unresolved('no_ranked_exit_path')
    size = getattr(args,'party_size',1)
    lanes = {i: ticks(model, p, entry, box, party_size=size, cadence=cadence) for i, p in enumerate(paths)}
    if size > 1:
        from .party_spots import companions, measured
        stats['possible_companions'] = companions(spots, lanes, size)
        spots = measured(spots, stats['possible_companions'])
    if not spots or min(spots) < max(p.start for p in paths) or max(spots) > min(map(max, lanes.values())):
        raise Unresolved('sighting_outside_motion')
    rows = {i: {Field(clock=c): origin for c, _ in clock_cells(model.groups, [t.true_ms for t in seq.values()])}
            for i, seq in lanes.items()}
    cuts, tracks = [], {}
    previous, last_supported = -1, {}
    # Each lane runs to its own exit. The final east projection is a transfer
    # boundary, not a measurement at a common timestamp.
    for f in sorted(set(spots) | {max(map(max, lanes.values()))}):
        obs = observations(dict(f=f, spots=spots.get(f, [])), tracks, args.anchor, geometry)
        segments = {i:[t for k,t in lanes[i].items() if previous < k <= f] for i in rows}
        if not all(segments.values()):
            raise Unresolved('empty_segment')
        forecast = plan = None
        if dag_edge:
            obs, deadlines, plan, forecast = query(model, rows, segments, previous, f, obs,
                                                    spots.get(f, ()), images, axes=axes)
        options = interpretations([obs], f, model.budget)
        if dag_edge:
            options = visible_by(options, deadlines)
        def advance_cut(cases):
            following = {}
            for i, parents in rows.items():
                seq = segments[i]
                if forecast is None:
                    states = update(model, parents, seq, cases)
                else:
                    states = bind_forecast(model, forecast[i], seq[-1].xyz, cases)
                if states:
                    following[i] = states
            return following

        if axis_retry is not None:
            measured = axis_retry.measure(f, spots.get(f, ()), obs, options)
            if plan and measured != options:
                plan['position_changed'] = True
            options = measured
        following = advance_cut(options)
        if not following and axis_retry is not None:
            following = axis_retry.retry(f, obs, options, advance_cut, model.budget)
            if plan:
                plan['position_changed'] = True
        before = list(rows)
        if not following and on_conflict is not None:
            on_conflict(rows, segments, options, forecast, f, previous, obs)
        if following:
            last_supported = following
        rows = following
        bits = bits_of(rows)
        cuts.append(dict(f=f, prior=before, lanes=list(rows), **summary(bits)))
        if getattr(args,'save_support',False):
            cuts[-1]['bits'] = hex(bits)
        if dag_edge and plan:
            queries.append(dict(plan, after=cuts[-1]['count']))
        if not rows:
            break
        previous = f
    report = dict(stats=stats, cues=[asdict(c) for c in cues], cuts=cuts,
                  paths=[describe(p, cues, scale) for p in paths], status='SUPPORTED' if rows else 'CONTRADICTION')
    if dag_edge:
        report['queries'] = queries
    if not rows and probe_profiles is not None:
        from .cut_probe import probe
        from .cut_residual import explain
        try:
            report['probe'] = probe(model, paths, lanes, previous, f, last_supported, options,
                                    probe_profiles, box)
            if report['probe']['status'] == 'local_only' and spots.get(f):
                report['probe']['residual'] = explain(model, lanes, previous, f, last_supported,
                                                      options, spots, tracks, args.anchor)
        except Unresolved as e:
            report['probe'] = dict(status='unresolved', reason=str(e))
    if not east and rows and bits_of(rows).bit_count() <= 32:
        report['tracks'] = [(i, *key) for key, i in tracks.items()]
        report['birth_support'] = birth_support(rows, tracks.values())
    return rows, report, last_supported


def feedback(rows, report, terminal):
    """Walk surviving edges back across the load, preserving east lane IDs."""
    # If the final observation contradicted the model, only project from
    # the preceding supported cut. Never present this as a rescued result.
    last = len(report[terminal]['cuts']) - (report[terminal]['status'] == 'CONTRADICTION')
    report['feedback_through'] = [terminal, report[terminal]['cuts'][last-1]['f']]
    stack = [(node, node.bits, lane, terminal, last)
             for lane, states in rows.items() for node in states.values()]
    seen = defaultdict(int)
    supported = defaultdict(lambda: defaultdict(int))
    while stack:
        node, bits, lane, name, depth = stack.pop()
        if isinstance(node, Transfer):
            if depth != 0 or name != 'F06':
                raise AssertionError('misaligned handoff')
            lane, name, depth = node.bias, 'F05', len(report['F05']['cuts'])
            supported[name, depth][lane] |= bits
        key = node, lane, name, depth
        bits &= ~seen[key]
        if not bits:
            continue
        seen[key] |= bits
        if len(seen) > 1000000:
            raise Unresolved('feedback_budget')
        if node.boundary is not None:
            depth -= 1
            supported[name, depth][lane] |= bits
        if depth < 0 or (not node.edges and (depth or name != 'F05')):
            raise AssertionError('misaligned boundary')
        uncovered = bits
        for e in node.edges:
            parent = ((bits & e.mask) >> e.width) & e.parent.bits
            if parent:
                uncovered &= ~(parent << e.width)
                stack.append((e.parent, parent, lane, name, depth))
        if node.edges and uncovered:
            raise AssertionError('lost predecessor')
    supported[terminal, last] = {i: bits_of({i: states}) for i, states in rows.items()}
    names = ('F05', 'F06') if terminal == 'F06' else ('F05',)
    for name in names:
        cuts = report[name]['cuts']
        for depth, cut in enumerate(cuts[:last] if name == terminal else cuts, 1):
            old = supported[name, depth]
            if not old or not set(old) <= set(cut['lanes']):
                raise AssertionError('unsupported lane')
            cut['retrospective'] = {i: hex(bits) for i, bits in old.items()}


def solve(args, assets, data, *, continue_west=None):
    lower, _ = RUN[args.run]
    report = dict(video=RUNS[args.run], lower=lower, offline=True, certified=False,
                  width=args.width, beam=args.beam, anchor=args.anchor, review_wing=args.review_wing)
    atlas = MapLoads(args.rom)
    rules = load_behaviours(args.rom)
    maps = resources(args.rom, [20005, 20006])
    tape = Tape(SEEDS[RUNS[args.run]], lower+20000+20000)
    root = Support(((1 << 20000)-1) << lower)
    for zone, src, name, dest in [(20005, 'M03', 'F05', 'F06'), (20006, 'F05', 'F06', 'D04')]:
        entry, = (e for e in assets.entries[name] if e['source'] == src)
        box = atlas.walk_edges[name+'>'+dest]['exit_box_q12']
        model = Slide(tape, *maps[zone], rules, motion=Motion(assets), budget=16384)
        rows, result, last = leg(args, model, *data[name], assets, name, entry, root, box)
        report[name] = result
        print(args.run, name, result['status'], result['cuts'][-1], flush=True)
        if not rows or name == 'F06':
            if last:
                feedback(last, report, name)
            if rows and continue_west is not None:
                report['exit'] = continue_west(model, rows, result, entry, box)
            break
        root = handoff(model, rows, atlas.load('F06').draws)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--run', choices=RUN, required=True)
    p.add_argument('--width', type=int, default=8)
    p.add_argument('--beam', type=int, default=48)
    p.add_argument('--anchor', type=int, default=48)
    p.add_argument('--review-wing', action='store_true', help='SaCQ f1215 manual wing, post hoc')
    args = p.parse_args()
    if args.review_wing and args.run != 'SaCQ':
        p.error('reviewed wing belongs to SaCQ only')
    if args.anchor < 0 or not 1 <= args.width <= args.beam:
        p.error('invalid proposal budget or anchor radius')
    cv.setNumThreads(1)
    begin = time.monotonic()
    survey = Survey(args.rom, args.enc, args.dev)
    try:
        data = capture(args, survey)
        report = solve(args, survey.assets, data)
    except Unresolved as e:
        report = dict(video=RUNS[args.run], status='UNRESOLVED', reason=str(e), certified=False)
        print(report)
    print('elapsed', round(time.monotonic()-begin, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
