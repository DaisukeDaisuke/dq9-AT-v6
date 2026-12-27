"""Retrospective SaCQ holdout: connect every supported pin lane to D04M02.

No manual wing, no hall sightings in propagation. Use check_first_hall on
this output to intersect the joint predictions with the reviewed recordings.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import cv2 as cv

from field import Pose as FieldPose, Tick, Unresolved
from field_slide import Slide
from map_load import MapLoads
from player.follow_trail import Formation
from player.map_cues import PinReader, read_cues
from player.pin_motion import Pose, advance, pixel
from player.movement import Motion
from player.node_domains import node_at
from reaction import load_behaviours
from run import resources, union
from shrine import Tape, numbers
from .first_hall import CUTS, DPAD, END, KEY, LOADS, START, forecast, hall_walk, markers
from .first_walk import Survey, decode
from .pin_passage import RUN, capture, solve
from .seeded_passage import RUNS, SEEDS


def tail_widths(ends):
    """Only invert the last join. Do not enumerate offsets back to the east."""
    stack = [(node, 0, node.bits) for node in ends.values()]
    seen, widths = defaultdict(int), defaultdict(int)
    while stack:
        node, width, bits = stack.pop()
        bits &= ~seen[node, width]
        if not bits:
            continue
        seen[node, width] |= bits
        if node.boundary is not None:
            widths[width] |= bits
            continue
        if not node.edges:
            raise AssertionError('missing western cut')
        for edge in node.edges:
            parent = ((bits & edge.mask) >> edge.width) & edge.parent.bits
            if parent:
                stack.append((edge.parent, width+edge.width, parent))
    return widths


def tail(model, rows, west, entry, box, cues, assets, fade, shift=0, *, inspect_tail=None,
         cut_shift=0, exit_states=None, party_size=1):
    """Retain each lane's last command, pose, clock and live monster slots.

    The separate shift experiments are specific to the original SaCQ cut.
    For a route continuation keep the actual DAG, without listing ATs.
    """
    cut = west['cuts'][-1]['f']
    if exit_states is not None and (shift or cut_shift):
        raise ValueError('cannot transfer a reviewed correction')
    if (exit_states is None and cut != RUN[KEY][1]) or cues[0].f != cut or cues[0].angle is None:
        raise Unresolved('unexpected_west_cut')
    scale = assets.configs['F06']['scale']
    height = entry['raw'][1]

    def field_pose(p):
        xyz = (p.x, height, p.z)
        return FieldPose(xyz, model.target_facing(p.yaw), node_at(model.nodes, xyz))

    result = []
    for lane, states in rows.items():
        path = west['paths'][lane]
        p = Pose.entrance(entry)
        formation = Formation(entry, party_size, model.motion)
        for command in path['commands']:
            p = advance(p, command, assets.sincos)
            formation.step(p)
        if (p.x, p.z) != tuple(path['poses'][-1]) or path['start']+len(path['commands'])-1 != cut:
            raise AssertionError('disconnected pin lane')
        bias = (path['commands'][-1]-cues[0].angle+0x3244) % 0x6488-0x3244
        if cut_shift:
            # SaCQ's last command at f1285 starts a fresh correction block.
            # It was latched after movement; the f1285 field is unchanged.
            prev = west['cues'][-2]
            if prev['f'] != cut-1 or prev['angle'] is None:
                raise Unresolved('missing_previous_angle')
            bias += cut_shift
            if abs(bias-(path['commands'][-2]-prev['angle'])) > 64:
                continue
            p = replace(p, target=(cues[0].angle+bias) % 0x6488)
        if not -128 <= bias <= 128 or not -128 <= bias+shift <= 128:
            continue
        steps, contact, errors = [], None, []
        for c in cues[1:]:
            if c.f != cut+len(steps)+1:
                raise Unresolved('missing_sample')
            old = field_pose(p)
            # As in the original hall study, a northward pad continuation
            # after loss of the arrow is a route hypothesis, not a log.
            # The uninterrupted SaCQ west touch begins at f741. The next
            # 32-sample correction block after the cut starts at f1317.
            correction = bias if c.f < 1317 else bias+shift
            command = assets.dpad[0] if c.angle is None else c.angle+correction
            p = advance(p, command if contact is None else None, assets.sincos)
            now = field_pose(p)
            tick = Tick(c.f, now.xyz, now.facing, now.home, 1, generate=contact is None, before=old)
            steps.append(formation.attach(tick, p))
            if contact is None:
                if c.pin is not None:
                    errors.append(max(abs(pixel(v, scale)-m) for v, m in zip((p.x, p.z), c.pin)))
                if all(lo <= v <= hi for (lo, hi), v in zip(box, now.xyz, strict=True)):
                    contact = c.f
                    p = replace(p, running=False)
            if contact is not None and c.f == contact+fade:
                break
        else:
            raise Unresolved('west_tail_incomplete')
        if not errors or max(errors) > 3:
            raise Unresolved('west_pin_mismatch')
        if inspect_tail is not None:
            inspect_tail(model, lane, states, steps, contact)
        ends, _ = model.join(states, steps, now.xyz, ())
        if exit_states is not None:
            exit_states[lane] = ends
            result.append(dict(lane=lane, contact=contact, max_marker_error=max(errors)))
            continue
        widths = tail_widths(ends)
        if union(widths.values()) != union(s.bits for s in states.values()):
            raise Unresolved('lost_west_support')
        for a, d in sorted((a, d) for d, mask in widths.items() for a in numbers(mask)):
            result.append(dict(lane=lane, A=a, contact=contact, draws=d, end=a+d,
                               shift=shift, cut_shift=cut_shift, max_marker_error=max(errors),
                               marker_misses=sum(e > 0 for e in errors), markers=len(errors)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--margins', type=int, nargs='+', default=[48])
    parser.add_argument('--fade', type=int, choices=range(9), default=8)
    parser.add_argument('--vary-tail', action='store_true', help='also branch at f1317')
    args = parser.parse_args()
    args.run, args.review_wing, args.beam = KEY, False, 48
    if not 1 <= args.width <= args.beam or min(args.margins) < 0:
        parser.error('invalid search parameters')
    cv.setNumThreads(1)
    survey = Survey(args.rom, args.enc, args.dev)
    video, = args.videos.glob('*'+KEY+'*.mp4')
    frames = decode(args.videos, KEY)
    data = capture(args, survey, frames=frames)
    cues = read_cues(frames, range(RUN[KEY][1], len(frames)), PinReader(survey.assets, 'F06'))
    loads = MapLoads(args.rom).route(json.loads(LOADS.read_text()))

    def extend(model, rows, west, entry, box):
        shifts = range(-64, 65, 32) if args.vary_tail else (0,)
        return [row for shift in shifts for row in
                tail(model, rows, west, entry, box, cues, survey.assets, args.fade, shift)]

    links = []
    for margin in sorted(set(args.margins)):
        args.anchor = margin
        passage = solve(args, survey.assets, data, continue_west=extend)
        if not passage.get('exit'):
            raise Unresolved(f'empty_passage_{margin}')
        for row in passage['exit']:
            for load in loads['load_draws']:
                links.append(dict(**row, load=load, Z=row['end']+load, margin=margin))
    del frames
    route, points = markers(video, survey.reader)
    entries = sorted({r['Z'] for r in links})
    model = Slide(Tape(SEEDS[RUNS[KEY]], max(entries)+5000), *resources(args.rom, [7402])[7402],
                  load_behaviours(args.rom), motion=Motion(survey.assets), budget=16384)
    ticks, error = hall_walk(model, survey.assets, points)
    trials = forecast(model, ticks, entries)
    report = dict(video=RUNS[KEY], start=START, route=route, cuts=CUTS, dpad=DPAD, end=END,
                  marker_error=error, fade=args.fade, loads=loads, links=links, width=args.width,
                  ticks=[t.xyz for t in ticks], trials=trials, review_wing=False, certified=False)
    print('west to hall', sorted({(r['A'], r['contact'], r['draws'], r['Z']) for r in links}))
    print(len(trials), 'joint forecasts')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
