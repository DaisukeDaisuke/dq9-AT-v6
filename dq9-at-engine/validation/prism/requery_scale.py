"""Scale the west-cut occupancy query, not the forward AT search.

Use a fresh F06 entry and truncate both screens before trajectory inference.
The last cut can also be withheld while keeping the same physical inputs.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import cv2 as cv

from field_slide import Slide, Support, feedback
from map_load import MapLoads
from micro_slide import preimages
from player.movement import Motion
from reaction import load_behaviours
from run import resources
from shrine import Tape, numbers
from .auto_passage import decode, recording
from .edge_axes import EdgeAxes
from .first_walk import Survey
from .pin_passage import field_inputs, leg
from .requery import review, sweep
from .seeded_passage import bits_of


def measure(rows, depth, bits):
    table = defaultdict(lambda: defaultdict(int))

    def collect(level, lane, state, mask, domain):
        table[level][frozenset(a.held for a in state.actors)] |= mask
        return domain

    back, stats = sweep(rows, depth, collect, current=bits)
    if back != bits:
        raise AssertionError('incomplete projection')
    return table, stats


def benchmark(rows, depth):
    bits = bits_of(rows)
    values = list(numbers(bits))
    full, _ = measure(rows, depth, bits)
    results = []
    for n in sorted({1, 64, 1024, 5000, 20000, len(values)}):
        if n > len(values):
            continue
        selected = sum(1 << values[i*len(values)//n] for i in range(n))
        times = []
        for _ in range(3):
            part, stats = measure(rows, depth, selected)
            times.append(stats.pop('seconds'))
            for level, group in full.items():
                if part[level] != {k: b & selected for k, b in group.items() if b & selected}:
                    raise AssertionError('conditioning changed occupancy')
        results.append(dict(candidates=n, median_seconds=median(times), **stats))
    # Independent scalar checks only on a bounded sample, on the same DAG.
    sample = values[::max(1, len(values)//16)][:16]
    for a in sample:
        hist = preimages(rows, depth, 1<<a, 500_000)
        for level in range(1, depth+1):
            ref = {frozenset(m.held for m in s.actors) for lane, s in hist[level]}
            if ref != {k for k, b in full[level].items() if b >> a & 1}:
                raise AssertionError('disagrees with single-AT preimage')
    return dict(scale=results, checked=len(sample)*depth)


def previous(model, rows, node_id):
    # Unlike sweep(), label this control with the AT at the PREVIOUS cut.
    yes = no = linked = 0
    for states in rows.values():
        for field, bits in feedback(states).items():
            holders = [a for a in field.actors if model.nodes[a.held]['id'] == node_id]
            if holders:
                yes |= bits
                if any(a.tracks for a in holders):
                    linked |= bits
            else:
                no |= bits
    return yes, no, linked


def compare(model, before, after, node_id):
    yes, no, linked = previous(model, before, node_id)
    y, n, known = previous(model, after, node_id)
    if y & ~yes or n & ~no:
        raise AssertionError('observation introduced unsupported predecessors')

    def counts(a, b, seen):
        return dict(total=(a|b).bit_count(), occupied=(a & ~b).bit_count(),
                    vacant=(b & ~a).bit_count(), either=(a & b).bit_count(),
                    holder_already_tracked=seen.bit_count())
    return dict(node=node_id, without=counts(yes, no, linked), with_image=counts(y, n, known),
                either_to_occupied=(yes & no & y & ~n).bit_count(),
                either_to_vacant=(yes & no & n & ~y).bit_count(),
                terminal=[bits_of(rows).bit_count() for rows in (before, after)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'dev', 'video', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--cuts', type=int, nargs='+', required=True)
    p.add_argument('--withhold', type=int, nargs=2, metavar=('CUT', 'NODE'))
    args = p.parse_args()
    args.width, args.beam, args.anchor = 8, 48, 48
    cv.setNumThreads(1)
    key, seed = recording(args.video, None)
    if seed is None or min(args.cuts) < 0 or (args.withhold and args.withhold[0] not in args.cuts):
        p.error('expected supplied seed and valid cuts')
    survey = Survey(args.rom, args.enc, args.dev)
    assets = survey.assets
    entry, = (e for e in assets.entries['F06'] if e['source'] == 'F05')
    box = MapLoads(args.rom).walk_edges['F06>D04']['exit_box_q12']
    data = resources(args.rom, [20006])[20006]
    rules = load_behaviours(args.rom)
    frames = decode(args.video, args.start, args.start+max(args.cuts)//30+1)
    result = []
    for f in args.cuts:
        clip = frames[:f+1]
        _, fields = survey.read(key, clip, read_player=False, selected=('F06',))
        cues, spots = field_inputs(survey, clip, fields, f)['F06']
        model = Slide(Tape(seed, 80000), *data, rules, motion=Motion(assets), budget=16384)

        def solve(points):
            axes = EdgeAxes(clip[:,:,256:], points)
            rows, report, _ = leg(args, model, cues, points, assets, 'F06', entry,
                                  Support((1<<60000)-1), box, dag_edge=True, axes=axes)
            if not rows or report['cuts'][-1]['f'] != f:
                raise ValueError('no supported terminal cut')
            return rows, report, axes

        rows, report, axes = solve(spots)
        depth = len(report['cuts'])
        record = dict(f=f, depth=depth, **benchmark(rows, depth),
                      review=review(model, rows, report, spots, axes, args.anchor))
        if args.withhold and f == args.withhold[0]:
            if f not in spots or depth < 2:
                p.error('withhold a final sighting with a preceding cut')
            other, control, _ = solve({t: ss for t, ss in spots.items() if t != f})
            if report['paths'] != control['paths'] or report['cuts'][:-1] != control['cuts'][:-1]:
                raise AssertionError('changed the prefix')
            record['previous'] = dict(f=report['cuts'][-2]['f'],
                                      evidence=[(s['x'], s['y'], s['bound']) for s in spots[f]],
                                      **compare(model, other, rows, args.withhold[1]))
        print(f, record['scale'][-1], record.get('previous', ''), flush=True)
        result.append(record)
    args.out.write_text(json.dumps(dict(video=args.video.name, start=args.start, cuts=result), indent=2)+'\n')


if __name__ == '__main__':
    main()
