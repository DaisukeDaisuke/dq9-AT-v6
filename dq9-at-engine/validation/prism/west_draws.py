"""Audit the divergence of the two SaCQ forecasts after their common western AT."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import cv2 as cv

from field import RETENTION, Unresolved, crowded, length, project, sub
from field_slide import Edge, Support, merge
from map_load import MapLoads
from player.map_cues import PinReader, read_cues
from player.pin_motion import pixel
from reaction import load_behaviours
from run import resources
from shrine import numbers
from . import pin_passage, seeded_passage
from .first_hall import KEY, RUNS, Survey, decode, west_exit
from .pin_hall import tail


# Diagnostic selection from the unmodified results, not a seed or entry prior.
CUT = 1285
AT = 16129


def explain(model, field, t, at, edge):
    """Read the generator separately to separate its calls from later ones."""
    p = t.before
    held = sorted(a.held for a in field.actors)
    clock = field.clock + (t.true_ms if t.generate else 0)
    info = dict(f=t.pts, at=at, clock=clock, xyz=p.xyz, facing=p.facing, home=p.home,
                held=held, actors=[(a.born, a.held, a.pos, a.state) for a in field.actors])
    info['distance_to_home'] = length(sub(p.xyz, model.coords[p.home]))
    info['post_xyz'] = t.xyz
    # Read actual branch decisions, including a birth with no surviving slot.
    info['despawns'] = [dict(born=e.born, slot=e.slot, held=e.held, pos=e.pos, reason=e.reason,
                             margin=RETENTION-max(map(abs, sub(e.pos, t.xyz)))) for e in edge.despawns]
    info['B'] = at+edge.birth.b if edge.birth else None
    info['walking'] = []
    for actor in field.actors:
        if actor.state == 2:
            pos = model.travel(actor, t.ticks).pos
            info['walking'].append(dict(born=actor.born, pos=pos, dz=pos[2]-t.xyz[2],
                                        retained=not any(e.born == actor.born for e in edge.despawns)))
    (generated, bits), = model.generation(field, 1 << at, t)
    width = bits.bit_length()-1-at
    info['generation'] = width
    if not t.generate:
        return dict(info, reason='after_contact')
    if clock < 1000:
        return dict(info, reason='clock')
    if len(held) >= 12 or crowded(p.xyz, field.actors):
        return dict(info, reason='crowded')
    op = model.selector(p.xyz, p.facing, p.home, t.tod)
    options, mod = op.select(set(held)) if op else ((), False)
    if not options:
        return dict(info, reason='no_free_node')
    (n, _), = model.choices(1 << at, options, mod)
    pos = project(p.xyz, model.coords[p.home], model.coords[n])
    info.update(options=options, fallback=mod, node=n, point=pos)
    if pos is None:
        return dict(info, reason='projection')
    if length(sub(pos, p.xyz)) < 14336:
        return dict(info, reason='player_distance')
    blockers = [a.born for a in field.actors if all(abs(d) <= limit for d, limit in
                zip(sub(pos, a.pos), (12288, 20480, 12288), strict=True))]
    if blockers:
        return dict(info, reason='blocked', blockers=blockers)
    if not generated.clock:
        return dict(info, reason='birth')
    return dict(info, reason='group_wait' if width > mod else 'no_group')


def trace(model, states, ticks):
    rows = {f: Support(1 << AT, (Edge(node, 1 << AT),))
            for f, node in states.items() if node.bits >> AT & 1}
    if not rows:
        return []
    events = []
    for t in ticks:
        following = defaultdict(list)
        variants = []
        for state, node in rows.items():
            for child, edge in model.transitions(state, node, t, {}):
                following[child].append(edge)
                for at in numbers(edge.mask >> edge.width):
                    info = explain(model, state, t, at, edge)
                    info.update(after=at+edge.width, other=edge.width-info['generation'])
                    if info not in variants:
                        variants.append(info)
        if not variants:
            raise Unresolved('empty_west_trace')
        events.append(variants)
        rows = {state: merge(edges) for state, edges in following.items()}
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    survey = Survey(args.rom, args.enc, args.dev)
    frames = decode(args.videos, KEY)
    opts = argparse.Namespace(**vars(args), run=KEY, width=16, beam=48, anchor=48, review_wing=False)
    data = pin_passage.capture(opts, survey, frames=frames)
    cues = read_cues(frames, range(CUT, len(frames)), PinReader(survey.assets, 'F06'))
    traces, controls, examples = {}, [], {}
    pins = {c.f: c.pin for c in cues if c.pin and CUT < c.f <= 1349}
    scale = survey.assets.configs['F06']['scale']

    def record(model, lane, states, ticks, contact):
        events = trace(model, states, ticks)
        if events:
            traces[f'{method}:{lane}'] = dict(contact=contact, events=events)

    def pinned(model, rows, west, entry, box):
        # Vary only the last latched command's bias and the next correction
        # block. Keep every earlier field state and support graph intact.
        def compare(model, lane, states, ticks, contact):
            pred = {t.pts: tuple(pixel(x, scale) for x in t.xyz[::2]) for t in ticks}
            if not pins.keys() <= pred.keys():
                raise Unresolved('missing_tail_pin')
            errors[lane] = [f for f, pin in pins.items() if pred[f] != pin]
            if (lane, cut_shift, shift) in {(2, 32, 0), (7, 64, -32), (7, 64, 0)}:
                examples[lane, cut_shift, shift] = dict(events=trace(model, states, ticks),
                                                       contact=contact, pixels=[pred[f] for f in pins])

        for cut_shift in range(-64, 65, 32):
            for shift in range(-64, 65, 32):
                errors = {}
                links = tail(model, rows, west, entry, box, cues, survey.assets, 8,
                             shift, inspect_tail=compare, cut_shift=cut_shift)
                for row in links:
                    if row['A'] == AT:
                        controls.append(dict(**row, pixel_misses=errors[row['lane']]))
        return tail(model, rows, west, entry, box, cues, survey.assets, 8, inspect_tail=record)

    method = 'pin'
    new = pin_passage.solve(opts, survey.assets, data, continue_west=pinned)
    links = {('pin:'+str(r['lane']), r['contact'], r['draws']) for r in new['exit'] if r['A'] == AT}
    method = 'old'
    _, fields = survey.read(KEY, frames)
    atlas = MapLoads(args.rom)

    def old(model, rows, walks, cut, box):
        return west_exit(model, rows, walks, cut, box, fields['F06'], survey.assets, 8,
                         inspect_tail=record)

    options = argparse.Namespace(lower=605, width=20000, west_end=540, bias=(-64, 0, 64),
                                 marker=3, delta=(33,), tod=1, fade=8, budget=16384,
                                 anchor=48, geometry='all', short_touch=True, uncollected=False)
    legacy = seeded_passage.solve(resources(args.rom, [20005, 20006]), atlas,
                                   load_behaviours(args.rom), survey, KEY, fields, options,
                                   continue_west=old)
    links.update(('old:'+str(i), f, d) for a, i, f, d, end in legacy['exit'] if a == AT)
    actual = {(key, value['contact'], r['after']-AT) for key, value in traces.items()
              for r in value['events'][-1]}
    if actual != links or not all(any(key.startswith(m+':') for key in traces) for m in ('old', 'pin')):
        raise AssertionError('per-update trace differs from connected DAG')
    print(sorted(links))
    for value in traces.values():
        post = {variants[0]['f']: variants[0]['post_xyz'] for variants in value['events']}
        value['pixel_misses'] = [f for f, pin in pins.items() if f in post and
                                 tuple(pixel(x, scale) for x in post[f][::2]) != pin]
        value['x_cross'] = next((f for f, xyz in post.items() if pixel(xyz[0], scale) == -2), None)
    for (lane, cut_shift, shift), example in examples.items():
        row, = (r for r in controls if (r['lane'], r['cut_shift'], r['shift']) == (lane, cut_shift, shift))
        if {e['after'] for e in example['events'][-1]} != {row['end']}:
            raise AssertionError('unexpected counterfactual support')
    if examples[7, 64, -32]['pixels'] != examples[7, 64, 0]['pixels']:
        raise AssertionError('not the same marker sequence')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(video=RUNS[KEY], cut=CUT, at=AT, pins=pins,
                                        traces=traces, controls=controls,
                                        examples={str(k): v for k, v in examples.items()}),
                                    separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
