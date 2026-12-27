"""First M03 -> F05 -> F06 video cuts on user-specified numbered AT tapes.

The window, capture-to-update conversion and handoff are hypotheses. Never
assign a seed to an unlisted recording. No lookahead from the shrine.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import cv2 as cv

from field import Field, Unresolved
from field_slide import Edge, Slide, Support, merge
from map_load import MapLoads
from micro_slide import interpretations
from player.movement import Motion
from reaction import load_behaviours
from relative_field import clock_cells
from run import resources, union
from shrine import Tape, numbers
from vision.titles import Titles, load_font
from .route_video import RIGHT_EDGE, measure, samples
from .first_relative import marker_error, start
from .first_walk import DEV, Survey, decode, movement_samples
from .micro import observations

# AGENTS.md. Keys are the exact recording IDs, not substring matches.
SEEDS = {'SaCQBpX6PDA': 0x32741, 'Qi6UnPUTap8': 0x3276c, '_xFMGe-sMAA': 0x32741}
RUNS = {key: video for key in DEV for video in SEEDS if key in video}


def route_floor(rom, video, key, atlas):
    """Only use pre-clip evidence. Successful loads and common origin assumed."""
    end = DEV[key]-24
    frames = samples(video, end)
    if key == 'SaCQ':
        # The reviewed ledger extends past the first visit. Only pass the
        # prefix; no evidence about either of the fields to be solved.
        report = measure(rom, frames, end, prefix=True)
        return report['rows'][-1]['with_loads'], report['rows']
    reader = Titles(load_font(rom), {r['key']: r['name'] for r in atlas.maps.values()})
    runs = []
    for pts, band in frames:
        result = reader.read(band, right_edge=RIGHT_EDGE)
        if result:
            if not runs or runs[-1]['title'] != result['title']:
                runs.append(dict(pts=pts, title=result['title'], keys=result['keys'], hits=0))
            runs[-1]['hits'] += 1
    first = next(i for i, r in enumerate(runs) if 'F01' in r['keys'])
    previous = runs[first]['title']
    ledger = []
    lower = 0
    for r in runs[first+1:]:
        if r['hits'] < 2 or r['title'] == previous:
            continue
        previous = r['title']
        # A shared title may include rooms and exterior; never pick the most
        # expensive member. Do not charge any battle or unrecognised cut.
        cost = min(min(atlas.load(k).draws) for k in r['keys'])
        lower += cost
        ledger.append(dict(**r, cost=cost, lower=lower))
    return lower, ledger


def bits_of(rows):
    return union(n.bits for states in rows.values() for n in states.values())


def summary(bits):
    return dict(count=bits.bit_count(), values=list(numbers(bits)) if bits.bit_count() <= 32 else None)


def traces(rows, limit=32):
    """One full witness per distinct A when small. Widths are read on the same path."""
    wanted = bits_of(rows)
    if wanted.bit_count() > limit:
        return []
    out = []
    for bias, states in rows.items():
        for state, root in states.items():
            for a in numbers(root.bits & wanted):
                wanted ^= 1 << a
                cursor = a
                node = root
                seen = {actor.born: actor.tracks for actor in state.actors if actor.tracks}
                events = []
                crossing = None
                while node.edges:
                    if node.boundary is not None:
                        for actor in node.boundary.actors:
                            if actor.tracks:
                                seen.setdefault(actor.born, actor.tracks)
                    e = next(e for e in node.edges if (e.mask >> cursor) & 1)
                    cursor -= e.width
                    if e.birth is not None:
                        b = e.birth
                        events.append((b.born, cursor+b.b, b.group, seen.get(b.born, ())))
                    if isinstance(e.parent, Transfer):
                        crossing = dict(east_end=cursor, load=e.width, west_entry=cursor+e.width,
                                        east_bias=e.parent.bias)
                    node = e.parent
                out.append(dict(A=a, Z=cursor, bias=bias, transfer=crossing,
                                births=list(reversed(events))))
    return sorted(out, key=lambda r: r['A'])


@dataclass(eq=False, frozen=True, slots=True)
class Transfer(Support):
    bias: int = 0
    source: str = 'F05'


def birth_support(rows, observed):
    """All possible birth times per local track and terminal A, not just one witness.

    The model stores tracks on the cut *after* observing, not the original
    birth edges. Traverse only supported incoming edges and stop at the load.
    """
    live = defaultdict(int)
    result = defaultdict(lambda: defaultdict(set))
    stack = []

    def record(state, mask):
        for actor in state.actors:
            for track in actor.tracks:
                for a in numbers(mask):
                    result[a][track].add(actor.born)

    for states in rows.values():
        for state, node in states.items():
            record(state, node.bits)
            stack.append((node, 0, node.bits))
    while stack:
        node, age, wanted = stack.pop()
        wanted &= ~live[node, age]
        if not wanted or isinstance(node, Transfer):
            continue
        live[node, age] |= wanted
        if node.boundary is not None:
            record(node.boundary, wanted)
        for e in node.edges:
            mask = wanted & (e.mask << age)
            if mask:
                stack.append((e.parent, age+e.width, mask))
    if any(set(result[a]) != set(observed) for a in numbers(bits_of(rows))):
        raise RuntimeError('missing observation support')
    return {a: {i: sorted(times) for i, times in items.items()} for a, items in result.items()}


def handoff(model, rows, loads, *, source='F05'):
    # Keep a distinct edge for each source path and load width. The source
    # graph has already advanced to contact plus the modeled old-actor tail.
    edges = []
    for bias, states in rows.items():
        for parent in states.values():
            origin = Transfer(parent.bits, (Edge(parent, parent.bits),), bias=bias, source=source)
            for d in loads:
                edges.append(Edge(origin, model.shift(parent.bits, d), d))
    return merge(edges)


def update(model, parents, ticks, options):
    incoming = defaultdict(list)
    for sights in options:
        end, _ = model.join(parents, ticks, ticks[-1].xyz, sights)
        for f, node in end.items():
            incoming[f].append(Edge(node, node.bits))
    if len(incoming) > model.budget:
        raise Unresolved('branch_budget')
    return {f: merge(edges) for f, edges in incoming.items()}


def leg(model, samples, assets, name, entry, origin, exit_box, args):
    east = name == 'F05'
    samples, anchor = movement_samples(samples, args.short_touch)
    first = samples[0].f
    length = len(samples)-1 if east else args.west_end + anchor-first
    if len(samples) <= length:
        raise Unresolved('short_passage')
    delta = [args.delta[i % len(args.delta)] for i in range(length+1)]
    cells = clock_cells(model.groups, delta)
    walks = {b: start(model, entry) for b in args.bias}
    rows = {b: {Field(clock=c): origin for c, _ in cells} for b in walks}
    pending = defaultdict(list)
    contacts, track = {}, {}
    cuts = []
    dpad = assets.dpad[2 if east else 0]
    checkpoints = {k+anchor-first for k in (90, 360, 540)} | {length}
    for i, row in enumerate(samples[:length+1]):
        flush = i in checkpoints or bool(row.spots)
        for bias in list(rows):
            if bias in contacts and row.f > contacts[bias]+args.fade:
                continue
            walk = walks[bias]
            goal = row.angle
            tick = walk.step(model, row.f, dpad if goal is None else goal,
                             bias if goal is not None else 0, None, None, 0)
            ms = delta[i]
            if bias in contacts:
                walk.goal = None
            pending[bias].append(replace(tick, true_ms=ms, effective_ms=ms, tod=args.tod,
                                         generate=bias not in contacts))
            err = marker_error(row, walk.xyz, assets.configs[name])
            if err is not None and err > args.marker:
                del rows[bias]
                continue
            if bias not in contacts and all(lo <= x <= hi for x, (lo, hi) in zip(walk.xyz, exit_box)):
                if not east:
                    raise Unresolved('west_cut_after_exit')
                contacts[bias] = row.f
                flush = True
            if bias in contacts and row.f == contacts[bias]+args.fade:
                flush = True
        if not flush and rows:
            continue
        obs = observations(dict(f=row.f, spots=row.spots), track, args.anchor, args.geometry)
        choices = interpretations([obs], row.f, model.budget)
        for bias in list(rows):
            if not pending[bias]:
                if obs:
                    raise Unresolved('sighting_after_old_tail')
                continue
            states = update(model, rows[bias], pending[bias], choices)
            if states:
                rows[bias] = states
            else:
                del rows[bias]
        pending.clear()
        bits = bits_of(rows)
        cut = dict(f=row.f, observed=[(s.track, s.species) for s in obs],
                   bias=sorted(rows), states=sum(map(len, rows.values())), **summary(bits))
        if i in checkpoints:
            cut['bits'] = hex(bits)
        if not east and (i in checkpoints or bits.bit_count() == 1):
            cut['paths'] = traces(rows)
        cuts.append(cut)
        if not rows:
            break
    if east and any(b not in contacts or contacts[b]+args.fade > samples[-1].f for b in rows):
        raise Unresolved('incomplete_exit_or_fade')
    support = birth_support(rows, track.values()) if not east and bits_of(rows).bit_count() <= 100 else None
    singleton = next((dict(f=c['f'], A=c['values'][0]) for c in cuts if c['count'] == 1), None)
    return rows, walks, dict(status='SUPPORTED' if rows else 'CONTRADICTION', first=first,
                      entry=entry, cuts=cuts, contacts=contacts, final=summary(bits_of(rows)),
                      first_singleton=singleton, unique_in_model=bits_of(rows).bit_count() == 1,
                      birth_support=support, tracks=[(i, *key) for key, i in track.items()])


def solve(maps, atlas, rules, survey, key, fields, args, *, continue_west=None):
    lower = args.lower
    tape = Tape(SEEDS[RUNS[key]], lower+args.width+15*sum(map(len, fields.values()))+100)
    root = Support(((1 << args.width)-1) << lower)
    motion = Motion(survey.assets)
    result = dict(seed=hex(SEEDS[RUNS[key]]), video=RUNS[key], start=DEV[key]-24,
                  window=[lower, lower+args.width-1], certified=False)
    for zone, src, name, dest in [(20005, 'M03', 'F05', 'F06'), (20006, 'F05', 'F06', 'D04')]:
        entry, = [e for e in survey.assets.entries[name] if e['source'] == src]
        model = Slide(tape, *maps[zone], rules, motion=motion, budget=args.budget)
        box = atlas.walk_edges[name+'>'+dest]['exit_box_q12']
        try:
            rows, walks, info = leg(model, fields[name], survey.assets, name, entry, root, box, args)
        except Unresolved as e:
            result[name] = dict(status='UNRESOLVED', reason=str(e))
            break
        result[name] = info
        if not rows:
            break
        if name == 'F05':
            loads = atlas.load('F06', uncollected=args.uncollected).draws
            root = handoff(model, rows, loads)
            result['handoff'] = dict(loads=loads, bits=hex(root.bits), **summary(root.bits))
        elif continue_west is not None:
            result['exit'] = continue_west(model, rows, walks, info['cuts'][-1]['f'], box)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--run', required=True, choices=RUNS)
    p.add_argument('--lower', type=int, help='explicit cached floor; default: measure the same recording')
    p.add_argument('--width', default=20000, type=int)
    p.add_argument('--west-end', default=540, type=int)
    p.add_argument('--fade', default=8, type=int)
    p.add_argument('--anchor', default=48, type=int)
    p.add_argument('--marker', default=3, type=float)
    p.add_argument('--bias', type=int, nargs='+', default=[-64, 0, 64])
    p.add_argument('--delta', type=int, nargs='+', default=[33])
    p.add_argument('--tod', type=int, choices=(0, 1), default=1)
    p.add_argument('--geometry', choices=('all', 'first'), default='all')
    p.add_argument('--budget', type=int, default=16384)
    p.add_argument('--uncollected', action='store_true')
    p.add_argument('--short-touch', action='store_true', help='include a preceding short blue gesture')
    args = p.parse_args()
    if (min(args.fade, args.anchor, args.marker, args.lower or 0, args.west_end) < 0
            or min(args.width, args.budget) < 1 or not 0 < min(args.delta) <= max(args.delta) <= 50):
        p.error('invalid domain')
    key = args.run
    video, = args.videos.glob('*'+key+'*.mp4')
    if not video.stem.endswith('['+RUNS[key]+']'):
        p.error('unexpected video ID')
    cv.setNumThreads(1)
    atlas = MapLoads(args.rom)
    ledger = None
    if args.lower is None:
        args.lower, ledger = route_floor(args.rom, video, key, atlas)
    start_time = time.perf_counter()
    survey = Survey(args.rom, args.enc, args.dev)
    transitions, fields = survey.read(key, decode(args.videos, key))
    if [k for k, f in transitions[:3]] != ['M03','F05','F06']:
        p.error('unidentified route')
    maps = resources(args.rom, [20005, 20006])
    for _, groups in maps.values():
        for g in groups:
            if survey.db[g['id']] != tuple(s for s, n in g['entries'] for _ in range(n)):
                p.error('encounter table mismatch')
    rules = load_behaviours(args.rom)
    prepared = time.perf_counter()
    result = solve(maps, atlas, rules, survey, key, fields, args)
    result.update(options=vars(args), transitions=transitions, ledger=ledger, elapsed_s=time.perf_counter()-start_time,
                  solver_s=time.perf_counter()-prepared)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, default=str, ensure_ascii=False))
    for name in ('F05', 'F06'):
        if name in result:
            print(key, name, result[name].get('final', result[name]))


if __name__ == '__main__':
    main()
