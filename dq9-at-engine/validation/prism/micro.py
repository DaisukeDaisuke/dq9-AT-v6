"""Replay a named F05 -> F06 passage. All lane parameters are hypotheses.

Re-read both screens, not review labels. No oracle, fitted path, clock or AT.
The 30 Hz update schedule, stationary terrain, touches, registration, camera,
strength, lack of pickup calls and the reliability of PRISM are NOT proofs.
"""
import argparse
from dataclasses import dataclass, replace
from itertools import islice, product
import json
from math import ceil, floor
from pathlib import Path
import subprocess
import time

import cv2 as cv
import numpy as np

from field import Pose, Tick, Unresolved, holds
from field_slide import Slide
from live import Route
from micro_slide import MicroSlide, Observation, Segment, by_lane, interpretations
from player.approach import direction, route
from player.movement import Motion, State, TAU, q
from player.node_domains import Q
from reaction import load_behaviours
from rom.rom_assets import Assets
from rta_node_input import register
from run import resources, union
from shrine import Tape, numbers
from vision.titles import load_font
from .route_video import RIGHT_EDGE
from .binding import Binding
from .confirm import Confirm
from .observer import Observer, dictionary
from .palettes import read_colours, tables
from .revisit import DEV, PASSES, train_frames


def screens(folder, tag, end):
    key, start, _, _, w, length = PASSES[tag]
    if not 0 <= end < 6*length:
        raise ValueError('end outside the west passage')
    video, = folder.glob('*'+key+'*.mp4')
    # Keep exactly the same 30 Hz sampling origin as PRISM. Include the first
    # touch if it precedes the title. Do not integrate across the transition.
    offset = 6*w-15
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-threads', '2', '-i', str(video),
           '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30,'
           f'trim=start_frame={offset}', '-frames:v', str(end+16),
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    data = subprocess.check_output(cmd)
    return np.frombuffer(data, np.uint8).reshape(end+16, 192, 512, 3)


FREE = (-100*Q, 100*Q, -100*Q, 100*Q)


def observations(row, names, margin, geometry):
    # A colour maximum is not a foot. Intervals include a displacement of
    # the anchor from that maximum as well as uncertain px/world scales.
    def interval(delta, scales):
        xs = [v/s for v, s in product((delta-margin, delta+margin), scales)]
        return floor(min(xs)*Q), ceil(max(xs)*Q)
    result = []
    for s in row['spots']:
        if not s['bound']:
            continue
        name = names.setdefault((s['id'], s['segment']), len(names)+1)
        if geometry == 'first' and row['f'] != s['segment']:
            # Still require survival, correspondence and a compatible species
            # read. Do not extrapolate a stationary camera across the track.
            result.append(Observation(name, tuple(s['bound']), FREE))
        else:
            x, z = interval(s['x']-128, (10, 23)), interval(s['y']+12-110, (6, 17))
            result.append(Observation(name, tuple(s['bound']), x+z, (s['x']-margin, s['x']+margin)))
    return tuple(result)


@dataclass
class Walk:
    state: State
    home: int
    height: int
    goal: int | None = None
    compatible: bool = True

    @property
    def xyz(self):
        return self.state.x, self.height, self.state.z

    def step(self, model, f, angle, bias, marker, cfg, tolerance):
        tick = self.command(model, f, (angle+bias) % TAU)
        if marker:
            x, z = [o+q(v, cfg['scale']) for o, v in zip(cfg['origin'], self.xyz[::2])]
            dx, dz = marker['shift']
            self.compatible &= any(max(abs(mx-dx-x), abs(mz-dz-z)) <= tolerance
                                   for mx, mz, _ in marker['markers'])
        return tick

    def command(self, model, f, goal, *, ticks=2, ms=33):
        """Latch a known command. None is explicit release, not a missing ray."""
        before = Pose(self.xyz, model.target_facing(self.state.yaw), self.home)
        self.state = model.motion.step(self.state, self.goal, ticks)
        self.goal = goal
        self.home = holds(model.nodes, self.xyz, self.home, 'global')
        return Tick(f, self.xyz, model.target_facing(self.state.yaw), self.home, 1,
                    true_ms=ms, effective_ms=ms, ticks=ticks, before=before)


def diagnose(model, previous, segments, f, obs):
    """Change just the final evidence. A rescue is not an accepted history."""
    viable = [lane for lane, part in segments.items() if part.marker_ok]
    if not viable:
        return {'marker_compatible': 0}

    def possible(frame):
        try:
            options = interpretations([frame], f, model.budget)
            for lane in viable:
                part = segments[lane]
                for sights in options:
                    if model.join(previous[lane], part.ticks, part.xyz, sights)[0]:
                        return True
            return False
        except Unresolved:
            return None

    return dict(marker_compatible=len(viable), omit_frame=possible(()),
                omit_position=possible([replace(o, relative=FREE, span=()) for o in obs]),
                break_link=possible([replace(o, track=10**9+o.track) for o in obs]))


def report(dag, previous, timings, obs):
    history = dag.feedback()
    prior = by_lane(history[-2])
    entry = by_lane(history[0])
    decision = dag.decision()
    decision.update(observations=[(o.track, o.species) for o in obs],
                    before_A=previous.bit_count(), previous_A=union(prior.values()).bit_count(),
                    entry_Z=union(entry.values()).bit_count(),
                    yaw_bias=sorted({i[0] for i in entry}), clock_ms=sorted({i[1] for i in entry}),
                    elapsed_s=round(time.perf_counter()-timings, 3))
    return decision


def solve(model, entry, cfg, reference, frames, observer, bits, args, reader):
    tic = time.perf_counter()
    confirm, bind = Confirm(), Binding()
    x, height, z = entry['xyz']
    home = holds(model.nodes, entry['xyz'], None, 'global')
    walks = {b: Walk(State(x, z, entry['yaw_signed'] % TAU, 0), home, height) for b in args.bias}
    # A lane has ONE switch time across the entire passage, not independent
    # day/night choices per draw. Default: constant night or constant day.
    switches = args.night_at if args.night_at is not None else (-15, args.end+1)
    lanes = {(b, ms, at): (bits, ms) for b, ms, at in product(walks, args.clock, switches)}
    dag = MicroSlide(model, lanes)
    pending = {bias: [] for bias in walks}
    reports, tracks = [], {}
    failure = None
    first = None
    field_evidence = None
    for f, image in enumerate(frames, -15):
        bottom = image[:, 256:]
        if field_evidence is None and f >= 0 and f % 5 == 0:
            key, _ = reader.locate(image[:, :256], bottom, right_edge=RIGHT_EDGE)
            if key == 'F06':
                field_evidence = dict(f=f, map=key, **reader.title)
            elif key not in (None, 'dark'):
                raise Unresolved(f'unexpected_map_{key}_at_{f}')
        obs = ()
        if f >= 0 and f % 3 == 0:
            row = bind.step(confirm.step(bottom, observer.step(f, bottom)))
            if not args.no_monsters:
                obs = observations(row, tracks, args.anchor_px, args.geometry)
        angle = direction(bottom)
        if angle is None:
            if first is not None or obs:
                raise Unresolved(f'missing_touch_at_{f}')
            continue
        if first is None:
            first = f
        marker = register(image[:, :256], reference) if f >= 0 and f % 5 == 0 else None
        if marker and not marker['markers']:
            marker = None
        for bias, walk in walks.items():
            pending[bias].append(walk.step(model, f, angle, bias, marker, cfg, args.marker_px))
        if not obs and f != args.end:
            continue
        if field_evidence is None:
            raise Unresolved('F06_not_confirmed_by_cut')
        old = dag.bits
        segments = {}
        for lane in dag.rows:
            bias, _, at = lane
            key = bias, at
            if key not in segments:
                walk = walks[bias]
                ticks = tuple(replace(t, tod=0) if t.pts >= at else t for t in pending[bias])
                segments[key] = Segment(ticks, walk.xyz, walk.compatible)
        previous = dag.rows
        batch = {k: segments[k[0], k[2]] for k in previous}
        dag.update(f, batch, [obs])
        reports.append(report(dag, old, tic, obs))
        if not dag.rows:
            failure = diagnose(model, previous, batch, f, obs)
            break
        for ts in pending.values():
            ts.clear()
    if not reports:
        raise Unresolved('missing_touch')
    history = dag.feedback()
    retrospective = []
    for i, cut in enumerate(history[1:]):
        supported = by_lane(cut)
        poses = {dag.poses[i][k] for k in supported}
        retrospective.append(dict(f=dag.times[i], distinct_A=union(supported.values()).bit_count(),
                                  lanes=len(supported), distinct_poses=len(poses),
                                  poses_q12=sorted(poses)))
    return dict(first_touch=first, field_evidence=field_evidence,
                decision=dag.decision(), cuts=reports, failure_probe=failure,
                links=[dict(track=i, prism_id=k, segment=f) for (k, f), i in tracks.items()],
                supported_at_end=retrospective, current_bits=hex(dag.bits),
                entry_by_lane=[(lane, hex(mask)) for lane, mask in by_lane(history[0]).items()],
                examples=[dag.explain(a) for a in islice(numbers(dag.bits), 2)],
                stats=dict(model.stats), solver_s=round(time.perf_counter()-tic, 3))


def entry_domain(lo, hi, route=None):
    """Intersect a diagnostic absolute window with the floor BEFORE creating lanes."""
    lower = max(lo, route['lower']) if route is not None else lo
    if lower > hi:
        raise Unresolved('window_below_route_floor')
    return ((1 << (hi-lower+1))-1) << lower


def route_prior(args, tag):
    from route_floor import analyze

    data = json.loads(args.route_ledger.read_text(encoding='utf-8'))
    run, start, _, _, west, _ = PASSES[tag]
    video, = args.videos.glob('*'+run+'*.mp4')
    # Same convention as examples/route-evidence.json. Never carry a bound
    # from a different recording, even if it happens to share the seed.
    video_id = video.stem.rsplit('[', 1)[-1].removesuffix(']')
    seed = data['seed']
    if data['origin'] != video_id+'-new-game' or args.seed != (int(seed, 0) if isinstance(seed, str) else seed):
        raise ValueError('route origin or seed does not match the passage')
    if not (0 <= data['start'] < data['end'] <= start+(6*west-15)/30):
        raise ValueError('route evidence overlaps the F06 input')
    if not data['episodes'] or data['episodes'][0]['zone'] != 20001:
        raise ValueError('expected a route starting at first Wollo entry')
    # common_gain also evaluates the latest initial cursor. Extra tape is
    # read capacity only, not an upper bound on route consumption.
    return analyze(args.rom, data, tape_cap=args.hi+data['initial'][1]+1024)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--passes', default=''.join(PASSES))
    p.add_argument('--seed', type=lambda x: int(x, 0), required=True)
    p.add_argument('--lo', type=int, default=0)
    p.add_argument('--hi', type=int, required=True, help='inclusive diagnostic upper endpoint, not the Wollo cap')
    p.add_argument('--route-ledger', type=Path, help='reviewed first-Wollo to pre-passage ledger; one pass only')
    p.add_argument('--end', type=int, default=150, help='inclusive 30 Hz index from west window')
    p.add_argument('--clock', type=int, nargs='+', default=list(range(0, 1000, 100)))
    p.add_argument('--bias', type=int, nargs='+', default=[-256, 0, 256])
    p.add_argument('--night-at', type=int, nargs='+',
                   help='alternative first night frames, replacing the two constant-table cases')
    p.add_argument('--marker-px', type=float, default=4)
    p.add_argument('--anchor-px', type=int, default=32)
    p.add_argument('--geometry', choices=('all', 'first'), default='all',
                   help='use position on every sight or only on the first sight per segment')
    p.add_argument('--no-monsters', action='store_true', help='ablation: keep only player evidence')
    args = p.parse_args()
    if not 0 <= args.lo <= args.hi or args.marker_px < 0 or args.anchor_px < 0:
        p.error('invalid AT range or projection allowances')
    if args.route_ledger and len(args.passes) != 1:
        p.error('--route-ledger requires one passage in --passes')
    prior = route_prior(args, args.passes) if args.route_ledger else None
    cv.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    db = tables(args.enc)
    pixels = read_colours(args.rom, set().union(*db.values()))
    assets = Assets(args.rom)
    entry = route(args.rom, assets)['F06']
    cfg = assets.configs['F06']
    reader = Route(assets, load_font(args.rom))
    reference = reader.maps['F06']
    nodes, groups = resources(args.rom, [20006])[20006]
    for g in groups:
        if db[g['id']] != tuple(s for s, w in g['entries'] for _ in range(w)):
            raise ValueError('ROM and palette encounter tables differ')
    rules = load_behaviours(args.rom)
    tape = Tape(args.seed, args.hi+15*(args.end+16))
    cache = {}
    for tag in args.passes:
        run = PASSES[tag][0]
        if run not in cache:
            keys = tuple(k for k in DEV if k != run)
            cache[run] = dictionary(pixels, train_frames(args.dev, keys))
        obs = Observer('W', db, cache[run])
        try:
            bits = entry_domain(args.lo, args.hi, prior)
            model = Slide(tape, nodes, groups, rules, motion=Motion(assets))
            frames = screens(args.videos, tag, args.end)
            result = solve(model, entry, cfg, reference, frames, obs, bits, args, reader)
        except Unresolved as exc:
            result = dict(decision=dict(status='UNRESOLVED', certified=False, reason=str(exc)))
        result.update(tag=tag, entry=entry, options=vars(args), conditional=True,
                      route_floor=prior, scope='route_conditioned' if prior else 'window_only')
        (args.out/(tag+'.json')).write_text(json.dumps(result, default=str))
        print(tag, result['decision'], result.get('solver_s'), flush=True)


if __name__ == '__main__':
    main()
