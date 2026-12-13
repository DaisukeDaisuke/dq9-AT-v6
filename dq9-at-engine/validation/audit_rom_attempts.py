"""98800F post-hoc audit. Guest draw indices are NEVER passed to compilation.

Ideal monster sightings include off-screen individuals. Complete snapshots
also constrain first appearances by absence; this is not a video detector.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from attempt_slide import birth_support, matches, slide
from validation.audit_attempt_gap import restrict_gap
from player.node_domains import build, marker_boxes, read_nodes
from rom_attempts import NONE, compile_attempts
from rta_birth_relation import compile_plan, raw_tape, read_groups
from validation.audit_birth_oracle import oracle_tracks
from validation.audit_attempt_support import audit


def audit_trace(plan, samples, ids, seed, changes=None, *, pin=None):
    """Match *every* sampled prefix AT and each newly recorded group jointly.

    A sample stands for the interval ending there. Do not independently
    pick a feasible edge in each interval, or use this to construct the DAG.
    """
    tape = raw_tape(seed, samples[-1]['atDraws'])
    events, seen = plan['events'], set()
    frontier = dict.fromkeys(range(len(plan['layers'][0])), ((), ()))
    previous = samples[0]['atDraws']
    for i, (layer, sample) in enumerate(zip(plan['layers'], samples)):
        end = sample['atDraws']
        new = []
        for actor in sample['actors']['monsters']:
            key = actor['instance']
            if key in ids and key not in seen:
                new.append((ids.index(key), actor['spawnTable']))
                seen.add(key)
        following = {}
        for j, (path, route) in frontier.items():
            for move, failures, birth, succ in layer[j]['edges']:
                if move != NONE:
                    raise ValueError('this diagnostic expects no explicit move requests')
                if new != ([] if birth == NONE else [(events[birth]['track'], events[birth]['group'])]):
                    continue
                goal = end
                jumps = changes[i] if changes is not None else None
                if birth != NONE:
                    if jumps is not None and jumps[-1:] != [events[birth]['width']]:
                        continue
                    goal -= events[birth]['width']
                    if goal < previous or not matches(events[birth], tape, goal):
                        continue
                options = {previous: ()}
                for _ in range(plan['attempts_per_sample']-(birth != NONE)):
                    if goal in options:
                        break
                    options = {a+events[k]['width']: prefix+(k,)
                               for a, prefix in options.items() for k in failures
                               if (jumps is None or jumps[len(prefix):len(prefix)+1] == [events[k]['width']])
                               and a+events[k]['width'] <= goal and matches(events[k], tape, a)}
                if goal not in options:
                    continue
                actions = options[goal] + (() if birth == NONE else (birth,))
                traced = path + tuple((i, k) for k in actions)
                selected = route
                if pin is not None:
                    # Post-hoc only: keep this state and this exact edge, but
                    # reopen its retry count and failure types for a second slide.
                    edge = (move, failures, birth, (0,) if succ else ())
                    selected += ([dict(layer[j], edges=[edge])],)
                if not succ:
                    if pin is not None:
                        pin.extend(selected)
                    counts = Counter(events[k]['kind'] for _, k in traced)
                    return dict(joint=True, one_path=dict(counts),
                                fallback_draws=sum(bool(events[k]['choices']) for _, k in traced),
                                births=[dict(sample=s, node=events[k]['node_index'],
                                             choices=events[k]['choices'], track=events[k]['track'])
                                        for s, k in traced if events[k]['kind'] == 'birth'])
                for child in succ:
                    following.setdefault(child, (traced, selected))
        if not following:
            return dict(joint=False, first_empty_sample=i)
        frontier, previous = following, end
    raise AssertionError('incomplete sample sequence')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'truth', 'path', 'encfld'):
        p.add_argument(name, type=Path)
    p.add_argument('--end', type=int, default=592)
    p.add_argument('--marker-margin', type=int, default=0)
    p.add_argument('--marker-lag', type=int, default=0,
                   help='offline sensitivity: use marker at frame i+lag for position i')
    p.add_argument('--check-player', action='store_true',
                   help='post-hoc only: compare sampled boxes to captured playerRaw')
    p.add_argument('--radius', type=float, default=2)
    p.add_argument('--anchor-scope', choices=('all', 'first'), default='all')
    p.add_argument('--complete-snapshots', action='store_true')
    p.add_argument('--gap', type=int, default=1)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--max-y', type=int, default=80)
    p.add_argument('--pin-path', action='store_true', help='oracle-only: reopen retries on one joint path')
    p.add_argument('--interval-after', type=int, help='joint interval support after this birth (1-based)')
    p.add_argument('--ablate', action='store_true')
    p.add_argument('--node-policy', choices=('hold', 'free'), default='hold')
    p.add_argument('--attempts', type=int, default=2)
    p.add_argument('--heading-span', type=int, default=8)
    p.add_argument('--heading-slack', type=float, default=0)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.truth.read_text().splitlines()]
    origin, stride = 48, 4
    if not origin < args.end <= len(rows) or (args.end-origin) % (stride*8):
        p.error('end must be 48 + 32*k within the capture')
    samples = rows[origin-1:args.end:stride]
    if any(r['actors']['frame'] != 98800 + origin + stride*i for i, r in enumerate(samples)):
        raise ValueError('expected uninterrupted 98800 capture')
    nodes = read_nodes(args.path)
    if args.marker_lag < 0:
        p.error('marker lag must be nonnegative')
    boxes = marker_boxes(json.loads(args.player.read_text()), args.end, args.marker_lag, 819, 512, origin,
                         marker_margin=args.marker_margin)
    layers = build(nodes, boxes[origin-1::stride], 512*stride)
    tracks = oracle_tracks(samples)
    if args.complete_snapshots:
        for t in tracks.values():
            t['earliest'] = max(0, t['observations'][0]['sample']-7)
    groups = read_groups(args.encfld, 20001)
    base = compile_plan(dict(nodes=nodes, layers=layers, rows=[{}]*len(layers)),
                        list(tracks.values()), groups, 1, anchor_radius=args.radius,
                        anchor_scope=args.anchor_scope, heading_span=args.heading_span,
                        heading_slack=args.heading_slack)
    plan = compile_attempts(base, nodes, groups, args.node_policy, args.attempts)
    if args.gap != 1 or args.first != 0:
        plan = restrict_gap(plan, args.gap, first=args.first)
    result = slide(plan, 194290, max_y=args.max_y)
    z, end = samples[0]['atDraws'], samples[-1]['atDraws']
    case = next((c for c in result['cases'] if c['Y'] == end-z), None)
    # Stricter proxy: one positive frame increment per event. In particular,
    # do not silently reinterpret two separate +1 failures as one +2.
    changes = [[]]
    for i in range(1, len(samples)):
        j = origin-1+(i-1)*stride
        increments = [rows[f+1]['atDraws']-rows[f]['atDraws'] for f in range(j, j+stride)]
        changes.append([x for x in increments if x])
    route = [] if args.pin_path else None
    joint = audit_trace(plan, samples, list(tracks), 194290, changes, pin=route)
    if args.check_player:
        outside = []
        for sample, box in zip(samples, boxes[origin-1::stride], strict=True):
            actor = sample['actors']
            xyz = [(v + 2**31) % 2**32 - 2**31 for v in actor['playerRaw']]
            if any(not lo <= v <= hi for v, (lo, hi) in zip(xyz, box, strict=True)):
                outside.append(actor['frame'])
        joint['player_boxes'] = dict(samples=len(samples), outside_frames=outside)
    if args.interval_after is not None:
        from validation.audit_birth_interval import interval_support
        joint['interval'] = interval_support(plan, 194290, z, args.max_y, args.interval_after)
        if route:
            joint['pinned_schedule'] = interval_support(
                dict(plan, layers=route), 194290, z, args.max_y, args.interval_after,
                event_counts=list(map(len, changes)))
    if route:
        joint['pinned_edges'] = birth_support(dict(plan, layers=route), 194290, z, args.max_y)
    print(json.dumps(dict(oracle=True, certified=False, tracks=len(tracks), Z=z, Y=end-z, A=end,
                          assumptions={k:v for k,v in vars(args).items() if not isinstance(v, Path)},
                          cuts=birth_support(plan, 194290, z, args.max_y),
                          bounded_Z=result['bounded_Z_count'], bounded_A=result['bounded_A_count'],
                          count=case['count'] if case else None,
                          retained=bool(int(case['Z_mask_hex'], 16) & (1 << z)) if case else None,
                          ablation=audit(plan,194290,[end-z],z) if args.ablate else None,
                          sampled_joint=audit_trace(plan, samples, list(tracks), 194290)['joint'],
                          audit=joint)))


if __name__ == '__main__':
    main()
