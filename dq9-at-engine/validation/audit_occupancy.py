"""Seed-free occupancy projections for the 98800F experiment (chapter 32)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from player.node_domains import build, marker_boxes, read_nodes
from rom_attempts import NONE, compile_attempts
from rta_birth_relation import compile_plan, read_groups
from validation.audit_attempt_gap import restrict_gap
from validation.audit_birth_oracle import oracle_tracks


def occupancy(plan, base, layers, nodes, home, after):
    """Project supported states before attempts. Never cross-join different edges."""
    adjacent = tuple(nodes[home]['adj'])
    support = defaultdict(set)
    homes = defaultdict(set)
    crowd_sources = defaultdict(set)
    for i, states in enumerate(plan['layers']):
        for state in states:
            if state['entry_mask'].bit_count() != after:
                continue
            pose = base['layers'][i][state['pose_class']]
            possible = {layers[i][j]['node'] for j in pose['members']}
            for h in possible:
                homes[h].add(i)
            if home not in possible:
                continue
            held = {n for _, n, _ in state['held']}
            local = tuple(n for n in adjacent if n in held)
            for move, failures, _, _ in state['edges']:
                if move != NONE:
                    raise ValueError('projection requires hold without moves')
                events = [plan['events'][f] for f in failures]
                retries = tuple(sorted({(tuple(e['choices']), e['node_index'], e['kind'], e['width'])
                                        for e in events}))
                support[local, retries].add(i)
                for e in events:
                    if e['kind'] == 'crowd_possible':
                        target = e['node_index']
                        mask = next(r[3] for r in pose['geometry'][1] if r[0] == target)
                        sources = tuple(sorted(n for t, n, _ in state['held'] if mask & (1 << t)))
                        crowd_sources[local, target, sources].add(i)
    return dict(adjacent=adjacent, homes={h: sorted(ix) for h, ix in homes.items()},
                crowd_sources=[dict(occupied=x, target=n, source_leases=s, samples=sorted(ix))
                               for (x, n, s), ix in sorted(crowd_sources.items())],
                support=[dict(occupied=x, retry_options=r, samples=sorted(ix))
                         for (x, r), ix in sorted(support.items())])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'truth', 'path', 'encfld'):
        p.add_argument(name, type=Path)
    p.add_argument('--home', type=int, default=54)
    p.add_argument('--after', type=int, default=4)
    p.add_argument('--hide-species', action='store_true')
    p.add_argument('--hide-xz', type=int, nargs='+', default=[], help='1-based tracks in first sighting order')
    args = p.parse_args()
    samples = [json.loads(s) for s in args.truth.read_text().splitlines()[47:592:4]]
    if [s['actors']['frame'] for s in samples] != list(range(98848, 99393, 4)):
        p.error('expected uninterrupted 98800 capture')
    nodes = read_nodes(args.path)
    boxes = marker_boxes(json.loads(args.player.read_text()), 592, 0, 819, 512, 48, marker_margin=512)
    layers = build(nodes, boxes[47::4], 2048)
    groups = read_groups(args.encfld, 20001)
    tracks = list(oracle_tracks(samples).values())
    if args.hide_species:
        all_species = sorted({sp for g in groups for sp, w in g['entries'] if w})
        for track in tracks:
            track['species'] = all_species
    for t in args.hide_xz:
        if not 1 <= t <= len(tracks):
            p.error('invalid track number')
        for obs in tracks[t-1]['observations']:
            # Entire signed Q12 domain. This also relaxes the crowd predicate.
            obs['world'] = [[-2**19, 2**19]] * 2
    base = compile_plan(dict(nodes=nodes, layers=layers, rows=[{}]*len(layers)), tracks, groups, 1,
                        anchor_radius=2, anchor_scope='first', heading_span=8, keep_cells=True)
    plan = restrict_gap(compile_attempts(base, nodes, groups), 15)
    report = occupancy(plan, base, layers, nodes, args.home, args.after)
    print(json.dumps(dict(oracle=True, certified=False, hide_species=args.hide_species,
                          hide_xz=args.hide_xz, home=args.home, after=args.after, **report)))


if __name__ == '__main__':
    main()
