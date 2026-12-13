"""v9/98800 diagnostic ONLY. Image-derived hero boxes, oracle monster tracks.

No seed, draw counts or guest player positions enter the graph. Oracle XZ and
species include off-screen actors, so this is NOT a video-recognition result.
"""
import argparse
import json
from pathlib import Path

from player.node_domains import build, marker_boxes, read_nodes
from rta_birth_relation import compile_events, compile_plan, raw_tape, read_groups, slide


def oracle_tracks(samples):
    def coord(x):
        return (x - (1 << 32) if x >= 1 << 31 else x) / 4096
    tracks = {}
    for i in range(0, len(samples), 8):
        for m in samples[i]['actors']['monsters']:
            if not m['wandering']:
                continue
            t = tracks.setdefault(m['instance'], dict(species=[m['species']], observations=[]))
            if t['species'] != [m['species']]:
                raise ValueError('reused instance')
            world = [[coord(x) - 1, coord(x) + 1] for x in m['xyzRaw'][::2]]
            t['observations'].append(dict(sample=i, world=world))
    return tracks


def check_first_records(plan, ids, rows, origin, stride, seed):
    """Post-hoc proxy only: bracket first actor record with sampled cells.

    Require the two raw draws ending at that record, its group, and the
    observed order to coexist on ONE path. No fitting of unknown increments.
    """
    first = {}
    for f, row in enumerate(rows, 1):
        for actor in row['actors']['monsters']:
            if actor['instance'] in ids:
                first.setdefault(actor['instance'], (f, row['atDraws'], actor['spawnTable']))
    tape = raw_tape(seed, rows[-1]['atDraws'])
    previous = rows[origin-1]['atDraws']
    expected = {}
    for order, (ident, (f, a, group)) in enumerate(first.items()):
        if f < origin or a < previous + 2:
            return None
        expected[ids.index(ident)] = (order, f, a, group)
        previous = a
    active = range(len(plan['layers'][0]))
    for i, layer in enumerate(plan['layers']):
        following = set()
        for j in active:
            c = layer[j]
            if c['options']:
                t, _, g = c['options'][0]
                order, f, a, group = expected[t]
                if order != c['entry_mask'].bit_count() or abs(origin + i*stride - f) >= stride:
                    continue
                if not any(gid == group and l <= tape[a-1] < h and u <= tape[a] < v
                           for gid, l, h, u, v in plan['guards'][g]):
                    continue
            if i + 1 == len(plan['layers']):
                return True
            following.update(c['successors'])
        active = following
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'truth', 'path', 'encfld'):
        p.add_argument(name, type=Path)
    p.add_argument('--end', type=int, default=400)
    p.add_argument('--radius', type=float, default=2)
    p.add_argument('--marker-margin', type=int, default=0, help='extra XZ marker uncertainty in Q12')
    a = p.parse_args()
    rows = [json.loads(s) for s in a.truth.read_text().splitlines()]
    origin, stride = 48, 4
    if not origin < a.end <= len(rows) or (a.end - origin) % (stride * 8):
        p.error('end must be 48 + 32*k within the capture')
    samples = rows[origin-1:a.end:stride]
    if any(r['actors']['frame'] != 98800 + origin + stride*i for i, r in enumerate(samples)):
        raise ValueError('expected uninterrupted 98800 capture')
    nodes = read_nodes(a.path)
    boxes = marker_boxes(json.loads(a.player.read_text()), a.end, 0, 819, 512, origin,
                         marker_margin=a.marker_margin)
    layers = build(nodes, boxes[origin-1::stride], 512 * stride)
    positions = dict(nodes=nodes, layers=layers, rows=[{} for _ in layers])
    tracks = oracle_tracks(samples)
    base = compile_plan(positions, list(tracks.values()), read_groups(a.encfld, 20001), 1,
                        anchor_radius=a.radius)
    plan = compile_events(base, 'hold')
    result = slide(plan, 194290, 0, 3000, 3000, 80)
    z, end = (samples[i]['atDraws'] for i in (0, -1))
    case = next((c for c in result['cases'] if c['Y'] == end - z), None)
    joint = check_first_records(plan, list(tracks), rows[:a.end], origin, stride, 194290)
    print(json.dumps(dict(oracle=True, certified=False, end=a.end, tracks=len(tracks),
                          joint_first_record_proxy=joint, marker_margin=a.marker_margin, radius=a.radius,
                          classes=sum(map(len, plan['layers'])), Z=z, Y=end-z, A=end,
                          case_count=case['count'] if case else None,
                          retained=bool(int(case['Z_mask_hex'], 16) & (1 << z)) if case else None)))


if __name__ == '__main__':
    main()
