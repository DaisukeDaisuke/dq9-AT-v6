"""Clock-free positive-birth relation over a sampled protagonist-cell DAG.

This is a deliberately relaxed inverse model, NOT a complete field simulator.
Unknown draws are represented explicitly; they are not assigned a guessed time.
"""
import argparse
import json
import math
from pathlib import Path
import struct

Q = 4096


def read_groups(path, zone):
    b = Path(path).read_bytes()
    groups, current, active = [], None, None
    p = 16
    while p + 4 <= len(b):
        tag, = struct.unpack_from('<I', b, p)
        if tag == 0xffffffff:
            break
        kind, words = tag & 65535, (tag >> 16) & 255
        end = p + 4 + 4 * words
        if end > len(b):
            raise ValueError('truncated encounter record')
        values = struct.unpack_from('<' + 'I' * words, b, p + 4)
        if kind == 0x69:
            active, current = values[1] & 65535, None
        elif active == zone and kind == 0x68:
            current = dict(id=values[0], entries=[])
            groups.append(current)
        elif current is not None and kind == 0x66:
            v = values[0]
            current.update(tod=v & 7, attr=(v >> 13) & 255,
                           delay=7 - ((v >> 21) & 15))
        elif current is not None and kind == 0x67:
            v = values[0]
            current['entries'].append((v & 4095, (v >> 12) & 7))
        p = end
    if not groups:
        raise ValueError('no encounter groups for zone')
    return groups


def scaled_range(n, lo, hi):
    """Half-open raw interval of v4 func_02032370's scaled selection."""
    if not 0 <= lo < hi <= n:
        raise ValueError('invalid selection range')
    def lower(k):
        a, b = 0, 32768
        while a < b:
            m = (a + b) // 2
            if int(n * ((m - 1) / 32767.0)) < k:
                a = m + 1
            else:
                b = m
        return a
    return lower(lo), lower(hi)


def birth_guards(groups, attr, tod, species):
    """ROM-order group and weighted species draws, kept as paired predicates."""
    valid = [g for g in groups if not (g['tod'] == 0 and tod == 0)
             and not (g['tod'] == 1 and tod != 0)]
    eligible = [g for g in valid if not g['attr'] or g['attr'] & attr] or valid
    result = []
    for i, g in enumerate(eligible):
        total = sum(w for _, w in g['entries'])
        offset = 0
        for sp, w in g['entries']:
            if w > 0 and sp in species:
                result.append((g['id'], *scaled_range(len(eligible), i, i + 1),
                               *scaled_range(total, offset, offset + w)))
            offset += w
    return tuple(result)


def distance_range(box, point):
    lo = sum(max(a - v, v - b, 0)**2 for (a, b), v in zip(box, point))
    hi = sum(max(abs(a - v), abs(b - v))**2 for (a, b), v in zip(box, point))
    return (math.isqrt(lo << 2) + 1) >> 1, (math.isqrt(hi << 2) + 1) >> 1


def spawn_region(nodes, cell, target):
    """Outer AABB of direct and line-projected spawn positions (v4 020733d8)."""
    p = cell['box']
    q = [v * Q for v in nodes[target]['xyz']]
    _, hi = distance_range(p, q)
    if target == cell['node'] or hi <= 10 * Q:
        if hi < 0x3800:
            return None
        return tuple((v / Q, v / Q) for v in (q[0], q[2]))
    # The correction is on a segment from a point on H--P to the node.
    # Do not reject using distance to the *uncorrected* node.
    h = nodes[cell['node']]['xyz']
    return tuple((min(q[i] / Q, h[i], p[i][0] / Q),
                  max(q[i] / Q, h[i], p[i][1] / Q)) for i in (0, 2))


def near_region(a, b, radius):
    return sum(max(x - v, u - y, 0)**2 for (x, y), (u, v) in zip(a, b)) <= radius**2


def compile_plan(positions, tracks, groups, tod, speed=None):
    """Construct a reverse-compatible birth graph before seeing any seed.

    Track records are asserted distinct only by the caller. Birth may occur at
    any sampled cell up to first positive sighting; observed positions are
    optional outer XZ boxes. Speed, if supplied, is a coarse world/s envelope,
    not an internal tick or generation-clock schedule.
    """
    nodes, layers, rows = (positions[k] for k in ('nodes', 'layers', 'rows'))
    if not layers or len(layers) != len(rows) or not 1 <= len(tracks) <= 12:
        raise ValueError('invalid position graph or track count')
    if speed is not None and (not math.isfinite(speed) or speed < 0):
        raise ValueError('invalid movement envelope')
    first = []
    for track in tracks:
        obs = track['observations']
        if not obs or not track['species'] or any(not 0 <= o['sample'] < len(layers) for o in obs):
            raise ValueError('invalid positive track')
        first.append(min(o['sample'] for o in obs))
    guard_ids, guards = {}, []
    def intern(g):
        if g not in guard_ids:
            guard_ids[g] = len(guards)
            guards.append(g)
        return guard_ids[g]
    gcache = {(n, t): birth_guards(groups, node['attr'], tod, set(track['species']))
              for n, node in enumerate(nodes) for t, track in enumerate(tracks)}
    # Reverse exact language quotient of the supplied sampled-cell graph.
    # Cells with the same birth predicates and same continuation classes can
    # share a class without concatenating incompatible position histories.
    result = [None] * len(layers)
    child_of = None
    full = (1 << len(tracks)) - 1
    for i in range(len(layers) - 1, -1, -1):
        classes, lookup, parent_classes = [], {}, {}
        after_cache, before_cache = {}, {}
        due = sum(1 << t for t, f in enumerate(first) if f <= i)
        for j, cell in enumerate(layers[i]):
            if not cell['supported']:
                continue
            succ = tuple(sorted(child_of.get(j, ()))) if child_of is not None else ()
            if child_of is not None and not succ:
                continue
            h = cell['node']
            candidates = list(nodes[h]['adj'])
            if candidates and True in cell['self_candidate'] and h not in candidates:
                candidates.append(h)
            options = set()
            for n in candidates:
                if nodes[n]['flags'] & 2:
                    continue
                area = spawn_region(nodes, cell, n)
                if area is None:
                    continue
                for t, track in enumerate(tracks):
                    if i > first[t] or i < track.get('earliest', 0):
                        continue
                    if 'birth_nodes' in track and n not in track['birth_nodes']:
                        continue
                    g = gcache[n, t]
                    if not g:
                        continue
                    if speed is not None and any(
                        'world' in o and not near_region(area, o['world'],
                            speed * max(0, rows[o['sample']]['t'] - rows[i]['t']))
                        for o in track['observations']):
                        continue
                    options.add((t, n, intern(g)))
            # Work from the observation back to the entry. `after` are the
            # already matched track subsets that have a valid suffix.
            if succ not in after_cache:
                after = ({full} if child_of is None else
                         {m for k in succ for m in result[i + 1][k]['before']})
                after_cache[succ] = {m for m in after if m & due == due}
            allowed = tuple(sorted({t for t, _, _ in options}))
            bkey = succ, allowed
            if bkey not in before_cache:
                before = set(after_cache[succ])
                for t in allowed:
                    before.update(m ^ (1 << t) for m in tuple(before) if m & (1 << t))
                before_cache[bkey] = sorted(before)
            before = before_cache[bkey]
            if not before:
                continue
            key = (tuple(sorted(options)), succ)
            if key not in lookup:
                lookup[key] = len(classes)
                classes.append(dict(options=key[0], successors=succ, before=before))
            k = lookup[key]
            for p in cell['parents']:
                parent_classes.setdefault(p, set()).add(k)
        result[i] = classes
        child_of = parent_classes
    return dict(format='rta-birth-relaxation-v1', certified=False,
                tracks=tracks, tod=tod, speed=speed, guards=guards, layers=result,
                first=first, source='sampled pose DAG; reverse birth predicates',
                unresolved=['between-sample poses', 'occupancy and direction',
                            'movement and generation failures', 'unobserved consumption',
                            'entry/continuation hypotheses'])


def slide(plan, seed, lo=0, hi=3000, cap=3000, extra_budget=0):
    """Reverse bitset queries. The exact-extra layer is conditional; the
    unbounded unknown-draw closure is the explicitly relaxed remainder.
    """
    if plan['format'] != 'rta-birth-relaxation-v1' or not 0 <= lo <= hi <= cap:
        raise ValueError('invalid plan or AT range')
    if not 0 <= seed < 1 << 32 or cap >= 2**31 - 2 or not 0 <= extra_budget <= cap:
        raise ValueError('invalid seed or cap')
    layers, tracks = plan['layers'], plan['tracks']
    full = (1 << len(tracks)) - 1
    tape = []
    state = seed
    for k in range(cap + 1):
        tape.append(state >> 16 & 32767)
        state = (state * 0x41c64e6d + 0x3039) & 0xffffffff
    pair_masks = []
    for guard in plan['guards']:
        mask = 0
        for a in range(cap - 1):
            if any(g0 <= tape[a + 1] < g1 and s0 <= tape[a + 2] < s1
                   for _, g0, g1, s0, s1 in guard):
                mask |= 1 << a
        pair_masks.append(mask)
    all_at = (1 << (cap + 1)) - 1
    successor = None
    # Each bit is an absolute draw index *before* the next event. Backward
    # edges shift by precisely two for group + species, or one for an
    # unexplained draw. No starting AT or seed was used to build the graph.
    for i in range(len(layers) - 1, -1, -1):
        due = sum(1 << t for t, f in enumerate(plan['first']) if f <= i)
        current = []
        for c in layers[i]:
            states = {}
            options = {}
            for t, _, g in c['options']:
                options[t] = options.get(t, 0) | pair_masks[g]
            for m in reversed(c['before']):
                values = [0] * (extra_budget + 1)
                relaxed = 0
                if m & due == due:
                    if successor is None and m == full:
                        values = [all_at >> k for k in range(extra_budget + 1)]
                        relaxed = all_at
                    elif successor is not None:
                        for s in c['successors']:
                            tail = successor[s].get(m)
                            if tail is not None:
                                for k, b in enumerate(tail[0]):
                                    values[k] |= b
                                relaxed |= tail[1]
                for t, guard in options.items():
                    if m & (1 << t):
                        continue
                    tail = states.get(m | (1 << t))
                    if tail is None:
                        continue
                    for k, b in enumerate(tail[0]):
                        values[k] |= guard & (b >> 2)
                    relaxed |= guard & (tail[1] >> 2)
                # Unknown draws are NOT simulated ROM transitions. This is
                # an exact closure of the relaxation, not a claim of Y.
                for k in range(1, extra_budget + 1):
                    values[k] |= values[k - 1] >> 1
                relaxed = (1 << relaxed.bit_length()) - 1 if relaxed else 0
                if relaxed:
                    states[m] = values, relaxed
            current.append(states)
        successor = current
    result = [0] * (extra_budget + 1)
    relaxed = 0
    for c in successor:
        if 0 in c:
            for k, b in enumerate(c[0][0]):
                result[k] |= b
            relaxed |= c[0][1]
    window = ((1 << (hi - lo + 1)) - 1) << lo
    relaxed &= window
    base = 2 * len(tracks)
    def indices(bits):
        while bits:
            b = bits & -bits
            yield b.bit_length() - 1
            bits ^= b
    cases = [dict(Y=base + k, Z_mask_hex=hex(b & window), count=(b & window).bit_count())
             for k, b in enumerate(result)]
    exact_z = list(indices(result[0] & window))
    model_z, model_a = 0, 0
    for k, b in enumerate(result):
        b &= window
        model_z |= b
        model_a |= b << (base + k)
    return dict(certified=False, status='UNRESOLVED_FIELD_TRANSITIONS', seed=seed,
                lo=lo, hi=hi, current_cap=cap, exact_Z=exact_z,
                exact_A=[z + base for z in exact_z],
                extra_budget=extra_budget, cases=cases,
                bounded_Z_count=model_z.bit_count(), bounded_A_count=model_a.bit_count(),
                relaxed_Z_mask_hex=hex(relaxed), relaxed_Z_count=relaxed.bit_count(),
                relaxed_Z_interval=[lo, relaxed.bit_length()-1] if relaxed else None,
                meaning='conditional sampled birth graph; extra draws and unbounded remainder are unexplained; no safe exclusions')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    c = sub.add_parser('compile')
    for k in ('positions', 'tracks', 'encfld', 'out'):
        c.add_argument(k, type=Path)
    c.add_argument('--zone', type=int, required=True)
    c.add_argument('--tod', type=int, required=True)
    c.add_argument('--speed', type=float)
    s = sub.add_parser('slide')
    s.add_argument('plan', type=Path)
    s.add_argument('out', type=Path)
    s.add_argument('--seed', type=lambda x: int(x, 0), required=True)
    s.add_argument('--lo', type=int, default=0)
    s.add_argument('--hi', type=int, default=3000)
    s.add_argument('--cap', type=int, default=3000)
    s.add_argument('--extra-budget', type=int, default=0)
    a = p.parse_args(argv)
    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))
    if a.mode == 'compile':
        result = compile_plan(load(a.positions), load(a.tracks), read_groups(a.encfld, a.zone), a.tod, a.speed)
        print('classes', sum(map(len, result['layers'])), 'guards', len(result['guards']))
    else:
        result = slide(load(a.plan), a.seed, a.lo, a.hi, a.cap, a.extra_budget)
        print('exact Z', len(result['exact_Z']), 'bounded Z', result['bounded_Z_count'], 'relaxed Z', result['relaxed_Z_count'])
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'))


if __name__ == '__main__':
    main()
