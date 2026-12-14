"""Clock-free positive-birth relation over a sampled protagonist-cell DAG.

This is a deliberately relaxed inverse model, NOT a complete field simulator.
Legacy plans allow unknown draws. --rom-attempts instead requires a specific
ROM event for every draw; neither mode reconstructs a generation clock.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

Q = 4096


def read_groups(path, zone):
    b = path if isinstance(path, bytes) else Path(path).read_bytes()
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


def eligible_groups(groups, attr, tod):
    valid = [g for g in groups if not (g['tod'] == 0 and tod == 0)
             and not (g['tod'] == 1 and tod != 0)]
    return [g for g in valid if not g['attr'] or g['attr'] & attr] or valid


def birth_guards(groups, attr, tod, species):
    """ROM-order group and weighted species draws, kept as paired predicates."""
    eligible = eligible_groups(groups, attr, tod)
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


def anchor_box(track, radius, scope='all'):
    """Common XZ birth anchor, assuming bounded per-axis displacement.

    This is a spatial hypothesis, not a ROM speed or a visibility deadline.
    An empty intersection rules out this hypothesis, not the track itself.
    """
    first = min(o['sample'] for o in track['observations'])
    boxes = [o['world'] for o in track['observations'] if 'world' in o
             and (scope == 'all' or o['sample'] == first)]
    if not boxes:
        raise ValueError('anchor hypothesis needs a world box for each track')
    if any(len(b) != 2 or any(len(d) != 2 or not all(map(math.isfinite, d))
                             or d[0] > d[1] for d in b) for b in boxes):
        raise ValueError('invalid world box')
    return tuple((max(b[j][0] for b in boxes) - radius,
                  min(b[j][1] for b in boxes) + radius) for j in range(2))


def compile_plan(positions, tracks, groups, tod, speed=None, *, anchor_radius=None, keep_cells=False,
                 heading_span=None, heading_slack=0, anchor_scope='all'):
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
    anchors = None
    if anchor_scope not in ('first', 'all'):
        raise ValueError('invalid anchor scope')
    if anchor_radius is not None:
        if not math.isfinite(anchor_radius) or anchor_radius < 0:
            raise ValueError('invalid anchor radius')
        anchors = [anchor_box(t, anchor_radius, anchor_scope) for t in tracks]
    facing = None
    if heading_span is not None:
        from player.attempt_geometry import geometry, headings
        facing = headings(layers, heading_span, heading_slack)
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
            signature = None
            if facing is not None:
                signature, candidates = geometry(nodes, cell, facing[i], anchors)
            else:
                adj = list(nodes[h]['adj'])
                if adj and True in cell['self_candidate'] and h not in adj:
                    adj.append(h)
                candidates = {n: spawn_region(nodes, cell, n) for n in adj if not nodes[n]['flags'] & 2}
            options = set()
            for n, area in candidates.items():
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
                    if anchors is not None and any(
                            max(a, u) > min(b, v) for (a, b), (u, v) in zip(area, anchors[t])):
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
            key = (tuple(sorted(options)), succ, signature)
            if key not in lookup:
                lookup[key] = len(classes)
                classes.append(dict(options=key[0], successors=succ, before=before))
                if signature is not None:
                    classes[-1]['geometry'] = signature
            k = lookup[key]
            if keep_cells:
                classes[k].setdefault('members', []).append(j)
            for p in cell['parents']:
                parent_classes.setdefault(p, set()).add(k)
        result[i] = classes
        child_of = parent_classes
    return dict(format='rta-birth-relaxation-v1' if facing is None else 'rta-attempt-poses-v1',
                certified=False, heading_span=heading_span, heading_slack=heading_slack,
                anchor_scope=anchor_scope,
                tracks=tracks, tod=tod, speed=speed, anchor_radius=anchor_radius,
                guards=guards, layers=result,
                first=first, source='sampled pose DAG; reverse birth predicates',
                unresolved=['between-sample poses', 'occupancy and direction',
                            'movement and generation failures', 'unobserved consumption',
                            'entry/continuation hypotheses'])


def compile_events(plan, policy, budget=250000):
    """Intersect a reverse birth plan with a sampled individual history.

    A state retains the pose class, born subset and (track, node) leases.
    Only observed tracks are represented. Holding through last sighting is a
    hypothesis, not a claim about moving actors. `free` is the paired control.
    """
    if plan['format'] != 'rta-birth-relaxation-v1' or policy not in ('free', 'hold'):
        raise ValueError('invalid input plan or node policy')
    layers = plan['layers']
    last = [max(o['sample'] for o in t['observations']) for t in plan['tracks']]
    full = (1 << len(last)) - 1
    due = [sum(1 << t for t, f in enumerate(plan['first']) if f <= i)
           for i in range(len(layers))]

    def steps(i, state):
        k, m, held = state
        remaining = tuple(pair for pair in held if last[pair[0]] > i)
        if m & due[i] == due[i]:
            yield None, m, remaining
        for t, n, g in layers[i][k]['options']:
            after = m | (1 << t)
            if m == after or after & due[i] != due[i] or any(h == n for _, h in held):
                continue
            leases = remaining
            if policy == 'hold' and last[t] > i:
                leases = tuple(sorted((*remaining, (t, n))))
            yield (t, n, g), after, leases

    # Generate only reachable histories. Keep the original pose links intact.
    reachable = []
    frontier = {(k, 0, ()) for k, c in enumerate(layers[0]) if 0 in c['before']}
    total = 0
    for i, layer in enumerate(layers):
        reachable.append(frontier)
        total += len(frontier)
        if total > budget:
            raise ValueError('event state budget exceeded; no partial plan emitted')
        if i + 1 == len(layers):
            break
        valid = [set(c['before']) for c in layers[i + 1]]
        following = set()
        for state in frontier:
            for _, after, leases in steps(i, state):
                for j in layer[state[0]]['successors']:
                    if after in valid[j]:
                        following.add((j, after, leases))
                if total + len(following) > budget:
                    raise ValueError('event state budget exceeded; no partial plan emitted')
        frontier = following

    # Reverse pruning: one class per supported wait/birth transition. A birth
    # and its successor set cannot be ORed independently of the reserved node.
    result = [None] * len(layers)
    children = None
    for i in reversed(range(len(layers))):
        classes, current = [], {}
        for state in sorted(reachable.pop()):
            k, m, held = state
            ids = []
            for event, after, leases in steps(i, state):
                succ = []
                if children is None:
                    if after != full:
                        continue
                else:
                    for j in layers[i][k]['successors']:
                        succ.extend(children.get((j, after, leases), ()))
                    if not succ:
                        continue
                ids.append(len(classes))
                classes.append(dict(entry_mask=m, held=held, pose_class=k,
                                    options=[] if event is None else [event],
                                    before=[m] if event is None else [m, after],
                                    successors=succ))
            if ids:
                current[state] = ids
        result[i] = classes
        children = current
    members = [[c.get('members', []) for c in layer] for layer in layers]
    return dict(plan, format='rta-birth-events-v1', layers=result, node_policy=policy,
                pose_members=members if any(any(layer) for layer in members) else None,
                max_births_per_sample=1, reachable_states=total,
                unresolved=plan['unresolved'] + ['moving node assignments and post-sighting occupancy'])


def raw_tape(seed, cap):
    tape = []
    state = seed
    for _ in range(cap + 1):
        tape.append(state >> 16 & 32767)
        state = (state * 0x41c64e6d + 0x3039) & 0xffffffff
    return tape


def pose_witness(plan, path, positions):
    """Lift class edges to one correlated chain of original hero cells.

    Every member of a pose class has the same set of successor classes,
    so a forward choice from the specified parent never requires splicing.
    """
    if not plan.get('pose_members') or len(positions['layers']) != len(path):
        raise ValueError('need original positions and a plan compiled with cell membership')
    chain = []
    parent = None
    for i, event_id in enumerate(path):
        k = plan['layers'][i][event_id]['pose_class']
        layer = positions['layers'][i]
        j = next((j for j in plan['pose_members'][i][k]
                  if parent is None or parent in layer[j]['parents']), None)
        if j is None:
            raise ValueError('broken pose link or mismatched positions')
        chain.append(dict(cell=j, node_index=layer[j]['node'], box=layer[j]['box']))
        parent = j
    return chain


def witness(plan, seed, z, y):
    """Recover one joint event path for a specified (Z,Y), not a best path.

    At each class, feasible counts of already spent unknown draws form a
    prefix: any missing draws may be inserted immediately before the event.
    Store just its largest element and a compatible successor, then replay.
    """
    if plan['format'] != 'rta-birth-events-v1' or not 0 <= seed < 1 << 32 or z < 0 or y < 0:
        raise ValueError('expected sampled event plan and valid seed/Z/Y')
    extra = y - 2 * len(plan['tracks'])
    if extra < 0:
        return None
    tape = raw_tape(seed, z + y)
    layers = plan['layers']
    back = [None] * len(layers)
    cache = {}
    for i in reversed(range(len(layers))):
        current = {}
        for j, c in enumerate(layers[i]):
            if i == len(layers) - 1:
                k, child = extra, None
            else:
                k, child = max(((back[i + 1][s][0], s) for s in c['successors']
                                if s in back[i + 1]), default=(-1, None))
            if k < 0:
                continue
            if c['options']:
                g = c['options'][0][2]
                base = z + 2 * c['entry_mask'].bit_count()
                key = base, g, k
                if key not in cache:
                    cache[key] = next((u for u in range(k, -1, -1) if any(
                        a <= tape[base+u+1] < b and d <= tape[base+u+2] < e
                        for _, a, b, d, e in plan['guards'][g])), -1)
                k = cache[key]
            if k >= 0:
                current[j] = (k, child)
        back[i] = current
    if not back[0]:
        return None
    j = min(back[0])
    events, path, spent = [], [], 0
    for i, layer in enumerate(layers):
        path.append(j)
        c = layer[j]
        k, j = back[i][j]
        if c['options']:
            t, n, g = c['options'][0]
            a = z + 2 * len(events) + k
            events.append(dict(sample=i, track=t, node_index=n, guard=g, held=c['held'],
                               unknown_before=k-spent, A_before=a, draws=tape[a+1:a+3]))
            spent = k
    return dict(certified=False, seed=seed, Z=z, Y=y, A=z+y, event_classes=path,
                events=events, unknown_after=extra-spent, meaning='one conditional path, not ranked')


def slide(plan, seed, lo=0, hi=3000, cap=3000, extra_budget=0):
    """Reverse bitset queries. The exact-extra layer is conditional; the
    unbounded unknown-draw closure is the explicitly relaxed remainder.
    """
    if plan['format'] not in ('rta-birth-relaxation-v1', 'rta-birth-events-v1') or not 0 <= lo <= hi <= cap:
        raise ValueError('invalid plan or AT range')
    if not 0 <= seed < 1 << 32 or cap >= 2**31 - 2 or not 0 <= extra_budget <= cap:
        raise ValueError('invalid seed or cap')
    layers, tracks = plan['layers'], plan['tracks']
    full = (1 << len(tracks)) - 1
    tape = raw_tape(seed, cap)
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
            # Event classes split a single sampled transition. The mask after
            # birth is internal: exposing it would allow skipping that birth
            # while retaining its occupancy in a different history.
            if 'entry_mask' in c:
                m = c['entry_mask']
                states = {m: states[m]} if m in states else {}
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
    c.add_argument('--anchor-radius', type=float, help='conditional XZ displacement per axis in world units')
    c.add_argument('--node-policy', choices=('free', 'hold'),
                   help='one birth per sample; hold reserves birth node through last sighting')
    c.add_argument('--state-budget', type=int, default=250000)
    c.add_argument('--rom-attempts', type=int, metavar='N',
                   help='ROM-only mode: at most N attempts per sampled pose, no unknown draws')
    c.add_argument('--heading-span', type=int, help='heading from endpoint boxes +/- this many samples')
    c.add_argument('--heading-slack', type=float, default=0, help='additional heading uncertainty in degrees')
    c.add_argument('--anchor-scope', choices=('all', 'first'), default='all')
    w = sub.add_parser('witness')
    w.add_argument('plan', type=Path)
    w.add_argument('out', type=Path)
    w.add_argument('--seed', type=lambda x: int(x, 0), required=True)
    w.add_argument('--positions', type=Path, help='recover the original sampled hero cell chain')
    w.add_argument('--z', type=int, required=True)
    w.add_argument('--y', type=int, required=True)
    s = sub.add_parser('slide')
    s.add_argument('plan', type=Path)
    s.add_argument('out', type=Path)
    s.add_argument('--seed', type=lambda x: int(x, 0), required=True)
    s.add_argument('--lo', type=int, default=0)
    s.add_argument('--hi', type=int, default=3000)
    s.add_argument('--cap', type=int, default=3000)
    s.add_argument('--extra-budget', type=int, help='unexplained draws (legacy plans only)')
    s.add_argument('--max-y', type=int, help='maximum total draws (ROM attempt plans only)')
    a = p.parse_args(argv)
    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))
    import rom_attempts
    import attempt_slide
    if a.mode == 'compile':
        if a.rom_attempts is not None:
            if not a.node_policy or a.heading_span is None:
                p.error('--rom-attempts requires --node-policy and --heading-span')
        elif a.heading_span is not None or a.heading_slack:
            p.error('heading options require --rom-attempts')
        positions, tracks = load(a.positions), load(a.tracks)
        if a.rom_attempts is None and any(t.get('normal_moves') for t in tracks):
            p.error('normal_moves requires --rom-attempts')
        groups = read_groups(a.encfld, a.zone)
        result = compile_plan(positions, tracks, groups, a.tod, a.speed, anchor_radius=a.anchor_radius,
                              keep_cells=bool(a.node_policy), heading_span=a.heading_span,
                              heading_slack=a.heading_slack, anchor_scope=a.anchor_scope)
        if a.node_policy:
            if a.rom_attempts is not None:
                result = rom_attempts.compile_attempts(result, positions['nodes'], groups, a.node_policy,
                                                       a.rom_attempts, a.state_budget)
            else:
                result = compile_events(result, a.node_policy, a.state_budget)
            result['positions_sha256'] = hashlib.sha256(a.positions.read_bytes()).hexdigest()
        predicates = result['events'] if 'events' in result else result['guards']
        print('classes', sum(map(len, result['layers'])), 'guards', len(predicates))
    elif a.mode == 'witness':
        plan = load(a.plan)
        query = attempt_slide.witness if plan['format'] == rom_attempts.FORMAT else witness
        result = query(plan, a.seed, a.z, a.y)
        if result is None:
            p.error('no support for this (Z,Y) in the supplied event plan')
        if a.positions:
            if hashlib.sha256(a.positions.read_bytes()).hexdigest() != plan.get('positions_sha256'):
                p.error('positions must be the exact file used at compile time')
            result['hero'] = pose_witness(plan, result['event_classes'], load(a.positions))
    else:
        plan = load(a.plan)
        if plan['format'] == rom_attempts.FORMAT:
            if a.max_y is None or a.extra_budget is not None:
                p.error('ROM attempts require --max-y, not --extra-budget')
            result = attempt_slide.slide(plan, a.seed, a.lo, a.hi, a.cap, a.max_y)
            print('bounded Z', result['bounded_Z_count'], 'bounded A', result['bounded_A_count'])
        else:
            if a.max_y is not None:
                p.error('--max-y requires a ROM attempt plan')
            result = slide(plan, a.seed, a.lo, a.hi, a.cap, a.extra_budget or 0)
            print('exact Z', len(result['exact_Z']), 'bounded Z', result['bounded_Z_count'], 'relaxed Z', result['relaxed_Z_count'])
        result['plan_sha256'] = hashlib.sha256(a.plan.read_bytes()).hexdigest()
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'))


if __name__ == '__main__':
    main()
