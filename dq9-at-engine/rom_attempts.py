"""Seed-free sampled ROM attempt DAG and reverse, variable-width AT slide.

An edge is an optional observed movement decision, zero or more failed
attempts and at most one birth. Every draw on the edge has a ROM predicate.
There is no epsilon 'unknown draw' or reconstructed generation timer.
"""
from functools import lru_cache

from player.attempt_geometry import selectors
from rta_birth_relation import eligible_groups, scaled_range

FORMAT = 'rta-rom-attempts-v1'
NONE = -1


def move_requests(tracks, first, last, policy):
    """Explicit normal-decision hypotheses, not inferred from mere motion.

    02078e60's first walk can move physically without changing the lease.
    An observed normal decision is placed BEFORE this sample's spawn phase.
    """
    requests = {}
    for t, track in enumerate(tracks):
        for request in track.get('normal_moves', []):
            i = request['sample']
            if not isinstance(i, int) or policy != 'hold' or not first[t] < i <= last[t] or i in requests:
                raise ValueError('need one normal move per sample within an observed held track')
            requests[i] = t, request.get('targets')
    return requests


def compile_attempts(base, nodes, groups, policy='hold', attempts=2, budget=250000):
    if base['format'] != 'rta-attempt-poses-v1' or policy not in ('hold', 'free'):
        raise ValueError('need heading-aware poses and a node policy')
    if not isinstance(attempts, int) or not 1 <= attempts <= 64:
        raise ValueError('attempts per sample must be in 1..64')
    layers, tracks = base['layers'], base['tracks']
    last = [max(o['sample'] for o in t['observations']) for t in tracks]
    moves = move_requests(tracks, base['first'], last, policy)
    attrs = {g['id']: g['attr'] for g in groups}
    due = [sum(1 << t for t, f in enumerate(base['first']) if f <= i)
           for i in range(len(layers))]
    delays = []
    for node in nodes:
        eligible = eligible_groups(groups, node['attr'], base['tod'])
        # Entry to 020733d8's selector already requires >=1. Only a larger
        # group threshold can fail AFTER the group draw but before species.
        delays.append([(g['id'], scaled_range(len(eligible), j, j+1))
                       for j, g in enumerate(eligible) if g['delay'] > 1])
    events, ids = [], {}

    def event(kind, n, choices=(), t=None, group=None, ranges=()):
        key = kind, n, choices, t, group, ranges
        if key not in ids:
            ids[key] = len(events)
            events.append(dict(kind=kind, node_index=n, choices=choices, track=t,
                               group=group, ranges=ranges, width=bool(choices)+len(ranges)))
        return ids[key]

    def movements(i, held):
        if i not in moves:
            yield NONE, held
            return
        t, allowed = moves[i]
        occupied = {n for _, n, _ in held}
        for j, (actor, old, gid) in enumerate(held):
            if actor != t:
                continue
            # Normal (flag17d & 0x40) branch. Filter by group and occupancy
            # BEFORE applying the observation; even a singleton costs a draw.
            options = tuple(n for n in nodes[old]['adj'] if n not in occupied and
                            (not nodes[n]['attr'] or nodes[n]['attr'] & attrs[gid]))
            if not options and (allowed is None or old in allowed):
                yield NONE, held
            for n in options:
                if allowed is None or n in allowed:
                    yield event('normal_move', n, options, t, gid), held[:j]+((t, n, gid),)+held[j+1:]

    @lru_cache(maxsize=32768)
    def rules(signature, leases):
        occupied = {n for _, n in leases}
        active = sum(1 << t for t, _ in leases)
        rules = set()
        for candidates, winner in selectors(signature, occupied):
            choices = tuple(c[0] for c in candidates) if winner is None else ()
            failures, possible = [], []
            for n, _, blocked, crowd, valid in candidates:
                if winner is not None and n != winner:
                    continue
                # Pre-group rejections without a fallback consume nothing;
                # the wait edge already covers these cases.
                if choices:
                    for reason in blocked:
                        failures.append(event(reason, n, choices))
                    if crowd & active:
                        failures.append(event('crowd_possible', n, choices))
                if valid:
                    possible.append(n)
                    for gid, interval in delays[n]:
                        failures.append(event('group_delay', n, choices, group=gid, ranges=(interval,)))
            rules.add((choices, tuple(failures), tuple(possible)))
        return sorted(rules)

    def steps(i, state):
        k, mask, held = state
        pose = layers[i][k]
        for move, current in movements(i, held):
            carry = tuple(r for r in current if last[r[0]] > i)
            wait = mask & due[i] == due[i]
            retries = set()
            for choices, failures, possible in rules(pose['geometry'], tuple((t,n) for t,n,_ in current)):
                if wait and failures:
                    retries.add(failures)
                for t, n, g in pose['options']:
                    after = mask | (1 << t)
                    if n not in possible or mask == after or after & due[i] != due[i]:
                        continue
                    for gid, a, b, c, d in base['guards'][g]:
                        leases = carry
                        if policy == 'hold' and last[t] > i:
                            leases = tuple(sorted((*carry, (t, n, gid))))
                        birth = event('birth', n, choices, t, gid, ((a,b), (c,d)))
                        yield (move, failures if attempts > 1 else (), birth), after, leases
            if wait:
                for failures in sorted(retries) or [()]:
                    yield (move, failures, NONE), mask, carry

    # Reachability intersects the reverse pose language with actor history.
    # Recompute transitions on the way back instead of retaining dead edges.
    frontier = {(k, 0, ()) for k, p in enumerate(layers[0]) if 0 in p['before']}
    reachable, total = [], 0
    for i, layer in enumerate(layers):
        total += len(frontier)
        if total > budget:
            raise ValueError('attempt state budget exceeded; no partial plan emitted')
        reachable.append(frontier)
        if i+1 == len(layers):
            break
        valid = [set(c['before']) for c in layers[i+1]]
        following = set()
        for state in frontier:
            for _, after, leases in steps(i, state):
                for j in layer[state[0]]['successors']:
                    if after in valid[j]:
                        following.add((j, after, leases))
                if total + len(following) > budget:
                    raise ValueError('attempt state budget exceeded; no partial plan emitted')
        frontier = following

    result, children = [None]*len(layers), None
    for i in reversed(range(len(layers))):
        current, states = {}, []
        for state in sorted(reachable.pop()):
            k, mask, held = state
            edges = []
            for action, after, leases in steps(i, state):
                succ = []
                if children is not None:
                    for j in layers[i][k]['successors']:
                        child = children.get((j, after, leases))
                        if child is not None:
                            succ.append(child)
                    if not succ:
                        continue
                edges.append((*action, succ))
            if edges:
                current[state] = len(states)
                states.append(dict(pose_class=k, entry_mask=mask, held=held, edges=edges))
        result[i], children = states, current
    members = [[p.get('members', []) for p in layer] for layer in layers]
    return dict(format=FORMAT, certified=False, tracks=tracks, tod=base['tod'],
                heading_span=base['heading_span'], heading_slack=base['heading_slack'],
                anchor_radius=base['anchor_radius'], anchor_scope=base['anchor_scope'],
                speed=base['speed'], node_policy=policy,
                attempts_per_sample=attempts, max_births_per_sample=1, reachable_states=total,
                layers=result, pose_members=members, events=events,
                unresolved=['heading vs facing', 'interval correlations and between-sample poses',
                            'crowd, party, post-sighting occupancy and unobserved actors',
                            'generation readiness and number of attempts', 'unrequested movement and other draws'])
