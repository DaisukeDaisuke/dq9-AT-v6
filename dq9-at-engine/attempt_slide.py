"""Reverse micro-slide of variable-width ROM events over a single LCG tape."""
from rom_attempts import FORMAT, NONE
from rta_birth_relation import raw_tape


def matches(event, tape, a):
    if a + event['width'] >= len(tape):
        return False
    choices = event['choices']
    if choices:
        a += 1
        if choices[tape[a] % len(choices)] != event['node_index']:
            return False
    return all(lo <= tape[a+i] < hi for i, (lo, hi) in enumerate(event['ranges'], 1))


def event_masks(plan, tape, lo):
    cache, masks = {}, []
    for e in plan['events']:
        choices = e['choices']
        residues = tuple(i for i, n in enumerate(choices) if n == e['node_index'])
        key = len(choices), residues, tuple(map(tuple, e['ranges']))
        if key not in cache:
            cache[key] = sum(1 << a for a in range(lo, len(tape)-e['width']) if matches(e, tape, a))
        masks.append((e['width'], cache[key]))
    return masks


def merge(rows):
    """Union only equal consumption layers; bits are absolute tape offsets."""
    out = []
    for row in rows:
        if len(row) > len(out):
            out.extend([0]*(len(row)-len(out)))
        for k, bits in enumerate(row):
            out[k] |= bits
    return tuple(out)


def reverse(plan, seed, lo, cap, max_y=None):
    """For a witness, fix terminal A=cap instead of carrying a Y dimension.

    Successor rows are interned per layer. Identical suffix languages on the
    tape may share a query result; the original state/edge IDs never merge.
    """
    if plan['format'] != FORMAT or not 0 <= seed < 1 << 32 or not 0 <= lo <= cap:
        raise ValueError('invalid attempt plan, seed or AT range')
    fixed = max_y is None
    if not fixed and not 0 <= max_y <= cap:
        raise ValueError('invalid max Y')
    tape = raw_tape(seed, cap)
    masks = event_masks(plan, tape, lo)
    terminal = (1 << cap if fixed else (1 << (cap+1)) - (1 << lo),)
    back = []
    following, rows = [], [terminal]
    for layer in reversed(plan['layers']):
        cache, ids, new, current = {}, {}, [], []

        def prepend(width, guard, tail):
            if not tail or not guard:
                return ()
            shift = 0 if fixed else width
            stop = 1 if fixed else max_y+1-shift
            if stop <= 0:
                return ()
            row = [0]*shift + [guard & (bits >> width) for bits in tail[:stop]]
            while row and not row[-1]:
                row.pop()
            return tuple(row)

        def edge_row(move, failures, birth, succ):
            tails = tuple(sorted({following[j] for j in succ})) if succ else (0,)
            key = move, tuple(failures), birth, tails
            if key in cache:
                return cache[key]
            row = rows[tails[0]] if len(tails) == 1 else merge(rows[j] for j in tails)
            if birth != NONE:
                row = prepend(*masks[birth], row)
            if failures and row:
                # A retry stays in this pose and retains occupancy. Never
                # combine selectors with different candidate lists here.
                guards = {}
                for f in failures:
                    w, g = masks[f]
                    guards[w] = guards.get(w, 0) | g
                all_counts = [row]
                for _ in range(plan['attempts_per_sample'] - (birth != NONE)):
                    row = merge(prepend(w, g, row) for w, g in guards.items())
                    if not row:
                        break
                    all_counts.append(row)
                row = merge(all_counts)
            if move != NONE:
                row = prepend(*masks[move], row)
            cache[key] = row
            return row

        for state in layer:
            edges = state['edges']
            row = edge_row(*edges[0]) if len(edges) == 1 else merge(edge_row(*e) for e in edges)
            if row not in ids:
                ids[row] = len(new)
                new.append(row)
            current.append(ids[row])
        following, rows = current, new
        if fixed:
            back.append([rows[k][0] if rows[k] else 0 for k in current])
    if fixed:
        return tape, list(reversed(back))
    return merge(rows)


def slide(plan, seed, lo=0, hi=3000, cap=3000, max_y=80):
    if not lo <= hi <= cap:
        raise ValueError('invalid AT range')
    support = reverse(plan, seed, lo, cap, max_y)
    window = (1 << (hi+1)) - (1 << lo)
    zset = aset = 0
    cases = []
    for y in range(2*len(plan['tracks']), max_y+1):
        bits = support[y] & window if y < len(support) else 0
        zset |= bits
        aset |= bits << y
        cases.append(dict(Y=y, Z_mask_hex=hex(bits), count=bits.bit_count()))
    return dict(format='rta-rom-support-v1', certified=False, status='UNRESOLVED_FIELD_TRANSITIONS',
                seed=seed, lo=lo, hi=hi, current_cap=cap, max_y=max_y, cases=cases,
                bounded_Z_count=zset.bit_count(), bounded_A_count=aset.bit_count(),
                unknown_budget=0, meaning='conditional ROM attempt edges only; absolute Z bits; no safe exclusions')


def witness(plan, seed, z, y):
    if y < 0:
        raise ValueError('negative consumption')
    tape, back = reverse(plan, seed, z, z+y)
    j = next((j for j, bits in enumerate(back[0]) if (bits >> z) & 1), None)
    if j is None:
        return None
    events = plan['events']

    def recover(i, state, a):
        for move, failures, birth, succ in state['edges']:
            prefix = ()
            start = a
            if move != NONE:
                if not matches(events[move], tape, start):
                    continue
                prefix = (move,)
                start += events[move]['width']
            frontier = {start: prefix}
            for _ in range(plan['attempts_per_sample']+1-(birth != NONE)):
                following = {}
                for pos, path in frontier.items():
                    if birth == NONE or matches(events[birth], tape, pos):
                        end = pos if birth == NONE else pos+events[birth]['width']
                        child = next((s for s in succ if (back[i+1][s] >> end) & 1), None)
                        if child is not None or (not succ and end == z+y):
                            return child, path if birth == NONE else path+(birth,)
                    for f in failures:
                        if matches(events[f], tape, pos):
                            following[pos+events[f]['width']] = path+(f,)
                frontier = following
                if not frontier:
                    break
        raise AssertionError('reverse support has no replayable edge')

    path, trace, a = [], [], z
    for i, layer in enumerate(plan['layers']):
        path.append(j)
        state = layer[j]
        j, actions = recover(i, state, a)
        for k in actions:
            ev = events[k]
            end = a+ev['width']
            trace.append(dict(ev, sample=i, event_id=k, held_at_sample_entry=state['held'],
                              A_before=a, draws=tape[a+1:end+1]))
            a = end
    assert a == z+y
    return dict(certified=False, seed=seed, Z=z, Y=y, A=a, event_classes=path,
                events=trace, unknown_after=0, meaning='one conditional ROM attempt path, not ranked')
