"""Chapter 37: finite inverse example, not a video solver or an AT oracle."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from rta_birth_relation import birth_guards, raw_tape, read_groups
from rta_node_input import resources
from player.node_domains import read_nodes


H, M, S = 17, 18, 16  # node IDs, not array indices
SEEN = frozenset((M, S))


def fixture(rom):
    _, _, _, path_data, enc_data = resources(rom, 'F01', 'F01P00.bin')
    with TemporaryDirectory() as directory:
        path, enc = Path(directory) / 'path', Path(directory) / 'enc'
        path.write_bytes(path_data)
        enc.write_bytes(enc_data)
        nodes = read_nodes(path)
        groups = read_groups(enc, 20001)
    by_id = {n['id']: n for n in nodes}
    adj = [nodes[j]['id'] for j in by_id[H]['adj']]
    assert adj == [M, S]
    xyz = {n: by_id[n]['xyz'] for n in (H, M, S)}
    assert list(xyz.values()) == [(42, 1, -13), (38, 1, -5), (34, 1, -13)]
    assert all(by_id[n]['flags'] == 0 and by_id[n]['attr'] == 1 for n in xyz)
    hidden_species = {sp for g in groups for sp, weight in g['entries'] if weight}
    observed = {M: {56}, S: {1}, H: hidden_species}
    guards = {n: birth_guards(groups, by_id[n]['attr'], 1, sp) for n, sp in observed.items()}
    assert {g[0] for cases in guards.values() for g in cases} == {12}
    return xyz, adj, guards


def offsets(bits, minimum):
    # tape[0] is not a draw. Drop cursors without enough preceding words.
    bits &= -1 << minimum
    while bits:
        yield (bits & -bits).bit_length() - 1
        bits &= bits - 1


def reverse(tape, positions, data):
    """Generate only locally supported edges. Each bit is an absolute current A."""
    xyz, adj, guards = data
    window = sum(1 << a for a in set(positions))
    # State: remaining slots, current occupancy, shared Q12 error, suffix cost.
    current = {(3, occ, eps, 0): window for eps in (0, 1)
               for occ in (SEEN, SEEN | {H})}
    edges = defaultdict(list)
    roots = tuple(current)
    while current:
        previous = defaultdict(int)
        for state, mask in current.items():
            t, occ, eps, d = state
            if not t:
                continue

            def link(label, parent, support):
                if support:
                    edges[state].append((label, parent, support))
                    previous[parent] |= support

            # No attempt: do not inspect or consume any draw.
            if len(occ) < t:
                link('-', (t-1, occ, eps, d), mask)
            # Read the last species/group pair before constructing a predecessor.
            for b in sorted(occ):
                valid = 0
                for a in offsets(mask, d+2):
                    i = a-d
                    if any(lo <= tape[i-1] < hi and u <= tape[i] < v
                           for _, lo, hi, u, v in guards[b]):
                        valid |= 1 << a
                if not valid:
                    continue
                before = occ - {b}
                z = -8*4096 + eps
                pool = adj + ([H] if abs(z-xyz[H][2]*4096) > 5*4096 else [])
                free = [n for n in pool if n not in before]
                if b not in free:
                    continue
                # Only for the asserted geometry: +X has no positive score;
                # for -Z the positive scores rank H, then S; M is behind.
                winner = next((n for n in (H, S) if n in free), None) if t == 2 else None
                if winner is not None:
                    if winner == b:
                        link(b, (t-1, before, eps, d+2), valid)
                    continue
                # Fallback consumes even with one free node.
                keep = 0
                for a in offsets(valid, d+3):
                    if free[tape[a-d-2] % len(free)] == b:
                        keep |= 1 << a
                link(b, (t-1, before, eps, d+3), keep)
        current = previous

    # Intersect each edge with support from the empty entry. No cross-A splice.
    live = {}  # t=0 states occur only as parents of the earliest slot.
    for state in sorted(edges, key=lambda s: s[0]):
        live[state] = 0
        for _, parent, bits in edges[state]:
            if parent[0] == 0 and not parent[1]:
                live[parent] = window
            live[state] |= bits & live.get(parent, 0)
    return roots, edges, live


def paths(graph, a):
    """Unfold one current AT for display only; order is latest first."""
    roots, edges, live = graph

    def visit(state, labels):
        if not live.get(state, 0) & (1 << a):
            return
        if not state[0]:
            yield state[2], state[3], labels
            return
        for label, parent, bits in edges[state]:
            if bits & (1 << a):
                yield from visit(parent, labels + (label,))

    for state in roots:
        yield from visit(state, ())


if __name__ == '__main__':
    import sys
    # Synthetic connection, independent of the hypothetical observations.
    tape = raw_tape(1, 37)
    graph = reverse(tape, range(6, 38), fixture(sys.argv[1]))
    for a in range(6, 38):
        rows = list(paths(graph, a))
        if rows:
            print(a, rows)
