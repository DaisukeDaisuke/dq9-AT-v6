"""Compare chapters 37, 38 and 40 with the inverse functions called by live.py.

These are finite hypothetical observations, not an RTA identification test.
"""
from collections import defaultdict
from dataclasses import replace
import sys

from live import bind_observations, join_offsets
from run import resources, union
from shrine import Branch, Q, Tape, numbers, opportunity, update
from validation.reverse_draw_example import fixture, paths, reverse


def check(rom):
    nodes, groups = resources(rom, [20001])[20001]
    ids = {node['id']: n for n, node in enumerate(nodes)}
    m, s = ids[18], ids[16]
    tape = Tape(1, 48)
    x, left, up = (Q, 0, 0), (-Q, 0, 0), (0, 0, -Q)

    # Compare complete histories, including skipped opportunities. The reference
    # constrains the right end; update receives a window on the left instead.
    window = range(6, 38)
    graph = reverse(tape.raw, window, fixture(rom))
    expected = {(a, *row) for a in window for row in paths(graph, a)}
    actual = set()
    for eps in (0, 1):
        pos = (42*Q, Q, -8*Q + eps)
        steps = [opportunity(nodes, pos, v, 1, time=i) for i, v in enumerate((x, up, x), 1)]
        result = update(tape, nodes, groups, Branch(str(eps)), (1 << 38)-1, steps, {m: 56, s: 1})
        for b, bits in result.items():
            born = {a.born_at: nodes[a.node]['id'] for a in b.actors}
            history = tuple(born.get(i, '-') for i in (3, 2, 1))
            actual.update((a, eps, b.y, history) for a in numbers(bits) if a in window)
    assert actual == expected and len(actual) == 14, actual ^ expected
    print('37: matching histories', len(actual), 'A', sorted({row[0] for row in actual}))

    # First observe M only. Bind S at its ORIGINAL draw in a later observation,
    # without adding another opportunity. Compare two time labels separately.
    by_id = {g['id']: g for g in groups}
    for dt in (1.5, .001):
        for eps in (0, 1):
            empty = Branch(str(eps))
            pos = (42*Q, Q, -8*Q + eps)
            steps = [opportunity(nodes, pos, v, 1, time=t) for t, v in ((1, left), (1+dt, up))]
            entry = (1 << 32)-1
            result = update(tape, nodes, groups, empty, entry, steps, {m: 56})
            if eps:
                assert not result
                continue
            (branch, bits), = result.items()
            assert branch.y == 5 and list(numbers(bits)) == [9, 12, 14, 16, 25, 27, 28, 29, 36]
            saved = defaultdict(lambda: defaultdict(int))
            join_offsets(saved, empty, {(): entry}, branch, bits, [0])
            (parent, rows), = saved.items()
            assert rows == {tuple(3 if a.node == s else 0 for a in parent.actors): bits}
            guards = {a.node: {(a.box, a.born_at)} for a in parent.actors}
            for species, wanted in ((1, [9, 14, 16, 25, 27]), (56, [12, 28])):
                match = {m: 56, s: species}
                linked, reads = bind_observations(tape, by_id, parent, rows, match, guards)
                after = update(tape, nodes, groups, linked, union(reads.values()), [], match)
                assert list(numbers(union(after.values()))) == wanted
                print('38: dt', dt, 'S species', species, 'A', wanted)

    # Same two opportunities and 320 translations. Change only the position
    # of an explicitly supplied consumer, not the number of field replays.
    for extra, wanted in ((None, {(9, 3, 12), (9, 5, 14), (11, 5, 16), (13, 3, 16)}),
                          (0, {(10, 6, 16), (12, 4, 16)}),
                          (1, {(9, 4, 13), (9, 6, 15), (11, 6, 17), (13, 4, 17)})):
        triples, supporting_14 = set(), set()
        for z in range(-32607, -32287):
            pos = (42*Q + Q//2, Q, z-480)
            steps = [opportunity(nodes, pos, v, 1) for v in (up, x)]
            if extra is not None:
                steps[extra] = replace(steps[extra], after=(1,))
            result = update(tape, nodes, groups, Branch(str(z)), (1 << 14)-(1 << 9), steps, {m: 56})
            for b, bits in result.items():
                triples.update((a-b.y, b.y, a) for a in numbers(bits))
                if bits & (1 << 14):
                    supporting_14.add(int(b.path))
        if extra is None:
            assert supporting_14 == set(range(-32607, -32390))
            print('40: initial z supporting A=14', len(supporting_14), 'of 320')
        assert triples == wanted, triples
        print('40–42: extra after slot index', extra, '(Z,Y,A)', sorted(triples))


if __name__ == '__main__':
    check(sys.argv[1])
