"""Conditional slide of a species observation onto an already numbered tape.

Input is one history's allowed B positions, not its current AT. No assumption
about when a fragment was born, how many enemies exist, or the actual seed.
"""
import argparse
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np

from .palettes import GROUPS, tables


def scaled(raw, n):
    return np.trunc(n * ((raw.astype(np.float64) - 1) / 32767.)).astype(int)


def bits(flags):
    return int.from_bytes(np.packbits(flags, bitorder='little'), 'little')


class DrawIndex:
    """Shared B masks. R[0] is a sentinel. R[B-1] selects group, R[B] species."""
    def __init__(self, tape, db):
        tape = np.asarray(tape)
        if (tape.ndim != 1 or len(tape) < 3 or tape.dtype.kind not in 'iu'
                or np.any((tape[1:] < 0) | (tape[1:] > 32767))):
            raise ValueError('Expected a one-based 15-bit tape')
        self.previous = tape[1:-1]
        self.mask = {}
        for g, row in db.items():
            ids = np.asarray(row)[scaled(tape[2:], len(row))]
            self.mask[g] = {sid: bits(ids == sid) << 2 for sid in set(row)}
        self.groups = {}

    def restrict(self, prior_b, eligible, species=None):
        """Return B masks per (group, species), never merge distinct histories.

        eligible is the ROM-ordered list BEFORE the wait gate. Reject a late
        group after selection, not by rescaling the group draw. None means an
        assumed birth with unknown species; [] is not an observation to apply.
        """
        if prior_b < 0 or prior_b & 3 or prior_b.bit_length() > len(self.previous) + 2:
            raise ValueError('B outside available tape')
        if species is not None and not species:
            raise ValueError('Abstention: do not require a birth')
        n = len(eligible)
        if not n:
            return {}
        if n not in self.groups:
            ix = scaled(self.previous, n)
            self.groups[n] = [bits(ix == i) << 2 for i in range(n)]
        result = {}
        for g, selected in zip(eligible, self.groups[n]):
            for sid, matches in self.mask[g].items():
                if species is None or sid in species:
                    b = prior_b & selected & matches
                    if b:
                        result[g, sid] = b
        return result


def example_tape(n):
    state = 1  # same illustrative origin as ch. 40, not the video's seed
    out = [0]
    for _ in range(n):
        state = (0x41c64e6d * state + 0x3039) & 0xffffffff
        out.append((state >> 16) & 32767)
    return out


def example(path, db):
    from .revisit import bound_rows

    # Fixed sensitivity test, not a search for a favourable assignment of B.
    first, later = [s for row in bound_rows(path, 'TW') if row['f'] in (447, 459)
                    for s in row['spots'] if s['id'] == 7]
    if first['segment'] is None or first['segment'] != later['segment']:
        raise ValueError('Example requires a proposed link')
    index = DrawIndex(example_tape(5001), db)
    prior = ((1 << 5000) - 1) << 2  # p=0..4999, B=p+2
    for short in (False, True):
        # Alternative histories, each with just one eligible group. Under the
        # short-clock assumption the histories selecting 22/23 cannot succeed.
        groups = [g for g in GROUPS['W'] if not short or g in (20, 21)]
        branches = {key: b for g in groups for key, b in index.restrict(prior, [g]).items()}
        for label, ids in [('unknown', None), ('447', first['bound']), ('459', later['bound'])]:
            if ids is not None:
                if not ids:
                    raise ValueError('Example requires both observations')
                branches = {key: b for key, b in branches.items() if key[1] in ids}
            per_group = {g: reduce(or_, (b for (h, _), b in branches.items() if h == g), 0)
                         for g in groups}
            # In this toy comparison only, allow both tails for every branch.
            a = reduce(or_, (b | (b << 2) for b in branches.values()), 0)
            print('short' if short else 'open', label, ids,
                  {g: b.bit_count() for g, b in per_group.items()},
                  'B', reduce(or_, branches.values(), 0).bit_count(), 'A', a.bit_count())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('enc', type=Path)
    args = parser.parse_args()
    example(args.out, tables(args.enc))


if __name__ == '__main__':
    main()
