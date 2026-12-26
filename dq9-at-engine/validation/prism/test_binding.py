"""Small synthetic checks; no ROM, recording, labels or real AT required."""
from collections import Counter
import unittest

import numpy as np

from .binding import Binding
from .draw import DrawIndex, example_tape, scaled


class BindingTest(unittest.TestCase):
    def test_stale_vote_and_reappearance(self):
        bind = Binding()

        def update(f, ids, **counts):
            spot = dict(id=6, confirm=ids, counts=Counter(counts))
            bind.step(dict(f=f, spots=[spot]))
            return spot['bound'], spot['segment']

        self.assertEqual(update(0, [22], cyan=11), ([22], 0))
        self.assertEqual(update(3, [22], red=30), ([], None))
        self.assertEqual(update(6, [78], red=30), ([78], 6))
        self.assertEqual(update(18, [78], red=30), ([78], 18))
        self.assertEqual(update(21, [10, 145], purple=30), ([10, 145], 21))
        self.assertEqual(update(24, [10], purple=30), ([10], 21))

    def test_segment_to_field_observations(self):
        from .micro import observations
        names = {}
        def image(f, start, ids):
            spot = dict(id=3, segment=start, bound=ids, x=20, y=60)
            return observations(dict(f=f, spots=[spot]), names, 32, 'first')

        a, = image(60, 60, [10, 145])
        b, = image(66, 60, [10])
        self.assertEqual((a.track, a.species), (b.track, (10, 145)))
        self.assertTrue(a.span)
        self.assertFalse(b.span)
        self.assertEqual(image(69, None, []), ())
        c, = image(75, 75, [78])
        self.assertNotEqual(a.track, c.track)

    def test_prior_applies_to_entry_not_current_at(self):
        from field import Unresolved
        from .micro import entry_domain

        # P's two illustrative witnesses have different Y. This is a boundary
        # test, not evidence that the recording really attained this floor.
        def surviving(lower):
            z = entry_domain(0, 19999, {'initial': [0, 3000], 'lower': lower})
            return [a for a, y in [(2502, 25), (11001, 44)] if z >> (a-y) & 1]
        self.assertEqual(surviving(2477), [2502, 11001])
        self.assertEqual(surviving(2478), [11001])
        self.assertEqual(surviving(10957), [11001])
        self.assertEqual(surviving(10958), [])
        with self.assertRaises(Unresolved):
            entry_domain(0, 4999, {'lower': 5000})

    def test_draw_bins(self):
        raw = np.arange(32768, dtype=np.uint16)
        for n in (1, 2, 3, 4, 9, 11, 15, 17):
            # Independent integer check including raw=0 (truncate towards zero).
            np.testing.assert_array_equal(scaled(raw, n), np.maximum(0, raw.astype(int)-1)*n//32767)

    def test_branch_order_and_tail(self):
        tape = example_tape(200)
        db = {21: (88, 10, 10), 22: (145, 88, 10), 23: (256, 88)}
        idx = DrawIndex(tape, db)
        prior = sum(1 << j for j in range(2, 201, 3))
        for order, d in [([22, 21], 0), ([21, 22, 23], 2)]:
            expect = {}
            for j in range(2, 201, 3):
                g = order[max(0, tape[j-1]-1)*len(order)//32767]
                sid = db[g][max(0, tape[j]-1)*len(db[g])//32767]
                if sid in (10, 145):
                    expect[g, sid] = expect.get((g, sid), 0) | (1 << (j+d))
            got = idx.restrict(prior, order, [10, 145])
            self.assertEqual({k: b << d for k, b in got.items()}, expect)
        with self.assertRaises(ValueError):
            idx.restrict(prior, [21], [])
        with self.assertRaises(ValueError):
            idx.restrict(1 << 201, [21])
        self.assertEqual(idx.restrict(prior, [23], [10]), {})


if __name__ == '__main__':
    unittest.main()
