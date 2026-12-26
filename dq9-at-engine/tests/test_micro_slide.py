import unittest
from dataclasses import replace

from field import Tick, Unresolved
from field_slide import Slide
from micro_slide import MicroSlide, Observation, Segment, by_lane
from shrine import Tape, numbers
from tests.test_field import GROUP12, NODES, NORTH, P, Q, RULES, WEST, bits, step


MON = Observation(1, (56,), (-5*Q, -4*Q, 2*Q, 4*Q))
OTHER = Observation(2, (56,), (-9*Q, -7*Q, -6*Q, -4*Q))


def session(cap=128, **kwargs):
    return MicroSlide(Slide(Tape(1, cap), NODES, [GROUP12], RULES),
                      {i: (bits(*range(8, 32)), 0) for i in (0, 1)}, **kwargs)


def interval(dag, a, b, pickup=()):
    result = {}
    for i in dag.rows:
        xyz = (*P[:2], P[2]+i)
        ts = tuple(replace(step(t, WEST if t <= 20 else NORTH), xyz=xyz,
                           pickup=(0, 2) if t in pickup else (0,)) for t in range(a+1, b+1))
        result[i] = Segment(ts, xyz)
    return result


class FeedbackTests(unittest.TestCase):
    def test_hidden_occupant_and_past_pose(self):
        dag = session()
        dag.update(1., interval(dag, 0, 20), [()])
        self.assertEqual(set(dag.rows), {0, 1})
        self.assertEqual(dag.bits.bit_count(), 24)
        first = dag.update(2., interval(dag, 20, 40), [(MON,)])
        self.assertEqual(list(numbers(dag.bits)), [14, 16, 25, 27, 28, 29, 36])
        self.assertEqual(first['lanes'], 1)
        # A new observation names the old, unseen occupant, not another birth.
        last = dag.update(2.05, interval(dag, 40, 41), [(OTHER,)])
        self.assertEqual(last['current_AT'], 28)
        self.assertEqual(last['status'], 'UNIQUE_IN_MODEL')
        self.assertFalse(last['certified'])
        self.assertEqual([by_lane(c) for c in dag.feedback()],
                         [{0: 1 << v} for v in (23, 25, 28, 28)])
        self.assertEqual([a['B'] for a in dag.explain(28)['births']], [25, 28])
        self.assertEqual(first['distinct_A'], 7)  # no hindsight in the old report

    def test_joint_frames_and_no_cross_parent_splice(self):
        left = session()
        right = session()
        both = session()
        a = (MON, replace(OTHER, species=(1,)))
        b = (replace(MON, species=(1,)), OTHER)
        for d, frames in [(left, [a]), (right, [b]), (both, [a, b])]:
            d.update(2., interval(d, 0, 40), frames)
        self.assertEqual(both.bits, left.bits | right.bits)
        self.assertFalse(both.bits & bits(28))
        # With no time passing, repeating an old sight at a later image must
        # constrain the existing B without adding any consumption.
        both.update(2.01, interval(both, 40, 40), [(MON,)])
        self.assertEqual(both.bits, left.bits)
        self.assertNotEqual(both.bits, 0)
        both.update(2.02, interval(both, 40, 40), [(OTHER,)])
        self.assertEqual(both.decision()['status'], 'CONTRADICTION')

    def test_reconverged_tail_and_reread(self):
        dag = session()
        dag.update(1., interval(dag, 0, 20, (2,)), [()])
        dag.update(2., interval(dag, 20, 40, (21, 40)), [(MON,)])
        dag.update(2.01, interval(dag, 40, 40), [(OTHER,)])
        # Independent finite calculation: do not multiply marginal supports.
        expected = {}
        raw = dag.model.tape.raw
        for z in range(8, 32):
            for before in (0, 2):
                for between in (0, 2):
                    b1 = z+before+2
                    b2 = b1+between+3
                    if all(10924 <= raw[i] < 20286 for i in (b1, b2)):
                        for a in (b2, b2+2):
                            expected.setdefault(a, set()).add((z, b1, a, a))
        self.assertEqual(dag.bits, bits(*expected))
        self.assertTrue(any(len(paths) > 1 for paths in expected.values()))
        for a, paths in expected.items():
            self.assertEqual([by_lane(c) for c in dag.feedback(bits(a))],
                             [{0: bits(*vs)} for vs in zip(*paths)])
            w = dag.explain(a)
            self.assertIn((w['Z'], w['births'][0]['B'], a, a), paths)

    def test_background_and_species_set(self):
        dag = session()
        dag.update(2., interval(dag, 0, 40), [(), (replace(MON, species=(1, 56)),)])
        self.assertEqual(set(dag.rows), {0, 1})
        dag.update(2.01, interval(dag, 40, 40), [(MON, OTHER)])
        self.assertEqual(dag.decision()['current_AT'], 28)

    def test_transfer_resets_leases_not_previous_support(self):
        dag = session()
        dag.update(2., interval(dag, 0, 40), [(MON,)])
        old = dag.bits
        new = Slide(dag.model.tape, NODES, [GROUP12], RULES)
        with self.assertRaises(Unresolved):
            dag.transfer(3., new, {0: (P, 950)}, lambda *_: None)
        self.assertEqual(dag.bits, old)
        dag.transfer(3., new, {0: (P, 950)}, lambda *_: [0, 2])
        self.assertEqual(dag.bits, old | (old << 2))
        self.assertFalse(next(iter(dag.rows[0])).actors)
        dag.update(3.05, {0: Segment((step(61),), P)}, [(OTHER,)])
        self.assertTrue(dag.bits)
        for a in numbers(dag.bits):
            w = dag.explain(a)
            z0, past, z, current = w['cuts']
            self.assertEqual((z0, z, current), (past-5, a-2, a))
            self.assertEqual(w['Y'], 2)
            self.assertIn(z-past, (0, 2))
            self.assertEqual([r['B'] for r in w['births']], [past-3, past, a])
            self.assertEqual(w['births'][1]['tracks'], (1,))
            self.assertEqual(by_lane(dag.feedback(bits(a))[1])[0], old & bits(a-2, a-4))

    def test_limit_and_missing_input_do_not_certify(self):
        dag = session(graph_budget=2)
        with self.assertRaises(ValueError):
            dag.update(2., {}, [(MON,)])
        with self.assertRaises(Unresolved):
            dag.update(2., interval(dag, 0, 40), [(MON, OTHER)])
        self.assertEqual(dag.decision()['status'], 'UNRESOLVED')
        self.assertEqual(dag.times, [])
        dag.graph_budget = 500
        dag.update(2., interval(dag, 0, 40), [(MON, OTHER)])
        self.assertEqual(dag.decision()['current_AT'], 28)
        with self.assertRaises(ValueError):
            dag.update(2.1, interval(dag, 39, 42), [()])
        dag = session(cap=32)
        with self.assertRaises(Unresolved):
            dag.update(2., interval(dag, 0, 40), [(MON,)])
        self.assertIsNone(dag.decision()['current_AT'])

    def test_twenty_thousand_window(self):
        # Synthetic straight chain, forced positive-direction selector, test
        # fixture only. The solver gets images' relative observations, no Z.
        nodes = [dict(id=i, xyz=(8*i, 0, 0), adj=[i+1], flags=0, attr=1) for i in range(11)]
        nodes[-1]['adj'] = []
        group = dict(id=20, attr=3, tod=0, delay=0, entries=[(88, 6), (51, 3), (10, 4), (147, 4)])
        tape = Tape(1, 20050)
        dag = MicroSlide(Slide(tape, nodes, [group], {}), {'route': ((1 << 20000)-1, 0)})
        # Generate observations independently of the engine's interval compiler.
        def visible(raw):
            bucket = max(0, raw-1)*17//32767
            return 88 if bucket < 6 else 51 if bucket < 9 else 10 if bucket < 13 else 147
        hidden = 1234
        for i in range(10):
            p = (8*i*Q, 0, 0)
            ticks = tuple(Tick(i*20+t, p, (Q, 0, 0), i, 1, 50, 0) for t in range(1, 21))
            o = Observation(i+1, (visible(tape.raw[hidden+2*i+2]),), (7*Q, 9*Q, -Q, Q))
            dag.update(20*(i+1), {'route': Segment(ticks, p)}, [(o,)])
            self.assertTrue(dag.bits & (1 << (hidden+2*i+2)))
        self.assertEqual(dag.decision()['current_AT'], hidden+20)
        self.assertEqual(by_lane(dag.feedback()[0]), {'route': 1 << hidden})


if __name__ == '__main__':
    unittest.main()
