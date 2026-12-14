import unittest
from shrine import Branch, Q, Tape, first_spawn, numbers, opportunity, update


NODES = [dict(id=i, xyz=xyz, flags=0, attr=1, adj=adj) for i, xyz, adj in (
    (17, (42,1,-13), [1,2]), (18, (38,1,-5), [0]), (16, (34,1,-13), [0]))]
GROUP = dict(id=12, entries=[(1,7),(56,6),(57,5),(63,3)], tod=0, attr=1)


class ReverseTests(unittest.TestCase):
    def setUp(self):
        self.tape = Tape(1, 500)

    def observe(self, z, p, tail=0):
        steps = [opportunity(NODES, (42*Q+Q//2,Q,z-480), facing, 1)
                 for facing in [(0,0,-Q),(Q,0,0)]]
        return update(self.tape, NODES, [GROUP], Branch(str(z)), 1<<p, steps, {1:56}, tail)

    def test_hidden_birth_and_position(self):
        for z, expected in [(-32391, {(3,12),(5,14)}), (-32390,{(3,12)})]:
            result = self.observe(z,9)
            self.assertEqual({(b.y,a) for b,m in result.items() for a in numbers(m)}, expected)
            if z == -32391:
                hidden, = [b for b in result if b.y == 5]
                self.assertEqual([(a.node,a.age) for a in hidden.actors], [(1,0),(2,3)])

    def test_tail_and_reobservation(self):
        for d in (0,1,2):
            result = self.observe(-32391,11,d)
            b, = result
            self.assertEqual(result[b], 1<<(16+d))
            self.assertEqual(update(self.tape,NODES,[GROUP],b,result[b],[],{1:56}),result)
            self.assertFalse(update(self.tape,NODES,[GROUP],b,result[b],[],{1:1}))

    def test_first_birth_not_first_matching_raw(self):
        group = dict(id=30,entries=[(31,5),(108,5),(83,5),(3,1)],delay=3,tod=2)
        trace = [(33,(42*Q,Q,-13*Q),(-Q,0,0))]*150
        hit = first_spawn(self.tape, 1<<34, NODES, group, trace)
        self.assertEqual(hit['worst_ms'], 3003)
        self.assertEqual(hit['births'][0]['species_offset'], 62)
        both = first_spawn(self.tape, 3<<34, NODES, group, trace)
        self.assertEqual((both['hits'], both['misses'], both['common']), (1,1,False))
        self.assertEqual(first_spawn(self.tape,1<<34,NODES,group,trace[:90])['pending'],1)
