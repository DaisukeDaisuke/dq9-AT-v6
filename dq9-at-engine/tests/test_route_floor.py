import unittest

from route_floor import common_gain, unordered


class FloorTests(unittest.TestCase):
    def test_permutation_and_nonoverlap(self):
        a = (1<<3)|(1<<6)
        b = 1<<2
        self.assertEqual(unordered(0,[a,b]),6)
        self.assertEqual(unordered(6,[a,b],True),0)
        self.assertEqual(unordered(0,[a,a]),6)
        with self.assertRaises(ValueError):
            unordered(0,[b,b])

    def test_constant_intervals(self):
        a = sum(1<<i for i in range(2,80,3))
        b = sum(1<<i for i in range(3,80,5))
        gain,blocks = common_gain([(1,[a,b]),(2,[b])],0,20)
        actual = [end for lo,hi,end in blocks for _ in range(lo,hi+1)]
        expected = []
        for x in range(21):
            expected.append(min(k for i in range(x+3,60) for j in range(i+2,60)
                                if ((a>>i & b>>j)|(b>>i & a>>j))&1
                                for k in range(j+4,70) if b>>k&1))
        self.assertEqual(actual,expected)
        self.assertEqual(gain,min(end-i for i,end in enumerate(expected)))
