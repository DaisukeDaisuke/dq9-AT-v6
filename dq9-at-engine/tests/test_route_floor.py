import unittest

from map_load import Atlas
from route_floor import common_gain, episode_load, unordered


class FloorTests(unittest.TestCase):
    def test_only_documented_normal_loads(self):
        atlas = Atlas()
        self.assertEqual(episode_load(dict(zone=7301,load=10),atlas),14)
        self.assertEqual(episode_load(dict(zone=7301,load_on_entry=True),atlas),14)
        self.assertEqual(episode_load(dict(zone=7301,seen=[[42,15]]),atlas),0)
        self.assertEqual(episode_load(dict(zone=100,load=20),atlas),20)
        self.assertEqual(episode_load(dict(zone=20006,load=21),atlas),0)
        with self.assertRaises(ValueError):
            atlas.check_rom(b'wrong ROM')
        unresolved = next(zone for zone,row in atlas.maps.items() if 'unresolved' in row)
        with self.assertRaises(ValueError):
            episode_load(dict(zone=unresolved,load=25),atlas)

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
