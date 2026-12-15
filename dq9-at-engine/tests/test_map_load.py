import unittest

from map_load import Load, MapLoads, npc_draws, placements


class MapLoadTests(unittest.TestCase):
    def test_base_and_conditional_removal(self):
        rows = [(3,[7,1,0,0,0,0]), (3,[8,1,0,0,0,0]),
                (5,[4,3,1,4,3,3,2,7,2,0,0,0,0]),
                (4,[4,3,2,0,8,1,0,0,0,0]), (4,[4,3,2,1,7,2])]
        for story,night,expected in [([4,3,1],False,{1,2}),([4,3,2],False,{2}),
                                     ([4,3,2],True,{1}),([4,3,3],False,{1,2}),
                                     ([4,3,4],False,{1})]:
            self.assertEqual(placements(rows,7,story,night,{},False),(expected,expected))

    def test_flags_and_sprites(self):
        rows = [(3,[7,1,0,0,0,0]), (3,[7,2,0,0,0,0]),
                (17,[65626,1,2,7,3,0,0,0,0]), (17,[65625,1,2,8,1,0,0,0,0])]
        data = [(3,[1,2]), (3,[2,1]), (3,[3,5]), (3,[4,0])]
        def pairs(flags):
            return npc_draws(data,*placements(rows,7,[4,3,2],False,flags,False))
        self.assertEqual(pairs({}),((1,1),(2,1),(3,1)))
        self.assertEqual(pairs({'65626':True,'65625':False}),((3,1),))
        self.assertEqual(pairs({'65626':False,'65625':True}),((1,1),))
        with self.assertRaises(ValueError):
            pairs({'65626':'false'})

    def test_no_filling_holes_or_double_count(self):
        first = Load('town',1,((0,0),(1,1)),(0,0))
        self.assertEqual(first.draws,[1,3])
        class Fixtures:
            def load(self, key):
                return first if key == 'town' else Load(key,0,((0,0),),(2,3))
        result = MapLoads.route(Fixtures(),[dict(key='town'),dict(key='field')])
        self.assertEqual(result['load_draws'],[3,4,5,6])

    def test_unknown_quest_cannot_force_placement(self):
        rows = [(14,[9,3,2,7,2,0,0,0,0]),(14,[9,-1,2,7,1,0,0,0,0])]
        self.assertEqual(placements(rows,7,[1,1,1],False,{},False),(set(),{1,2}))
        self.assertEqual(placements(rows,7,[1,1,1],False,{},True),({1},{1}))
