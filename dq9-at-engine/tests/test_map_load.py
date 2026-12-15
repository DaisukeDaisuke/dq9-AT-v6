import unittest

from map_load import Atlas, CATALOG, Load, MapLoads, membership, npc_draws, placement_rules
import json


def placements(rows, zone, *conditions):
    return membership(placement_rules(rows,zone),*conditions)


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
        data = {1:False, 2:True, 3:False, 4:True}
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

    def test_catalog_covers_nonzero_ids_and_zoom(self):
        db = Atlas()
        self.assertEqual(len(db.maps),871)
        self.assertNotIn('0',db.maps)
        for zone,row in db.maps.items():
            if 'unresolved' in row:
                self.assertIsNone(row['load_draws'])
                with self.assertRaises(ValueError):
                    db.load(zone)
            else:
                self.assertEqual(db.load(zone).draws,row['load_draws'])
        self.assertEqual(len(db.zoom),18)
        for i,d in db.zoom.items():
            self.assertEqual(db.zoom_load(i).draws,d['landing_draws'])
            self.assertEqual(db.zoom_load(i,uncollected=True).draws,d['uncollected_landing_draws'])
        self.assertNotEqual(db.zoom['4']['xyz_q12'],db.zoom['5']['xyz_q12'])
        self.assertEqual(db.zoom_load(3,uncollected=True).draws,[3,4,5,6,7])
        self.assertEqual(db.load('F06',uncollected=True).draws,list(range(4,12)))

    def test_shared_placement_conditions(self):
        db = Atlas()
        self.assertEqual(db.load('C04M05').draws,[5])  # later span covers removal
        self.assertEqual(db.load('X05M05').draws,[20])  # IDs 120 and 133 swap
        self.assertEqual(db.load(7402).draws,list(range(25,31)))
        row = db.maps['7402']
        row['npc'] = {
            '1':dict(sprite=True,rules=[dict(present=True,night=True)]),
            '2':dict(sprite=True,rules=[dict(present=True,night=False)]),
            '3':dict(sprite=False,rules=[dict(present=True,flags={'1':True})]),
            '4':dict(sprite=False,rules=[dict(present=True,flags={'1':False})]),
        }
        self.assertEqual(db.load(7402).draws,[4])  # container + one sprite + one 3D

    def test_exact_triples_are_not_packed_scores(self):
        db = Atlas()
        db.maps['7402']['npc'] = {
            '1':dict(sprite=True,rules=[dict(present=True,span=[4032,4032])]),
            '2':dict(sprite=False,rules=[dict(present=True,story=[4,3,2])]),
        }
        self.assertEqual(db.load(7402,[4,2,12]).draws,[3])
        self.assertEqual(db.load(7402,[4,3,2]).draws,[4])
        self.assertEqual(db.load(7402).draws,[1,3,4])

    def test_first_shrine_and_reentry(self):
        db = Atlas()
        steps = json.loads((CATALOG.parents[1]/'examples/shrine-loads.json').read_text())
        route = db.route(steps)
        self.assertEqual([row['draws'] for row in route['loads']],[[2],[1],[0],[29]])
        self.assertEqual(route['load_draws'],[32])
        self.assertEqual(db.load(7402,[4,3,2],False).draws,[29,30])
        self.assertEqual(db.load(7402,[4,3,3],False).draws,[27,28])
        self.assertEqual(db.load(7402,[4,3,4],False).draws,[27])
        self.assertEqual(db.load(7401,[4,3,2],False,flags={'65625':True,'65626':False}).draws,[1])

    def test_unknown_quest_cannot_force_placement(self):
        rows = [(14,[9,3,2,7,2,0,0,0,0]),(14,[9,-1,2,7,1,0,0,0,0])]
        self.assertEqual(placements(rows,7,[1,1,1],False,{},False),(set(),{1,2}))
        self.assertEqual(placements(rows,7,[1,1,1],False,{},True),({1},{1}))
