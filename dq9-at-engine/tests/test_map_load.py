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
                self.assertEqual(row['load_bounds'],[row['load_draws'][0],row['load_draws'][-1]])
                if 'markers' in row:
                    costs = db.load(zone,uncollected=True).draws
                    self.assertEqual(row['uncollected_load_bounds'],[costs[0],costs[-1]])
        self.assertEqual(len(db.zoom),18)
        for i,d in db.zoom.items():
            self.assertEqual(db.zoom_load(i).draws,d['landing_draws'])
            self.assertEqual(db.zoom_load(i,uncollected=True).draws,d['uncollected_landing_draws'])
        self.assertNotEqual(db.zoom['4']['xyz_q12'],db.zoom['5']['xyz_q12'])
        self.assertEqual(db.zoom_load(3,uncollected=True).draws,[3,4,5,6,7])
        self.assertEqual(db.load('F06',uncollected=True).draws,list(range(4,12)))

    def test_precompiled_lr_bounds(self):
        catalog = json.loads(CATALOG.read_text())
        sites = catalog['load_lr_chains']
        self.assertEqual(sites['container'],'0x02031eb4/0x0207cfec')
        paths = catalog['load_task_lr_paths']
        aliases = catalog['load_task_lr_aliases']
        self.assertEqual(aliases,{'npc_sprite_type4':'npc_sprite','container_ttt':'container'})
        self.assertEqual(set(paths),set(sites)|set(aliases))
        self.assertEqual(paths['marker'],['0x0219fbf8','0x0208fbd8'])
        npc = ['0x0219fbc8','0x021a3a4c','0x021a3924']
        self.assertEqual(paths['npc_sprite'],npc+['0x0203db4c','0x0203ccf0'])
        self.assertEqual(paths['npc_sprite_type4'],npc+['0x0203d8c8','0x0203ccf0'])
        self.assertEqual(paths['container'][1],'0x0207cca4')
        self.assertEqual(paths['container_ttt'][1],'0x0207cd68')
        for name,path in paths.items():
            suffix = sites[aliases.get(name,name)].split('/')
            self.assertEqual(path[-len(suffix):],suffix[::-1])
        for group in catalog['callers'].values():
            for c in group:
                self.assertEqual(int(c['lr'],16),int(c['bl'],16)+4)
                self.assertTrue(c['function'])
        west = catalog['maps']['20006']
        self.assertEqual(west['marker_area_uncollected_bounds'],
                         {'15':[[2,5]],'16':[[1,3]],'17':[[1,3]]})
        self.assertEqual(west['load_lr_bounds'],{k:([0,11] if k=='0x0208fbd8' else [0,0])
                                                 for k in sites.values()})
        for row in catalog['maps'].values():
            if 'unresolved' in row:
                self.assertNotIn('load_lr_bounds',row)
                continue
            by_lr = row['load_lr_bounds']
            self.assertEqual(set(by_lr),set(sites.values()))
            lo,hi = row['load_bounds']
            self.assertLessEqual(sum(a for a,b in by_lr.values()),lo)
            self.assertGreaterEqual(sum(b for a,b in by_lr.values()),hi)
            if 'marker_area_uncollected_bounds' in row:
                areas = row['marker_area_uncollected_bounds'].values()
                for g,profile in enumerate(row['markers']):
                    self.assertEqual([sum(p[g if len(p)>1 else 0][i] for p in areas) for i in (0,1)],profile)

    def test_all_sibling_calls_in_function_range(self):
        from validation.build_map_atlas import direct_paths
        # A BL at the final instruction has an LR just past the function.
        targets = {0x100:0x300,0x104:0x300,0x110:0x300,0x114:0x300,
                   0x108:0x400,0x304:0x500}
        limits = {0x100:0x110,0x300:0x320}
        paths = direct_paths([0x100,0x300,0x500],targets,limits)
        self.assertEqual(list(paths),[(0x104,0x304),(0x110,0x304)])
        with self.assertRaises(ValueError):
            direct_paths([0x100,0x300,0x600],targets,limits)

    def test_walk_edges_are_not_total_costs(self):
        db = Atlas()
        self.assertEqual(db.maps['20005']['uncollected_load_bounds'],[3,7])
        self.assertEqual(db.maps['20006']['load_bounds'],[0,11])
        west = db.walk_edges['F05>F06']
        self.assertEqual(west['exit_box_q12'],[[-119*4096,-111*4096],[-2048,18432],[-39*4096,-31*4096]])
        self.assertEqual(west['source_species'],[10,22,51,78,147])
        for key,base in [('F05>F06',[0]),('F06>D04',[2])]:
            edge = db.walk_edges[key]
            self.assertEqual(edge['source_reaction_draws'],0)
            self.assertEqual(edge['destination_nonmarker_draws'],base)
            self.assertEqual(edge['destination_uncollected_draws'],db.load(key.split('>')[1],uncollected=True).draws)
            self.assertIsNone(edge['total_draws'])

    def test_gap_keeps_the_suffix_of_the_same_parent(self):
        from validation.walk_cut import compare
        # The modeled endpoint can be later than the exit. -1+7 is 6,
        # but the +7 suffix belongs only to the first AT, not the second.
        report = compare({(10,-1,7),(11,-1,3),(12,10,5),(13,27,5)},set(range(4,12)))
        self.assertEqual(report,dict(arrow=[12],contact=[10],envelope=[10,12]))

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
