import unittest
from enc_route import EncounterIndex, read_ranges

def g(id,time,mask):
    return dict(id=id,time_flag=time,terrain_mask=mask)

class SelectorTest(unittest.TestCase):
    def test_unknown_phase_union_including_fallback(self):
        groups=[g(1,0,1),g(2,1,2)]
        self.assertEqual(EncounterIndex.select(groups,None,1),groups)
    def test_phase_and_terrain(self):
        groups=[g(1,0,1),g(2,1,1),g(3,2,2)]
        self.assertEqual([v["id"] for v in EncounterIndex.select(groups,False,1)],[1])
        self.assertEqual([v["id"] for v in EncounterIndex.select(groups,True,1)],[2])
        self.assertEqual([v["id"] for v in EncounterIndex.select(groups,None,2)],[3])
    def test_settlement_and_hostile_village(self):
        i=EncounterIndex.__new__(EncounterIndex)
        i.maps={"村":[1],"カズチャ村":[2],"未知の場所":[3]}
        i.by_zone={1:{"maplist_section_jp":"M"},2:{"maplist_section_jp":"M"},3:{"maplist_section_jp":"F"}}
        i.groups={2:{106:dict(id=106,time_flag=2,terrain_mask=0,weights={104:5})}}
        i.approved={106:{104}}
        self.assertTrue(i.route("村")["settlement"])
        self.assertFalse(i.route("カズチャ村")["settlement"])
        self.assertEqual(i.route("カズチャ村")["table_ids"],[106])
        self.assertEqual(i.route("未知の場所")["state"],"no-normal-field-table")
        self.assertEqual(i.route(None)["state"],"unknown")
    def test_unapproved_not_settlement(self):
        i=EncounterIndex.__new__(EncounterIndex)
        i.maps={"村":[1]};i.by_zone={1:{"maplist_section_jp":"M"}}
        i.groups={1:{300:dict(id=300,time_flag=2,terrain_mask=0,weights={10:1})}}
        i.approved={}
        r=i.route("村")
        self.assertFalse(r["ready"]);self.assertFalse(r["settlement"])
        self.assertEqual(r["unapproved_table_ids"],[300])

if __name__=="__main__":
    unittest.main()