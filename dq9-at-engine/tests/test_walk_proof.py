import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from approach import Lane
from field import Field, Monster, Pose, Unresolved
from field_slide import Edge, Slide, Support, cut_widths, merge
from live import Online, arrival
from map_load import Atlas
from player.approach import Crossing, Path, Walk
from player.movement import Motion, PI, diff
from run import warp_traces
from shrine import Tape
from tests.test_field import GROUP12, NODES, P, Q, RULES, WEST, bits, step
from tests.test_pickup_timer import timer
from walk_proof import WalkProof


class Straight:
    table = [(0,Q)]*4096
    step = Motion.step


def conditions(other=None):
    last = dict(stage2_wait_ms=101)
    if other is not None:
        last['other_draws'] = other
    return {'F05>F06':dict(uncollected=True,stage2_wait_ms=0,other_draws=[0]),
            'F06>first_shrine':last}


class WalkTests(unittest.TestCase):
    def setUp(self):
        self.atlas = Atlas()
        self.proof = WalkProof(self.atlas,conditions([0]))
        self.slide = Slide(Tape(1,300),NODES,[GROUP12],RULES)

    def test_generation_before_move_enemy_after_move(self):
        self.assertEqual((diff(0,PI),diff(PI,0)),(PI,-PI))
        f = Field(clock=950)
        far = (P[0]+50*Q,P[1],P[2])
        t = replace(step(1),xyz=far,home=2,before=Pose(P,WEST,0))
        (born,mask), = self.slide.generation(f,1,t)
        self.assertEqual((born.actors[0].held,mask),(2,4))
        # The same tick retires that slot relative to the POST-move position.
        (end,mask), = self.slide.advance(f,1,t)
        self.assertEqual((end.actors,mask),((),4))

    def test_gate_latches_after_movement_and_release_keeps_target(self):
        warp = dict(source='D04M01',raw=P,facing=0)
        # Expose the yaw table index directly, independently of the ROM LUT.
        assets = SimpleNamespace(entries={'D04M02':[warp]},dpad=(PI,0),atan=[],
                                 sincos=[(i,Q) for i in range(4096)])
        cfg = dict(up=[1],down=[0],ticks=2,true_ms=33,updates=7,blocked_updates=2)
        with patch('rom.rom_assets.Assets',return_value=assets):
            (_,trace), = warp_traces(None,cfg)
        yaw = [f[0] for _,_,f in trace]
        self.assertEqual(yaw[:4],[0]*4)
        self.assertTrue(0<yaw[4]<yaw[5]<yaw[6])
        self.assertEqual(trace[4][1],P)  # first movement used old speed zero
        self.assertNotEqual(trace[5][1],P)

    def test_contact_is_inclusive_and_blocks_only_subsequent_generation_and_scan(self):
        box = [(x,x) for x in P]
        box[2] = (P[2]+160,P[2]+160)
        w = Walk(Straight(),dict(xyz=P,yaw_signed=0),NODES,Path(0,'global',0,0),
                 dict(true_ms=33,ticks=2),1,exit_box=box)
        calls = []
        for i in range(5):
            w.step(i,0 if i<3 else PI,lambda dt:calls.append(dt) or (0,))
        self.assertEqual(w.crossing,Crossing(2,3,(*P[:2],P[2]+160)))
        self.assertEqual([t.generate for t in w.pending],[True]*3+[False]*2)
        self.assertEqual(calls,[33]*3)
        self.assertEqual(w.pending[2].before.xyz,P)
        self.assertEqual(w.pending[3].before.xyz,w.pending[2].xyz)
        self.assertTrue(all(t.move for t in w.pending))
        self.assertEqual((w.state.speed,w.state.yaw),(0,0))

    def test_wait_gate_does_not_drop_unresolved_parent(self):
        walk = SimpleNamespace(crossing=Crossing(10,1,P),index=5,fade_ms=100)
        actor = Monster(0,0,12,0,0,P,WEST,state=1)
        def check(age, state=1):
            f = Field(ms=age,actors=(replace(actor,state=state),))
            return self.proof.inspect('F06',[(walk,{Field():None,f:None})])
        self.assertEqual(check(3650)['safe_stage2_wait_ms'],101)
        self.assertEqual(check(3650)['after_tail_draws'],[32])
        self.assertEqual(check(3651)['status'],'old_motion_unresolved')
        self.assertIsNone(check(1,10)['after_tail_draws'])
        self.assertEqual(check(7900,2)['safe_remaining_ms'],4000)
        walk.fade_ms = 250
        with self.assertRaisesRegex(Unresolved,'source_fade_unresolved'):
            check(0)
        walk.crossing = None
        with self.assertRaisesRegex(Unresolved,'exit_not_reached'):
            check(0)

    def test_reconvergent_tail_keeps_joint_entry_and_cut_width(self):
        # Both paths end on 15, but only 7+5+3 and 9+4+2 are possible.
        a = merge([Edge(Support(bits(7)),bits(12),5)],Field())
        b = merge([Edge(Support(bits(9)),bits(13),4)],Field(ms=2))
        node = merge([Edge(a,bits(15),3),Edge(b,bits(15),2)])
        self.assertEqual(cut_widths({Field():node}),{(5,3):bits(12),(4,2):bits(13)})

    def test_arrival_is_parent_specific_repeatable_and_requires_other_draws(self):
        lanes = []
        for z,clock,g in [(10,950,4),(12,0,7)]:
            w = SimpleNamespace(crossing=Crossing(10,1,P),index=1,xyz=P,fade_ms=0,
                                pending=[step(1,register=False)])
            lanes.append(Lane(w,None,{Field(clock=clock):Support(bits(z))},
                              sources=((None,bits(z-g),g),)))
        s = SimpleNamespace(last=9.,bits=bits(10,12),zone='F06',parents={0:True},blocked=False,
                            unmatched=[],config={'branch_budget':10},tape=self.slide.tape)
        c = s.clocked = SimpleNamespace(lanes=lanes,session=s,model=self.slide,exterior_pts=11.,
                                        walk_proof=WalkProof(self.atlas,conditions()))
        incomplete = arrival(s,[])
        self.assertEqual(incomplete['status'],'unknown_entry_consumption')
        self.assertNotIn('entry_count',incomplete)
        self.assertEqual(incomplete['first_shrine']['tail_values'],[12])
        c.walk_proof = self.proof
        report = arrival(s,[])
        self.assertEqual(report,arrival(s,[]))
        self.assertEqual((s.bits,s.last,len(lanes[0].walk.pending)),(bits(10,12),9.,1))
        self.assertEqual(report['entry_values'],[44])  # never 42 or 46
        self.assertEqual({(x['f05_end'],x['gap'],x['observed'],x['pending'])
                          for x in report['first_shrine']['links']},{(6,4,10,2),(5,7,12,0)})
        s.maps = {7402:(NODES,[dict(GROUP12,id=30,tod=2,delay=3,entries=[(3,1)])])}
        tr = [(33,P,WEST)]*90
        self.assertEqual(arrival(s,[('short',tr)])['status'],'unresolved_first_birth')
        c.walk_proof = WalkProof(self.atlas,conditions([500]))
        self.assertEqual(arrival(s,[])['status'],'draw_budget')

    def test_clocked_f05_entry_and_reverse_widths(self):
        spec = dict(phases=[0],homes=['global'],start_ms=dict(F05=[0],F06=[0]),
                    profiles=[dict(true_ms=33,ticks=2)],walk_proof=conditions(),
                    sweep=dict(timer=timer(4000000)))
        cfg = dict(entry_window=[12,12],seed=1,draw_budget=64,tod=1,branch_budget=32,clocked=spec)
        maps = {n:(NODES,[GROUP12]) for n in (20005,20006)}
        entries = {name:dict(xyz=P,yaw_signed=0) for name in ('F05','F06')}
        kw = dict(motion=Straight(),entries=entries,profiles={1:(30,1,4)},atlas=self.atlas)
        for duplicate in (dict(to_shrine=[32]),dict(gaps={'F05>F06':[0]})):
            with self.assertRaises(ValueError):
                Online(maps,{**cfg,**duplicate},RULES,**kw)
        self.atlas.walk_edges['F05>F06']['exit_box_q12'] = [(x,x) for x in P]
        s = Online(maps,cfg,RULES,**kw)
        c = s.clocked
        c.cue(0,0)
        s.observe('F05',0,None,[])
        s.observe('dark',1,None,[])
        s.observe('F06',2,None,[])
        self.assertEqual(s.bits,bits(*range(16,24)))
        lane, = c.lanes
        self.assertEqual(lane.sweep.elapsed_upper_ms,50)
        lane.rows = {Field():Support(bits(19))}
        c.solve([])
        self.assertEqual(c.lanes[0].sources[0][1:],(bits(12),7))
        self.assertEqual(len(c.lanes[0].sources),1)
        self.assertEqual(arrival(s,[])['status'],'missing_exterior_entry')
        s.observe('D04',3,None,[])
        self.assertEqual(arrival(s,[])['status'],'exit_not_reached')
        self.assertEqual(s.observe('F06',4,None,[])['status'],'unexpected_field_reentry')
