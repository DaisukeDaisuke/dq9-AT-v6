import unittest
from dataclasses import replace

from field import Field, Model, Monster, Pose, Q, Tick, Unresolved, outside_field
from field_slide import Slide, Support, constrain, merge, read_offsets, witness
from inverse_field import static_prefix
from micro_slide import MicroSlide, Observation, Segment, by_lane
from reaction import Behaviour
from shrine import Tape
from tests.test_field import GROUP12, NODES, P, RULES, S, WEST, bits, step


class DespawnTests(unittest.TestCase):
    def setUp(self):
        self.tape = Tape(1,128)
        self.slide = Slide(self.tape,NODES,[GROUP12],RULES)
        self.actor = Monster(2,2,12,0,0,S,WEST,tracks=(7,))
        self.t = step(1,generate=False)

    def test_closed_box_each_axis_and_same_field_slots(self):
        self.assertFalse(outside_field(tuple(x+25*Q for x in P),self.t))
        for axis in range(3):
            for sign in (-1,1):
                pos = list(P)
                pos[axis] += sign*25*Q
                self.assertFalse(outside_field(pos,self.t))
                pos[axis] += sign
                self.assertTrue(outside_field(pos,self.t))
                self.assertFalse(outside_field(pos,replace(self.t,party=(pos,))))
                self.assertTrue(outside_field(pos,replace(self.t,party=(pos,),retainers=(P,))))
        self.assertTrue(outside_field(P,replace(self.t,retainers=())))

    def test_exemptions_and_suspended_update(self):
        t = replace(self.t,xyz=(0,0,0))
        for kwargs,changes,keep in [({}, {}, False), ({'move':False},{},True),
                *[({'zone':z},{},ok) for z,ok in [(0xa08c,False),(0xa08d,True),
                                                   (0xa221,True),(0xa222,False)]],
                *[({}, {'flags_17d':v}, v!=0x40) for v in (2,4,8,0x40)],
                *[({}, {'state':s}, True) for s in (8,9)]]:
            actor = replace(self.actor,**changes)
            f = Field(actors=(actor,))
            rows,_ = self.slide.join({f:Support(1)},[replace(t,**kwargs)],t.xyz,[])
            end, = rows
            self.assertEqual(bool(end.actors),keep,(kwargs,changes))
            self.assertEqual(end.retired,set() if keep else {7})
        attached = replace(self.actor,state=9,flags_17d=8)
        with self.assertRaisesRegex(Unresolved,'attached_monster_position'):
            list(self.slide.advance(Field(actors=(attached,)),1,t))

    def test_static_prefix_agrees_with_slot_updates(self):
        # Releasing S permits a directional birth; retaining S forces M.
        t = replace(self.t,xyz=(0,0,0))
        for flags,expected in [(0,2),(4,1)]:
            f = Field(clock=950,actors=(replace(self.actor,flags_17d=flags),))
            _,(trial,) = static_prefix(self.slide,f,[t,step(2)])
            self.assertEqual(trial.site.held,expected)
            rows,_ = self.slide.join({f:Support(1)},[t,step(2)],P,[])
            child, = rows
            self.assertEqual(child.actors[-1].held,expected)
            self.assertEqual(child.actors[-1].slot,int(bool(flags)))

    def test_first_slot_releases_before_second_walk_but_keeps_own_draw(self):
        # Slot 0 selects H, then retires. Slot 1's only neighbour H is
        # already free again. Testing range before walking loses one draw.
        first = replace(self.actor,state=1,first=False,pos=(0,0,0),seen=1)
        second = replace(first,born=.01,slot=1,held=1,pos=P,tracks=(),prohibited=False)
        f = Field(ms=4000,actors=(first,second))
        (child,edge), = self.slide.transitions(f,Support(1),self.t,{})
        self.assertEqual((edge.width,edge.mask),(2,4))
        self.assertEqual([(d.slot,d.held) for d in edge.despawns],[(0,0)])
        self.assertEqual([(a.slot,a.held) for a in child.actors],[(1,0)])

    def test_micro_slide_rejects_resurrected_track_not_unseen_birth(self):
        dag = MicroSlide(self.slide,{i:(bits(7,10),950) for i in (0,1)})
        first = step(1)
        dag.update(first.pts,{i:Segment((first,),P) for i in dag.rows},[()])
        ticks = {i:replace(step(2,generate=False),xyz=(S[0]+25*Q+i,*S[1:])) for i in dag.rows}
        dag.update(.1,{i:Segment((t,),t.xyz) for i,t in ticks.items()},[()])
        # Nothing seen is not a deletion. A later positive sight requires
        # survival on the whole path and the original species read.
        self.assertEqual(set(dag.rows),{0,1})
        back = step(3,generate=False)
        see = Observation(7,(56,),(-8*Q,-8*Q,-5*Q,-5*Q))
        dag.update(.15,{i:Segment((back,),P) for i in dag.rows},[(see,)])
        self.assertEqual(set(by_lane(dag.feedback()[1])),{0})
        self.assertEqual(dag.explain(9)['despawns'],[])

    def test_same_update_birth_and_death_not_erased_from_edge(self):
        t = replace(step(1),before=Pose(P,WEST,0),xyz=(0,0,0),pickup=(2,))
        dag = MicroSlide(self.slide,{0:(bits(7,10),950)})
        dag.update(.05,{0:Segment((t,),t.xyz)},[()])
        (f,n), = dag.rows[0].items()
        self.assertEqual((f.clock,f.actors,n.bits),(0,(),bits(11,14)))
        self.assertEqual(read_offsets(n,(.05,)),{(2,):bits(11,14)})
        kept = constrain(n,.05,1<<9,{})
        self.assertEqual(kept.bits,1<<11)
        self.assertEqual(kept.edges[0].despawns[0].reason,'distance')
        explanation = dag.explain(11)
        self.assertEqual(explanation['births'][0]['B'],9)
        self.assertEqual(explanation['despawns'],[dict(pts=.05,epoch=0,born=.05,
                         slot=0,reason='distance',xyz=S,held_id=16)])

    def test_west_last_retry_and_immediate_slot_reuse(self):
        # Local geometry of the west fork. Hold the old actor still at its
        # post-step position to isolate just the two range decisions.
        nodes = [dict(id=i,xyz=p,adj=adj,flags=0,attr=1) for i,p,adj in (
            (26,(-8,3,-31),[1]),(24,(-7,3,-14),[0]),(19,(0,3,-10),[1]))]
        slide = Slide(self.tape,nodes,[GROUP12],RULES)
        old = replace(self.actor,birth=1,held=2,pos=(-28539,12288,-57156))
        home = replace(self.actor,birth=0,held=0,pos=slide.coords[0],slot=1,tracks=(),born=.01)
        f = Field(clock=1650,actors=(old,home))
        before = Pose((-8316,9420,-158790),(-358,0,-4080),0)
        for x,z,success in [(-8383,-159573,True),(-8600,-159545,False)]:
            mid = Pose((x,9420,z),(-351,0,-4081),0)
            t = Tick(1321,mid.xyz,mid.facing,0,1,before=before)
            (g,e), = slide.transitions(f,Support(1),t,{})
            self.assertEqual((e.width,e.birth,bool(e.despawns)),(1,None,success))
            t = replace(t,pts=1322,before=mid,xyz=(-8450,9420,-160356))
            (end,last), = slide.transitions(g,merge([e]),t,{})
            self.assertEqual((last.width,end.clock),(3,0) if success else (1,1716))
            self.assertEqual(end.retired,{7})
            self.assertEqual(end.actors,(home,))
            self.assertEqual(last.despawns[0].born,1322 if success else old.born)
            _,births = witness(merge([last]),1+last.width)
            self.assertEqual([(a.slot,b) for a,b in births],[(0,4)] if success else [])

    def test_escape_draw_fade_and_zero_width_removal(self):
        rules = {s:Behaviour(1,2,2,1,2) for s in RULES}
        slide = Slide(self.tape,NODES,[GROUP12],rules)
        a = replace(self.actor,state=10,seen=56,goal=P,pos=(0,0,0))
        t = replace(self.t,xyz=(Q,0,0),effective_ms=33)
        f = Field(ms=225,actors=(a,))
        rows = list(slide.transitions(f,Support(bits(*range(8))),t,{}))
        self.assertEqual({child.actors[0].state for child,_ in rows},{6,7})
        for child,e in rows:
            self.assertEqual(e.width,1)
            self.assertTrue(all(self.tape.raw[i]%2 == child.actors[0].state-6
                                for i in range(1,9) if e.mask>>i & 1))
        (f,edge), = [(c,e) for c,e in rows if c.actors[0].state==7]
        self.assertEqual(f.actors[0].goal,(-5*Q,0,0))
        n = merge([edge])
        for k in range(1,15):
            (f,e), = slide.transitions(f,n,replace(t,pts=k),{})
            self.assertEqual(f.actors[0].fade_from,31 if k==14 else 0)
            n = merge([e])
        self.assertEqual(f.actors[0].alpha,31)
        for k,alpha in enumerate((22,13,4,0),15):
            (f,e), = slide.transitions(f,n,replace(t,pts=k),{})
            n = merge([e])
            self.assertEqual(f.actors[0].alpha if f.actors else 0,alpha)
            self.assertEqual(n.bits,edge.mask)
        self.assertEqual((f.retired,n.edges[0].despawns[0].reason),({7},'fade'))

    def test_fade_threshold_height_wall_and_state_11(self):
        t = replace(self.t,ticks=0)
        for y,wall,start in [(2*Q,(),0),(2*Q-1,(),31),(3*Q,(0,),31)]:
            pos = (P[0],y,P[2])
            a = replace(self.actor,state=7,pos=pos,goal=pos)
            (child,_), = self.slide.advance(Field(actors=(a,)),1,replace(t,wall_slots=wall))
            self.assertEqual(child.actors[0].fade_from,start)
        # 0x0e and a special zone only inhibit distance removal, not alpha=0.
        a = replace(self.actor,state=11,flags_17d=2)
        f = Field(actors=(a,))
        for alpha in (18,5,0):
            (f,mask), = self.slide.advance(f,1,replace(t,zone=0xa08d))
            self.assertEqual(mask,1)
            self.assertEqual(f.actors[0].alpha if f.actors else 0,alpha)
        self.assertEqual(f.retired,{7})
