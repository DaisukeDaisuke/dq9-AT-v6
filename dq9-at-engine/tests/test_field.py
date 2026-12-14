import unittest
from dataclasses import replace

from consumers import Sweep
from field import Field, Model, Monster, Sight, Tick, Unresolved, holds, project
from reaction import Behaviour
from shrine import Q, Tape, numbers
from tests.test_shrine import GROUP, NODES


P = (42*Q,Q,-8*Q)
M = (38*Q,Q,-5*Q)
S = (34*Q,Q,-13*Q)
WEST = (-Q,0,0)
NORTH = (0,0,-Q)
GROUP12 = dict(GROUP,delay=0)
IDLE = Behaviour(1,2,0,1,1)
RULES = {sp:IDLE for sp,_ in GROUP['entries']}


def step(i, direction=WEST, **kw):
    return Tick(i/20,P,direction,0,1,50,50,2,**kw)


def sight(sp,pos,track=1,first=2):
    x,z = pos[0]-P[0],pos[2]-P[2]
    return Sight(sp,(x,x,z,z),first,track)


def bits(*values):
    return sum(1<<a for a in set(values))


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.tape = Tape(1,180)
        self.model = Model(self.tape,NODES,[GROUP12],RULES)
        self.steps = [step(i,WEST if i<=20 else NORTH) for i in range(1,41)]
        self.left = {Field():bits(*range(1,32))}
        self.seen = [sight(56,M)]

    def test_hidden_first_and_q12_feedback(self):
        end,prior = self.model.join(self.left,self.steps,P,self.seen)
        f, = end
        self.assertEqual(list(numbers(end[f])),[9,12,14,16,25,27,28,29,36])
        self.assertEqual(prior,{Field():end[f]>>5})
        self.assertEqual([(a.held,a.seen,f.y-a.b) for a in f.actors],[(2,0,3),(1,56,0)])
        for sp,expected in [(1,[9,14,16,25,27]),(56,[12,28])]:
            rows,back = self.model.join(end,[],P,[sight(sp,S,2)])
            self.assertEqual(next(iter(rows.values())),bits(*expected))
            self.assertEqual(next(iter(back.values())),bits(*expected))
        off = (P[0],P[1],P[2]+1)
        loose = Sight(56,(-5*Q,-4*Q,2*Q,4*Q),2,1)
        other = [replace(t,xyz=off) for t in self.steps]
        self.assertEqual(self.model.join(self.left,other,off,[loose]),({},{}))

    def test_cut_does_not_reset_generation_or_add_tail(self):
        joined,prior = self.model.join(self.left,self.steps,P,self.seen)
        for i in (0,19,20,21,39,40):
            mid,_ = self.model.join(self.left,self.steps[:i],P,[])
            again,_ = self.model.join(mid,self.steps[i:],P,self.seen)
            self.assertEqual(again,joined)
            self.assertEqual(self.model.join(again,[],P,self.seen)[0],joined)
        self.assertTrue(prior)
        self.assertFalse(self.model.join(self.left,self.steps[:-1],P,self.seen)[0])
        self.assertFalse(self.model.join(self.left,self.steps,P,[sight(56,M,first=1.999)])[0])
        self.assertFalse(self.model.join(joined,[],P,[sight(56,S)])[0])

    def test_no_free_skip_or_rollback(self):
        f = Field(clock=950)
        # Positive winner rejected: no fallback. Negative-facing singleton: one draw even on failure.
        nodes = [dict(NODES[0],adj=[2]),NODES[1],dict(NODES[2],flags=2)]
        model = Model(self.tape,nodes,[GROUP12],RULES)
        for direction,width in [(WEST,0),((Q,0,0),1)]:
            (w,mask), = model.advance(f,1,step(0,direction))
            self.assertEqual((w.y,w.clock,w.actors,mask),(width,1000,(),1<<width))
        (w,mask), = self.model.advance(f,1,step(0,register=False))
        self.assertEqual((w.y,w.clock,w.actors,mask),(2,1000,(),4))
        (w,mask), = self.model.advance(w,mask,step(1))
        self.assertEqual((w.y,w.clock,mask),(4,0,16))
        (w,mask), = self.model.advance(f,1,step(0,party=(S,)))
        self.assertEqual((w.y,w.clock,mask),(0,1000,1))

    def test_group_guard_and_retry(self):
        delayed = dict(GROUP12,id=19,delay=2)
        model = Model(self.tape,NODES,[GROUP12,delayed],RULES)
        incoming = bits(*range(20))
        rows,_ = model.join({Field(clock=950):incoming},[step(0)],P,[])
        self.assertEqual(len(rows),2)
        for f,mask in rows.items():
            expected = [p for p in range(20) if (self.tape.raw[p+1]>=16385)==(f.y==1)]
            self.assertEqual(mask,bits(*expected)<<f.y)
            self.assertEqual((f.clock,len(f.actors)),(1000,0) if f.y==1 else (0,1))
        model = Model(self.tape,NODES,[delayed],RULES)
        rows,_ = model.join(self.left,self.steps,P,[])
        f, = rows
        self.assertEqual((f.clock,f.y,f.actors[0].b),(0,22,22))

    def test_invisible_normal_move_affects_later_selector(self):
        # Chapter 38: M occupied, ID15 ineligible, S choices [17,14,13].
        nodes = [*NODES[:2],dict(NODES[2],adj=[1,0,3,4,5])]
        for i,attr in [(15,2),(14,1),(13,1)]:
            nodes.append(dict(id=i,attr=attr,flags=0,xyz=(30+i-13,1,-20),adj=[2]))
        model = Model(self.tape,nodes,[GROUP12],RULES)
        rows,_ = model.join(self.left,self.steps,P,self.seen)
        f, = rows
        a,b = f.actors
        ready = replace(f,ms=4000,actors=(replace(a,state=1,since=0,first=False),b))
        after,_ = model.join({ready:rows[f]},[step(41,generate=False)],P,[])
        self.assertEqual({nodes[w.actors[0].held]['id']:list(numbers(m>>1)) for w,m in after.items()},
                         {17:[9,12,16,25],14:[28,36],13:[14,27,29]})
        for w,m in after.items():
            self.assertEqual((w.actors[0].pos,w.actors[0].birth,w.actors[0].b),(S,2,2))
            # Only a vacancy of ID17 allows this subsequent directional birth.
            p = P[0],P[1],P[2]+1
            trial = replace(step(42,NORTH),xyz=p)
            births = [x for x,_ in model.generation(replace(w,clock=950),m,trial)]
            self.assertEqual(any(len(x.actors)>2 and x.actors[-1].birth==0 for x in births),
                             w.actors[0].held!=0)

    def test_discovery_precedes_walk_and_uses_original_read(self):
        model = Model(self.tape,NODES,[GROUP12],RULES | {56:Behaviour(1,1,4,1,1)})
        actor = Monster(2,2,12,2,0,S,WEST,state=1,first=False)
        f = Field(ms=4000,y=5,actors=(actor,))
        t = replace(step(0,generate=False),xyz=(S[0]+6*Q,S[1],S[2]))
        rows,_ = model.join({f:bits(9,12)},[t],t.xyz,[])
        self.assertEqual({w.actors[0].state:m for w,m in rows.items()},{2:1<<10,10:1<<12})
        # First request with distance <1 sets 0x40, fails enter, and costs zero.
        f = replace(f,actors=(replace(actor,first=True),))
        (w,m), = model.advance(f,1<<9,t)
        self.assertEqual((w.actors[0].first,w.actors[0].since,m),(False,0,1<<9))
        (w,m), = model.advance(w,m,t)
        self.assertEqual((w.actors[0].held,m),(0,1<<10))

    def test_generation_sweep_movement_order_and_lag(self):
        # A single available movement target still costs one. Both histories
        # use three draws but only the long first tick reads species at 14.
        a = Monster(2,2,12,2,0,S,WEST,state=1,first=False)
        f = Field(clock=957,ms=3993,y=2,actors=(a,))
        for dt,expected_b in [(33,5),(50,4)]:
            t = replace(step(1,NORTH),true_ms=dt,effective_ms=dt)
            t2 = replace(t,pts=.1,true_ms=33,effective_ms=33)
            # Aim directly at M, so occupation of H does not change the winner.
            t,t2 = [replace(u,facing=(0,0,Q)) for u in (t,t2)]
            rows,_ = self.model.join({f:1<<12},[t,t2],P,[])
            w, = rows
            self.assertEqual((w.actors[1].b,rows[w]),(expected_b,1<<15))
            rows,_ = self.model.join({f:1<<12},[t,t2],P,self.seen)
            self.assertEqual(bool(rows),dt==50)
        t = replace(t,pickup=(0,2))
        rows,_ = self.model.join({f:1<<12},[t],P,self.seen)
        self.assertEqual({(w.y-w.actors[1].b,m) for w,m in rows.items()},{(1,1<<15),(3,1<<17)})

    def test_out_of_range_retirement_and_budget(self):
        actor = Monster(2,2,12,2,0,S,WEST,tracks=(1,))
        f = Field(y=2,actors=(actor,))
        far = replace(step(1,generate=False),xyz=(S[0]+25*Q+1,S[1],S[2]))
        (w,_), = self.model.advance(f,4,far)
        self.assertEqual((w.actors,w.retired),((),{1}))
        with self.assertRaisesRegex(Unresolved,'draw_budget'):
            self.model.join({Field(clock=950):1<<179},[step(1)],P,[])
        model = Model(self.tape,NODES,[GROUP12],RULES,budget=1)
        with self.assertRaisesRegex(Unresolved,'branch_budget'):
            model.join(self.left,[step(1,pickup=(0,2))],P,[])

    def test_shared_mask_matches_singletons_and_split_clock(self):
        # Reference only: tiny domain. Fallback, repeated group wait and
        # sweep all need to keep the same supporting AT.
        model = Model(self.tape,NODES,[GROUP12,dict(GROUP12,id=19,delay=2)],RULES)
        start = Field(clock=950)
        ticks = [replace(t,facing=(Q,0,0),pickup=(0,2) if t.pts==.2 else (0,))
                 for t in self.steps]
        multi,prior = model.join({start:bits(*range(16))},ticks,P,self.seen)
        self.assertTrue(multi)
        expected = {}
        for z in range(16):
            mid,_ = model.join({start:1<<z},ticks[:10],P,[])
            end,_ = model.join(mid,ticks[10:],P,self.seen)
            self.assertEqual(bool(end),bool(prior[start] & (1<<z)))
            for f,mask in end.items():
                self.assertEqual(mask,1<<(z+f.y))
                expected[f] = expected.get(f,0)|mask
        self.assertEqual(expected,multi)

    def test_sweep_late_window_and_geometry(self):
        clock = Sweep({1:(30,1,4)},seconds=59.99,sweep=60,window_start=60)
        self.assertEqual([clock.tick(33),clock.tick(33)],[(0,),(0,2)])
        self.assertEqual(project(P,(42*Q,Q,-13*Q),M),M)
        self.assertEqual(holds(NODES,M,0,'retain'),0)
        self.assertEqual(holds(NODES,M,0,'adjacent'),1)
        self.assertEqual(holds(NODES,M,None,'global'),1)


if __name__=='__main__':
    unittest.main()
