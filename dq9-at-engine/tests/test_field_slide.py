import unittest
from collections import defaultdict
from dataclasses import replace

from field import Field, Model, Unresolved
from field_slide import Slide, Support, feedback, read_offsets, witness
from reaction import Behaviour
from shrine import Tape, numbers
from tests.test_field import GROUP12, M, NODES, NORTH, P, Q, RULES, S, WEST, bits, sight, step


def expand(rows):
    """Independent comparison in the explicit Model.join coordinate system."""
    out = defaultdict(int)
    for f,node in rows.items():
        births = tuple(a.born for a in f.actors)
        for (y,*ages),mask in read_offsets(node,births,include_entry=True).items():
            actors = tuple(replace(a,b=y-d) for a,d in zip(f.actors,ages))
            out[replace(f,y=y,actors=actors)] |= mask
    return dict(out)


class SlideTests(unittest.TestCase):
    def setUp(self):
        self.tape = Tape(1,256)
        self.slide = Slide(self.tape,NODES,[GROUP12],RULES)
        self.model = Model(self.tape,NODES,[GROUP12],RULES)
        self.bits = bits(*range(1,40))
        self.root = {Field():Support(self.bits)}
        self.steps = [step(i,WEST if i<=20 else NORTH) for i in range(1,41)]

    def test_configuration_returns_to_empty_entry_across_cuts(self):
        observed = [sight(56,M),sight(1,S,2)]
        expected,prior = self.model.join({Field():self.bits},self.steps,P,observed)
        for cut in (0,19,20,30,39,40):
            left,_ = self.slide.join(self.root,self.steps[:cut],P,[])
            mid,_ = self.slide.join(left,self.steps[cut:],P,observed[:1])
            end,_ = self.slide.join(mid,[],P,observed)
            self.assertEqual(expand(end),expected)
            self.assertEqual(feedback(end,entry=True),{None:prior[Field()]})
            for n in end.values():
                for a in numbers(n.bits):
                    z,births = witness(n,a)
                    self.assertEqual((z,[(x.born,b) for x,b in births]),(a-5,[(1.,a-3),(2.,a)]))
        # Chapter 38: a one-unit change in the shared trajectory removes M.
        off = (P[0],P[1],P[2]+1)
        ticks = [replace(t,xyz=off) for t in self.steps]
        loose = replace(sight(56,M),relative=(-5*Q,-4*Q,2*Q,4*Q))
        self.assertTrue(self.slide.join(self.root,self.steps,P,[loose])[0])
        self.assertFalse(self.slide.join(self.root,ticks,off,[loose])[0])

    def test_reconverged_pickups_do_not_mix_two_birth_reads(self):
        # Same end bit, but the sweep may have advanced before S, between
        # S and M or after M. Query M and only later ask about the older S.
        ticks = [replace(t,pickup=(0,2)) if i in (2,21,39) else t
                 for i,t in enumerate(self.steps)]
        ref,_ = self.model.join({Field():self.bits},ticks,P,[])
        compact,_ = self.slide.join(self.root,ticks,P,[])
        self.assertEqual(len(compact),1)
        self.assertGreater(len(ref),len(compact))
        self.assertEqual(expand(compact),ref)
        for first in (1,56):
            for second in (1,56):
                obs = [sight(first,M),sight(second,S,2)]
                mid,_ = self.slide.join(compact,[],P,obs[:1])
                end,previous = self.slide.join(mid,[],P,obs)
                expected,entry = self.model.join({Field():self.bits},ticks,P,obs)
                self.assertEqual(expand(end),expected)
                self.assertEqual(feedback(end,entry=True),{None:entry[Field()]})
                self.assertEqual(next(iter(previous.values())),next(iter(end.values())).bits)
                for node in end.values():
                    for a in numbers(node.bits):
                        z,births = witness(node,a)
                        reads = {x.born:b for x,b in births}
                        self.assertTrue(any(mask & (1<<a) and a-f.y==z and
                                            all(reads[x.born]==z+x.b for x in f.actors)
                                            for f,mask in expected.items()))

    def test_invisible_reaction_reads_the_birth_not_the_current_cursor(self):
        rules = RULES | {56:Behaviour(1,1,4,1,1)}
        model = Model(self.tape,NODES,[GROUP12],rules)
        slide = Slide(self.tape,NODES,[GROUP12],rules)
        p = (S[0]+6*Q,S[1],S[2])
        ticks = [step(0,pickup=(0,2)),
                 replace(step(1,generate=False),xyz=p,effective_ms=1000),
                 replace(step(2,generate=False),xyz=p,effective_ms=2000)]
        start = Field(clock=950)
        ref,prior = model.join({start:self.bits},ticks,p,[])
        rows,_ = slide.join({start:Support(self.bits)},ticks,p,[])
        self.assertEqual({f.actors[0].state for f in rows},{1,10})
        # Behaviour restricts birth edges; it is not a species observation.
        self.assertTrue(all(not f.actors[0].seen for f in rows))
        for sp in (1,56):
            target = replace(sight(sp,S),relative=(-6*Q,-6*Q,0,0))
            result,back = slide.join(rows,[],p,[target])
            expected,_ = model.join(ref,[],p,[target])
            self.assertEqual(expand(result),expected)
        self.assertEqual(feedback(rows,entry=True),{None:prior[start]})

    def test_equal_hidden_behaviours_share_one_state_until_sighting(self):
        p = S[0]+6*Q,S[1],S[2]
        ticks = [step(0)]+[replace(step(i,generate=False),xyz=p) for i in range(1,61)]
        start = Field(clock=950)
        slide = Slide(self.tape,NODES,[GROUP12],RULES,budget=1)
        rows,_ = slide.join({start:Support(self.bits)},ticks,p,[])
        (f,n), = rows.items()
        self.assertEqual((f.actors[0].seen,n.bits),(0,self.bits<<2))
        for sp in RULES:
            obs = replace(sight(sp,S),relative=(-6*Q,-6*Q,0,0))
            seen,_ = slide.join(rows,[],p,[obs])
            self.assertEqual(next(iter(seen.values())).bits,n.bits & slide.species[12,sp])

    def test_deep_empty_cuts_keep_birth_offsets_and_constraints(self):
        rows,_ = self.slide.join(self.root,self.steps,P,[])
        expected = read_offsets(next(iter(rows.values())),(1.,2.),include_entry=True)
        for _ in range(1001):
            rows,_ = self.slide.join(rows,[],P,[])
        self.assertEqual(read_offsets(next(iter(rows.values())),(1.,2.),include_entry=True),expected)
        matched,_ = self.slide.join(rows,[],P,[sight(56,M)])
        ref,_ = self.model.join({Field():self.bits},self.steps,P,[sight(56,M)])
        self.assertEqual(expand(matched),ref)

    def test_forward_threshold_changes_reaction_draw(self):
        nodes = [dict(id=i,xyz=(0,0,z),flags=0,attr=1,adj=[1-i]) for i,z in enumerate([4,0])]
        rules = {sp:Behaviour(1,2,2,1,2) for sp in RULES}
        for x,at,state in [(14499,7,6),(14500,6,1)]:
            ticks = [replace(step(i,NORTH,generate=i==0),
                             xyz=(x*min(i,60)//60,0,4*Q+(x+2-4*Q)*min(i,60)//60))
                     for i in range(66)]
            for kernel in (Model,Slide):
                solver = kernel(self.tape,nodes,[GROUP12],rules)
                parent = Support(1<<4) if kernel is Slide else 1<<4
                rows,_ = solver.join({Field(clock=950):parent},ticks,ticks[-1].xyz,[])
                (f,m), = rows.items()
                self.assertEqual(f.actors[0].state,state)
                self.assertEqual(m.bits if kernel is Slide else m,1<<at)

    def test_shared_history_keeps_budget_and_deadline_guards(self):
        ticks = [replace(t,pickup=(0,2)) for t in self.steps]
        slide = Slide(self.tape,NODES,[GROUP12],RULES,budget=1)
        end,_ = slide.join(self.root,ticks,P,[sight(56,M)])
        self.assertEqual(len(end),1)
        self.assertFalse(slide.join(self.root,ticks,P,[sight(56,M,first=1.999)])[0])
        with self.assertRaisesRegex(Unresolved,'draw_budget'):
            slide.join({Field():Support(1<<255)},ticks,P,[])


if __name__=='__main__':
    unittest.main()
