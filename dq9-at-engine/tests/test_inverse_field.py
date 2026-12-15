import unittest
from dataclasses import replace
from random import Random
from unittest.mock import patch

from field import Field, Model, Unresolved
from field_slide import Slide, Support, feedback, read_offsets
from foot_domain import intersect
from live import Online
from shrine import Tape
from tests.test_field import GROUP12, M, NODES, NORTH, P, Q, RULES, S, WEST, bits, sight, step
from tests.test_field_slide import expand


class InverseTests(unittest.TestCase):
    def setUp(self):
        self.args = Tape(1,512),NODES,[GROUP12],RULES
        self.model = Slide(*self.args)
        self.both = [step(i,WEST if i<=20 else NORTH) for i in range(1,41)]

    def test_first_read_prevents_unrelated_physical_branches(self):
        # Actual selector is fallback among M,S. Only M can explain this box.
        start = Field(clock=950)
        domain = (1<<200)-1
        ticks = [step(0,(Q,0,0))]
        obs = [sight(56,M)]
        with self.assertRaisesRegex(Unresolved,'branch_budget'):
            Model(*self.args,budget=1).join({start:domain},ticks,P,obs)
        slide = Slide(*self.args,budget=1)
        with patch.object(slide,'register',wraps=slide.register) as created:
            rows,back = slide.join({start:Support(domain)},ticks,P,obs)
        self.assertEqual(created.call_count,1)
        (f,n), = rows.items()
        self.assertEqual(f.actors[0].birth,1)
        want = domain<<3 & slide.species[12,56] & (slide.tape.mask(modulus=2,residue=0)<<2)
        self.assertEqual(n.bits,want)
        self.assertEqual(back,{start:want>>3})
        with patch.object(slide,'transitions',side_effect=AssertionError('empty preimage')):
            self.assertEqual(slide.join({start:Support(domain & ~(want>>3))},ticks,P,obs),({},{}))

    def test_hidden_required_same_read_and_clock(self):
        parents = {Field():Support(bits(*range(1,32)))}
        with patch.object(self.model,'advance',side_effect=AssertionError('free replay')):
            out,_ = self.model.join(parents,self.both,P,[sight(56,M)])
        f, = out
        self.assertEqual([a.seen for a in f.actors],[0,56])
        self.assertEqual(out[f].bits,bits(9,12,14,16,25,27,28,29,36))
        seen,_ = self.model.join(out,[],P,[sight(56,S,2)])
        n, = seen.values()
        self.assertEqual(read_offsets(n,(1.,2.)),{(3,0):bits(12,28)})
        self.assertEqual(self.model.entries(seen),bits(7,23))

    def test_differential_draws_delays_and_old_binding(self):
        rng = Random(937)
        for i in range(36):
            group = dict(GROUP12,id=13,delay=2)
            args = self.args[:2]+([GROUP12,group],RULES)
            slide,ref = Slide(*args),Model(*args)
            start = Field(clock=rng.choice((950,1900)))
            mask = rng.getrandbits(50)
            ticks = [replace(step(t,rng.choice((NORTH,WEST,(Q,0,0)))),
                             pickup=(0,2) if t in (1,21,39) else (0,),register=t%11!=2)
                     for t in range(48)]
            cut = rng.randrange(48)
            mid,_ = slide.join({start:Support(mask)},ticks[:cut],P,[])
            obs = [sight(rng.choice((1,56)),rng.choice((S,M)),first=2.5)]
            out,prior = slide.join(mid,ticks[cut:],P,obs)
            expected,previous = ref.join(expand(mid),ticks[cut:],P,obs)
            self.assertEqual(expand(out),expected,i)
            self.assertEqual(slide.entries(out),feedback(out,entry=True).get(None,0))
            self.assertEqual({f:bits for f,bits in prior.items()},feedback(out))
            for f,b in previous.items():
                compact = replace(f,y=0,actors=tuple(replace(a,b=0) for a in f.actors))
                self.assertFalse(b & ~prior[compact])

    def test_depth_domain_is_joint_not_a_per_frame_scale(self):
        # At depth 0, x=-4 requires scale >=24. At depth 4, x=-5
        # requires <=14. Each fits by itself, in either arrival order.
        one = intersect((),-4*Q,0,(16,32))
        two = intersect((),-5*Q,4*Q,(58,70))
        self.assertTrue(one and two)
        self.assertIsNone(intersect(one,-5*Q,4*Q,(58,70)))
        self.assertIsNone(intersect(two,-4*Q,0,(16,32)))
        self.assertIsNotNone(intersect(one,-5*Q,-Q,(58,70)))
        self.assertEqual(intersect(one,0,Q,(127,129)),one)
        self.assertIsNone(intersect(one,0,Q,(120,125)))
        self.assertIsNotNone(intersect(one,4*Q,0,(224,224)))

    def test_camera_requirement_survives_cut_and_only_on_its_parent(self):
        o = replace(sight(56,M),span=(16,32))
        out,_ = self.model.join({Field():Support(bits(12,28))},[step(i,(0,0,Q)) for i in range(1,21)],P,[o])
        self.assertTrue(out)
        other = replace(o,span=(70,90))
        self.assertFalse(self.model.join(out,[],P,[other])[0])
        self.assertTrue(self.model.join(out,[],P,[replace(other,span=())])[0])


class Still:
    table = [(0,Q)]*4096

    def step(self,state,goal,ticks):
        return state

    def bearing(self,x,z):
        return 0


class LagTests(unittest.TestCase):
    def session(self,start,**opts):
        spec = dict(phases=[0],homes=['global'],start_ms=dict(F05=start),
                    profiles=[dict(true_ms=33,ticks=2)],lag_retry=opts,marker_margin=0,
                    sweep=dict(phases=[dict(sweep=30,index=0,seconds=59.96)],full={'1':False}))
        cfg = dict(entry_window=[12,12],seed=1,draw_budget=64,tod=1,branch_budget=32,clocked=spec)
        return Online({20005:(NODES,[GROUP12])},cfg,RULES,motion=Still(),
                      entries={'F05':dict(xyz=P,yaw_signed=0)},profiles={1:(30,1,4)})

    def observe(self,s):
        s.clocked.cue(0.,0)
        return s.observe('F05',0.,None,[dict(samples=2,species=56,foot=[60,145],track=7)])

    def test_retry_only_global_contradiction_and_same_sweep(self):
        s = self.session([957,967])
        with patch.object(s.clocked.retry,'alternatives',side_effect=AssertionError('unnecessary retry')):
            self.assertEqual(self.observe(s)['current'],[14])
        s = self.session([957])
        r = self.observe(s)
        self.assertEqual((r['current'],r['lag_retry'][0]['retained']),([14],1))
        self.assertFalse(s.blocked)
        lane, = s.clocked.lanes
        f, = lane.rows
        self.assertEqual((f.clock,f.ms,lane.walk.elapsed,lane.sweep.index),(0,50,50,1))
        self.assertEqual(lane.walk.path.lag,(0,0))
        self.assertEqual(r['witnesses'][0]['matched'][0]['B'],14)

    def test_no_partial_answer_on_retry_budget(self):
        s = self.session([957],budget=2)
        self.assertEqual(self.observe(s)['status'],'lag_budget')
        self.assertEqual(s.bits,1<<12)
        self.assertTrue(s.blocked)
        self.assertEqual(self.observe(self.session([957],window=0))['status'],'no_match_under_assumptions')
