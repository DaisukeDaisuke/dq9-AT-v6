"""Small joint-history checks. No video, prerecorded ATs or ROM required."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from field import Field, Unresolved
from field_slide import Slide, Support, feedback
from micro_slide import interpretations
from run import union
from shrine import Tape
from tests.test_field import GROUP12, NODES, NORTH, P, RULES, WEST, step
from .dag_edge import Question, bind_forecast, query, regions, visible_by
from .edge_history import EdgeHistory
from .edge_preview import continuation, preview
from .micro import FREE, observations
from .seeded_passage import update


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.model = Slide(Tape(1,256),NODES,[GROUP12],RULES)
        self.root = {Field():Support((1<<64)-1)}
        self.seq = {i:replace(step(i, WEST if i<=20 else NORTH),pts=i) for i in range(1,41)}
        self.spot = dict(id=1,segment=20,x=9,y=15,bound=[56])

    def observed(self, f, *spots):
        return observations(dict(f=f,spots=spots),{},48,'all')

    def ask(self, parents, prev, f, *spots):
        seq = [t for k,t in self.seq.items() if prev < k <= f]
        return query(self.model,{0:parents},{0:seq},prev,f,self.observed(f,*spots),spots)

    def apply(self, parents, prev, f, obs, deadlines=None):
        opts = interpretations([obs],f,self.model.budget)
        return update(self.model,parents,[self.seq[i] for i in range(prev+1,f+1)],
                      visible_by(opts,deadlines or {}))

    def test_prefix_forecasts_unseen_birth_without_any_spot(self):
        parents = self.apply(self.root,0,19,())
        result = preview(self.model,{0:parents},{0:[self.seq[20]]})
        nw = result['regions']['X-Z-']
        self.assertEqual(nw['sites'],{16:64})
        self.assertEqual(nw['births'],[20])
        self.assertEqual(sum(nw['species'].values()),result['at_count'])
        self.assertTrue(nw['distinguishes'])
        self.assertEqual(result['regions']['X+Z+']['location'],0)
        self.assertTrue(all(not state.actors for state in parents))

    def test_conditional_continuation_wont_reanchor_or_cross_an_exit(self):
        model = SimpleNamespace(nodes=NODES,motion=SimpleNamespace(table=[(0,4096)]),
                                target_facing=lambda yaw:(0,0,4096))
        entry = dict(raw=P,facing=0)
        path = dict(start=20,commands=[0],poses=[P[::2]])
        far = [(0,0)]*3
        seq = list(continuation(model,entry,far,path,20,2))
        self.assertEqual([t.pts for t in seq],[21,22])
        self.assertEqual(seq[0].before.xyz,P)
        self.assertEqual(seq[1].before.xyz,seq[0].xyz)
        with self.assertRaisesRegex(Unresolved,'disconnected_preview'):
            list(continuation(model,entry,far,path,21,2))
        with self.assertRaisesRegex(Unresolved,'preview_crosses_exit'):
            list(continuation(model,entry,[(v,v) for v in P],path,20,2))

    def test_first_acquisition_uses_inverse_join_not_a_forecast(self):
        obs,deadlines,plan,forecast = self.ask(self.root,-1,20,self.spot)
        self.assertIsNone(forecast)
        self.assertIsNone(plan['forecast'])
        self.assertFalse(deadlines)
        self.assertTrue(self.apply(self.root,0,20,obs))
        self.assertFalse(self.apply(self.root,0,20,self.observed(20,dict(self.spot,x=246))))

    def test_forecast_before_species_and_actual_matching_share_the_birth(self):
        start = self.apply(self.root,0,19,())
        obs,_,plan,forecast = self.ask(start,19,20,self.spot)
        report, = plan['questions']
        self.assertEqual((report['sites'],report['births'],plan['forecast']),({16:64},[20],64))
        self.assertTrue(report['distinguishes'])
        self.assertEqual(report['mode'],'quadrant')
        self.assertEqual(sum(report['species'].values()),64)
        expected = (next(iter(self.root.values())).bits<<2) & self.model.species[12,56]
        answers = self.apply(start,19,20,obs)
        self.assertEqual(union(n.bits for n in answers.values()),expected)
        self.assertEqual(feedback(answers,entry=True),{None:expected>>2})
        self.assertEqual(report['species'][56],expected.bit_count())
        bound = bind_forecast(self.model,forecast[0],P,interpretations([obs],20,100))
        self.assertEqual(feedback(bound),feedback(answers))
        self.assertEqual(feedback(bound,entry=True),feedback(answers,entry=True))
        other,_,second,_ = self.ask(start,19,20,dict(self.spot,bound=[999]))
        self.assertEqual(report['species'],second['questions'][0]['species'])
        self.assertFalse(self.apply(start,19,20,other))  # no turning a prediction into a sighting
        self.assertFalse(self.apply(start,19,20,obs,{1:19}))

    def test_delayed_evidence_removes_a_late_birth_not_its_shared_at(self):
        early,late = Field(clock=950),Field(clock=900)
        parents = {early:Support(1<<7),late:Support(1<<7)}
        spot = dict(self.spot,segment=2)
        seen = []
        def earlier(f,s):
            seen.append((f,s['bound']))
            return 1
        obs,limits,plan,pred = query(self.model,{0:parents},{0:list(self.seq.values())[:2]},
                                     0,2,self.observed(2,spot),[spot],SimpleNamespace(earlier=earlier))
        self.assertEqual(seen,[(2,[56])])
        self.assertEqual(plan['questions'][0]['births'],[1,2])
        self.assertEqual(limits,{1:1})
        options = interpretations([obs],2,100)
        full = bind_forecast(self.model,pred[0],P,options)
        filtered = bind_forecast(self.model,pred[0],P,visible_by(options,limits))
        self.assertEqual(feedback(full),{early:1<<7,late:1<<7})
        self.assertEqual(feedback(filtered),{early:1<<7})
        self.assertEqual(union(n.bits for n in filtered.values()),1<<9)

    def test_one_actor_cannot_satisfy_two_partial_views(self):
        start = self.apply(self.root,0,19,())
        obs,_,plan,forecast = self.ask(start,19,20,self.spot,dict(self.spot,id=2))
        self.assertFalse(bind_forecast(self.model,forecast[0],P,interpretations([obs],20,100)))
        self.assertTrue(all(q['location'] for q in plan['questions']))
        self.assertFalse(self.apply(start,19,20,obs))

    def test_repeated_track_does_not_jump_to_another_birth(self):
        left = self.apply(self.root,0,20,self.observed(20,self.spot))
        changed = dict(self.spot,y=182)
        obs,_,plan,_ = self.ask(left,20,40,changed)
        self.assertEqual(plan['questions'][0]['location'],0)
        self.assertFalse(self.apply(left,20,40,obs))
        self.assertTrue(self.apply(left,20,40,[replace(obs[0],track=2)]))

    def test_joint_read_masks_agree_with_requery_after_hidden_draws(self):
        self.seq[21] = replace(self.seq[21],pickup=(0,2))
        self.seq[40] = replace(self.seq[40],pickup=(0,2))
        rows = self.apply(self.root,0,40,())
        o, = self.observed(40,self.spot)
        coarse,_ = regions(o,9,15)
        q = Question(coarse)
        for state,node in rows.items():
            q.inspect(self.model,state,node,P,{})
        for species in RULES:
            actual = self.apply(self.root,0,40,[replace(coarse,species=(species,))])
            self.assertEqual(q.by_species[species],union(n.bits for n in actual.values()))

    def test_reconvergence_matches_inverse_joint_paths_not_a_product(self):
        from tests.test_field_slide import expand
        self.seq[2] = replace(self.seq[2],pickup=(0,2))
        self.seq[21] = replace(self.seq[21],pickup=(0,2))
        self.seq[39] = replace(self.seq[39],pickup=(0,2))
        a,b = self.observed(40,self.spot,dict(self.spot,id=2,y=164))
        for cut in (1,19,20,21,39):
            previous = self.apply(self.root,0,cut,())
            forecast = self.apply(previous,cut,40,())
            for sp in RULES:
                obs = [replace(a,species=(1,56)),replace(b,species=(sp,))]
                expected = self.apply(previous,cut,40,obs)
                options = interpretations([obs],40,100)
                bound = bind_forecast(self.model,forecast,P,options)
                self.assertTrue(expected)
                self.assertEqual(expand(bound),expand(expected))
                self.assertEqual(feedback(bound),feedback(expected))
                self.assertEqual(feedback(bound,entry=True),feedback(expected,entry=True))
                self.assertFalse(bind_forecast(self.model,forecast,P,visible_by(options,{2:39})))

    def test_forecast_does_not_reseed_or_invent_evidence_when_empty(self):
        start = self.apply(self.root,0,19,())
        self.assertEqual(self.ask(start,19,20),((),{},None,None))
        # A given state can never satisfy a later sight of a retired track.
        dead = {replace(state,retired=frozenset({1})):node for state,node in start.items()}
        obs,_,plan,pred = self.ask(dead,19,20,self.spot)
        self.assertEqual(plan['questions'][0]['species'],{})
        self.assertFalse(bind_forecast(self.model,pred[0],P,interpretations([obs],20,100)))

    def test_edge_axes_are_independent_and_dont_move_the_shared_camera(self):
        for x,y in [(0,20),(255,90),(85,0),(96,191),(230,182),(18,179),(128,108)]:
            o, = self.observed(20,dict(self.spot,x=x,y=y))
            broad,strip = regions(o,x,y)
            for a,b in [(broad,strip),(strip,o)]:
                for axis in (0,2):
                    self.assertLessEqual(a.relative[axis],b.relative[axis])
                    self.assertGreaterEqual(a.relative[axis+1],b.relative[axis+1])
            self.assertEqual(strip.span,() if min(x,255-x)<19 else o.span)
            self.assertEqual(strip.relative[2:]!=o.relative[2:],min(y,191-y)<19)
        self.assertEqual(strip,o)
        self.assertEqual(broad.relative,FREE)


class HistoryTests(unittest.TestCase):
    def test_deadline_not_inferred_from_a_single_peak_or_future_frames(self):
        frames = np.zeros((22,192,256,3),np.uint8)
        spot = dict(x=43,y=16,bound=[10])
        for i in range(0,22,3):
            frames[i,5+i:14+i,40:48] = (200,45,165)
        trail = EdgeHistory(frames,3)
        self.assertEqual(trail.earlier(12,spot),3)
        self.assertIsNone(trail.earlier(9,spot))
        self.assertIsNone(trail.earlier(12,dict(spot,bound=[10,145])))
        frames[6,11:20,51:59] = (200,45,165)
        self.assertIsNone(trail.earlier(12,spot))  # competing patches: stop, don't guess
        frames[6] = 0
        self.assertIsNone(trail.earlier(12,spot))

    def test_deadline_applies_only_to_the_linked_observation(self):
        row = dict(f=20, spots=[dict(id=i,segment=20,x=9,y=20,bound=[10,51]) for i in (1,2)])
        opts = interpretations([observations(row,{},48,'all')],20,10)
        limited = visible_by(opts,{2:11})
        self.assertEqual(len(limited),4)
        self.assertTrue(all((a.first,b.first)==(20,11) for a,b in limited))
        self.assertTrue(all(b.first==20 for _,b in opts))
