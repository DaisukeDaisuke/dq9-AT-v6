import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, 'requires opencv and numpy')
class LiveTests(unittest.TestCase):
    def test_layout_and_locations(self):
        from monster_match import Matcher, screens
        image = np.zeros((288,512,3),np.uint8)
        image[192:] = 255
        top, bottom = screens(image)
        self.assertFalse(top.any() or bottom.any())
        patch = np.zeros((24,24,3),np.uint8)
        cv2.circle(patch,(12,10),8,(230,30,140),-1)
        patch[14:21,9:15] = 180
        matcher = Matcher({'10_0':patch},scales=(1.,))
        self.assertFalse(matcher.locate(bottom))
        bottom[20:44,40:64] = patch
        bottom[50:74,90:114] = patch
        self.assertEqual(sorted(h['foot'] for h in matcher.locate(bottom)),[[52,44],[102,74]])
        self.assertFalse(matcher.locate(bottom,{88}))

    def test_track_does_not_duplicate(self):
        from live import Tracks
        tracks = Tracks()
        def hit(x):
            return {'species':78,'foot':[x,30]}
        first = [hit(5)]
        tracks.assign(0,first)
        pair = [hit(8),hit(10)]
        tracks.assign(.03,pair)
        self.assertEqual([o['samples'] for o in pair],[2,1])
        later = [hit(9)]
        tracks.assign(1,later)
        self.assertEqual(later[0]['samples'],1)

    def test_pickup_after_same_update(self):
        from live import Opportunity,ordered_steps
        steps = [Opportunity((1,), (1,), 1,time=1.), Opportunity((2,),(2,),1,time=2.)]
        slots = ordered_steps(steps,[(.5,(2,)),(1.,(0,2)),(2.,(1,)),(3.,(5,))],0.,2.)
        self.assertEqual([s.after for s in slots],[(2,),(0,2),(1,)])

    def test_clocked_dark_handoff_keeps_scan_and_input_support(self):
        from live import Online, arrival
        from tests.test_field import GROUP12,NODES,P,Q,RULES

        class Still:
            table = [(0,Q)]*4096
            def step(self,state,goal,ticks):
                return state
            def bearing(self,x,z):
                return 0

        entries = {name:dict(xyz=P,yaw_signed=0) for name in ('F05','F06')}
        spec = dict(phases=[0],homes=['global'],yaw_offsets=[-36,36],
                    start_ms=dict(F05=[950],F06=[0]),profiles=[dict(true_ms=50,ticks=2)],
                    marker_margin=0,sweep=dict(phases=[dict(sweep=30,index=0,seconds=59.99)]))
        cfg = dict(entry_window=[12,12],seed=1,draw_budget=64,tod=1,branch_budget=32,
                   gaps={'F05>F06':[1]},clocked=spec)
        maps = {n:(NODES,[GROUP12]) for n in (20005,20006)}
        kw = dict(motion=Still(),entries=entries,profiles={1:(30,1,4)})
        with self.assertRaises(ValueError):
            Online(maps,dict(cfg,tail=[0]),RULES,**kw)
        s = Online(maps,cfg,RULES,**kw)
        c = s.clocked
        # Hold H, facing +Z. A stationary marker does not suppress generation.
        marker = [(P[i],P[i]) for i in (0,2)]
        c.cue(0,0)
        s.observe('F05',0,marker,[])
        c.lanes.pop()  # previously rejected input correction cannot reappear
        c.solve([])
        self.assertEqual(s.bits,1<<14)
        self.assertEqual(c.lanes[0].sweep.index,1)
        # Continuing positive evidence reads the old B without adding a trial.
        spec['continuations'] = 'active'
        obj = dict(samples=3,species=56,foot=[60,145],track=7,new_configuration=False)
        report = s.observe('F05',0,marker,[obj])
        self.assertEqual(report['witnesses'][0]['matched'][0]['B'],14)
        self.assertEqual(s.bits,1<<14)
        s.observe('dark',1,None,[])
        self.assertEqual(c.lanes[0].sweep.index,1)
        c.cue(3,0)
        s.observe('F06',3,marker,[])
        c.solve([])
        lane, = c.lanes
        self.assertEqual(lane.walk.path.yaw_offset,-36)
        self.assertEqual((s.bits,lane.sweep.index),((1<<15)|(1<<17),2))
        self.assertTrue(all(not f.actors and f.clock==50 for f in lane.rows))
        self.assertEqual(arrival(s,[])['status'],'unknown_entry_consumption')
        c.cue(3+1/60,None)
        c.cue(3+2/60,0)
        self.assertEqual(s.observe('F06',3.04,marker,[])['status'],'interrupted_input')
        self.assertEqual(arrival(s,[])['status'],'unresolved_observations')

    def test_external_timer_excludes_pickups_but_keeps_floor_and_map_gap(self):
        from live import Online, arrival
        from tests.test_field import GROUP12,NODES,P,Q,RULES
        from tests.test_pickup_timer import timer

        class Still:
            table = [(0,Q)]*4096
            def step(self,state,goal,ticks):
                return state
            def bearing(self,x,z):
                return 0

        def session(**sweep):
            spec = dict(phases=[0],homes=['global'],start_ms=dict(F05=[950],F06=[950]),
                        profiles=[dict(true_ms=50,effective_ms=33,ticks=2)],gap_scan_ms=[33],sweep=sweep)
            cfg = dict(entry_window=[0,12],evidence=dict(lower=12,episodes=[]),seed=1,
                       draw_budget=64,tod=1,branch_budget=32,gaps={'F05>F06':[1]},clocked=spec)
            maps = {n:(NODES,[GROUP12]) for n in (20005,20006)}
            entries = {name:dict(xyz=P,yaw_signed=0) for name in ('F05','F06')}
            return Online(maps,cfg,RULES,motion=Still(),entries=entries,profiles={1:(30,1,4)})

        for spec in ({},dict(timer=timer(3599000,3610000))):
            s = session(**spec)
            self.assertEqual(s.observe('F05',0,None,[])['status'],'pickup_clock_unresolved')
            self.assertEqual(s.bits,1<<12)
        with self.assertRaises(ValueError):
            session(timer=timer(4000000),phases=[dict(sweep=30)])

        # Minimum 80000 earlier calls, plus F05, zero-ms gap and F06.
        for cap in (80000,80001,80002,80003):
            s = session(timer=timer(4000000,max_calls=cap))
            s.config['clocked']['gap_scan_ms'] = [0]
            s.clocked.cue(0,0)
            r = s.observe('F05',0,None,[dict(samples=2,species=56,foot=[60,145],track=7)])
            if cap != 80000:
                self.assertEqual(r['status'],'conditional')
                s.observe('dark',1,None,[])
                s.clocked.cue(300,0)
                r = s.observe('F06',300,None,[])
            if cap < 80003:
                self.assertEqual(r['status'],'pickup_call_bound_unresolved')
                self.assertEqual(arrival(s,[])['status'],'unresolved_observations')
            else:
                self.assertIsNone(r)
                self.assertFalse(s.blocked)

        for margin in (150,149,99):
            s = session(timer=timer(5399399-margin))
            obj = dict(samples=2,species=56,foot=[60,145],track=7)
            s.clocked.cue(0,0)
            r = s.observe('F05',0,None,[obj])
            self.assertEqual((r['entry_floor'],r['current']),(12,[14]))
            self.assertEqual(r['pickup']['remaining_ms'],margin-50)
            self.assertIsNone(r['witnesses'][0]['sweep'])
            s.observe('dark',1,None,[])
            # The PTS difference does not supply the pickup clock. The gap
            # draws and the explicitly modeled gap update are independent.
            s.clocked.cue(300,0)
            r = s.observe('F06',300,None,[])
            if margin<150:
                self.assertEqual(r['status'],'pickup_clock_unresolved')
                self.assertEqual(arrival(s,[])['status'],'unresolved_observations')
            else:
                self.assertIsNone(r)
                s.clocked.solve([])
                self.assertEqual(s.bits,1<<17)
                lane, = s.clocked.lanes
                self.assertEqual(lane.sweep.elapsed_upper_ms,150)
                self.assertEqual(lane.sources[0][1:],(1<<14,1))

    def test_only_a_broken_ray_can_change_local_offset(self):
        from live import Online
        from tests.test_field import GROUP12,NODES,P,Q,RULES

        class Still:
            table = [(0,Q)]*4096
            def step(self,state,goal,ticks):
                return state
            def bearing(self,x,z):
                return 0

        maps = {n:(NODES,[GROUP12]) for n in (20005,20006)}
        spec = dict(phases=[0],homes=['global'],yaw_offsets=[0,72],cue_offsets=[-36,36],
                    start_ms=dict(F05=[0],F06=[950]),profiles=[dict(true_ms=50,ticks=2)],
                    marker_margin=0,continuations='active',
                    sweep=dict(phases=[dict(sweep=29,index=0,seconds=0)]))
        cfg = dict(entry_window=[9,20],seed=1,draw_budget=64,tod=1,branch_budget=32,
                   gaps={'F05>F06':[0,2]},clocked=spec)
        entries = {name:dict(xyz=P,yaw_signed=0) for name in ('F05','F06')}
        for broken in (False,True):
            s = Online(maps,cfg,RULES,motion=Still(),entries=entries,profiles={})
            c = s.clocked
            c.cue(0,0)
            s.observe('F05',0,None,[])
            c.lanes = [l for l in c.lanes if l.walk.path.yaw_offset==72 and l.walk.path.cue_offset==36]
            if broken:
                c.cue(1,None)
                s.observe('dark',1,None,[])
            c.cue(2,0)
            obj = dict(samples=2,species=56,foot=[60,145],track=7,new_configuration=True)
            result = s.observe('F06',2,None,[obj])
            self.assertEqual(result['cue_offsets'],[-36,36] if broken else [36])
            self.assertEqual({l.walk.path.yaw_offset for l in c.lanes},{72})
            # Restrict through the gap to the SAME F05 path and width.
            for l in c.lanes:
                self.assertEqual(l.entry_bits,sum(1<<z for z in result['entry_values']))
                for path,mask,width in l.sources:
                    self.assertEqual(path.cue_offset,36)
                    self.assertEqual(mask,(l.entry_bits>>width)&sum(1<<i for i in range(9,21)))
            for row in result['witnesses']:
                previous = row['previous_field']
                self.assertEqual(previous['A']+previous['gap'],row['Z'])
                self.assertEqual(row['births'][0]['B'],row['matched'][0]['B'])

    def test_marker_only_prunes_last_cut_without_advancing_it(self):
        from live import Online,arrival
        from player.movement import Motion
        from tests.test_field import GROUP12,NODES,P,Q,RULES

        class Straight:
            table = [(0,Q)]*4096
            step = Motion.step
            def bearing(self,x,z):
                return 0

        group = dict(id=30,entries=[(31,5),(108,5),(83,5),(3,1)],delay=3,tod=2)
        plans = [('probe',[(33,(42*Q,Q,-13*Q),(-Q,0,0))]*150)]
        spec = dict(start='F06',phases=[0,1],homes=['global'],start_ms=dict(F06=[967]),
                    profiles=[dict(true_ms=33,ticks=2)],marker_margin=0,foot_margin=2500,
                    sweep=dict(phases=[dict(sweep=30,index=0,seconds=59.88)],full={'1':False}))
        cfg = dict(entry_window=[32,32],seed=1,draw_budget=500,tod=1,branch_budget=32,
                   clocked=spec,to_shrine=[0])
        for end,z,pending in [(8,960,0),(12,2386,2)]:
            s = Online({20006:(NODES,[GROUP12]),7402:(NODES,[group])},cfg,RULES,
                       motion=Straight(),entries={'F06':dict(xyz=P,yaw_signed=0)},profiles={1:(30,1,4)})
            for i in range(9):
                s.clocked.cue(i/60,0)
                if i%4==0:
                    obj = dict(samples=2,species=57,foot=[60,145],track=1)
                    s.observe('F06',i/60,None,[obj] if i==8 else [])
            self.assertEqual(s.bits,(1<<34)|(1<<36))
            self.assertEqual(arrival(s,plans)['status'],'no_common_first_birth')
            for i in range(9,end+1):
                s.clocked.cue(i/60,0)
            marker = [(P[0]-10,P[0]+10),(P[2]+z-10,P[2]+z+10)]
            self.assertIsNone(s.observe('F06',end/60,marker,[]))
            lane, = s.clocked.lanes
            self.assertEqual(s.parents,{0:lane.rows})
            self.assertEqual((s.bits,s.last,len(lane.walk.pending)),(1<<34,8/60,pending))
            result = arrival(s,plans)
            self.assertEqual((result['status'],result['trials'][0]['worst_ms']),('conditional',3003))

    def test_no_invented_shrine_at(self):
        from live import Online,arrival
        config = dict(entry_window=[10,13],seed='0x32741',draw_budget=64,offsets=[[0,0]])
        session = Online({},config)
        session.enter('F06',42.)
        self.assertEqual(arrival(session,[])['status'],'unknown_entry_consumption')
        config['to_shrine'] = [1,2]
        self.assertEqual(arrival(session,[])['entry_count'],5)
        session.unmatched.append(43.)
        self.assertEqual(arrival(session,[])['status'],'unresolved_observations')

    def test_quotient_preserves_unknown_read(self):
        from collections import defaultdict
        from live import Actor, Branch, Tape, join_offsets, bind_observations
        from tests.test_shrine import GROUP
        parent = Branch('path',(Actor(1,12,0),))
        branch = Branch('path',(Actor(1,12,2), Actor(2,12,0,56)),2)
        out = defaultdict(lambda:defaultdict(int))
        join_offsets(out,parent,{(3,):1<<9,(1,):1<<10},branch,1<<11,[0,2])
        key, = out
        self.assertEqual(out[key],{(5,0):1<<11,(7,0):1<<13})
        # Both entries re-read R[6], neither may use a different row's age.
        _, rows = bind_observations(Tape(1,16),{12:GROUP},key,out[key],{1:1},{1:{((),0.)}})
        self.assertEqual(rows,out[key])
