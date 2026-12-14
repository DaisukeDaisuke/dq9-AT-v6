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
