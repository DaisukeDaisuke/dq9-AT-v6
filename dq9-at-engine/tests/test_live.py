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

    def test_quotient_preserves_unknown_read(self):
        from live import Actor, Branch, stationary_key
        a = Branch('path',(Actor(1,12,3), Actor(2,12,0,56)),5)
        b = stationary_key(a,2)
        self.assertEqual(b.actors[0].age,5)
        self.assertEqual(b.actors[1].observed,56)
        self.assertNotEqual(b,stationary_key(a,1))
