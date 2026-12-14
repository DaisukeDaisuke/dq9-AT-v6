import struct
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None,'requires numpy and opencv')
class RomVisionTests(unittest.TestCase):
    def test_text_at_either_end_and_same_title(self):
        from vision.titles import glyphs, Titles
        text = '東西町１Ｆ'
        bits = np.random.default_rng(16).integers(0,2,(len(text),100),dtype=np.uint8)
        data = struct.pack('<HBB2xHII',13,10,10,len(text),16,16+len(text)*2)
        data += text.encode('cp932') + np.packbits(bits,axis=1,bitorder='little').tobytes()
        font = glyphs(data)
        np.testing.assert_array_equal(font['東'].ravel(),bits[0])
        matcher = Titles(font,{'A':'東町','B':'西町','C':'町','D':'東町　１Ｆ','E':'東町　１Ｆ'})
        for x in (0,206):
            frame = np.zeros((192,256,3),np.uint8)
            self.assertIsNone(matcher.read(frame))
            frame[3:13,x:x+50] = np.hstack([font[c] for c in '東町　１Ｆ'])[:,:,None]*210
            hit = matcher.read(frame)
            self.assertEqual(hit['keys'],['D','E'])
            self.assertEqual(hit['xy'],[x,3])
            frame[3:13,x:x+20] = np.hstack([font[c] for c in '西町'])[:,:,None]*210
            frame[:,x+20:] = 0
            self.assertEqual(matcher.read(frame)['keys'],['B'])

    def test_flat_frame_and_affine_contrast(self):
        from vision.rom_match import RomMatcher, edges, level
        img = np.zeros((192,256,3),np.uint8)
        tile = np.zeros((32,32,4),np.uint8)
        cv2.circle(tile,(16,16),15,(70,40,170,255),-1)
        cv2.rectangle(tile,(6,11),(25,19),(180,135,240,255),-1)
        bank = dict(views=np.array(['7_stand0_0_30']),bgra=tile[None],bounds=np.array([[0,0,20,20]]))
        matcher = RomMatcher(bank)
        self.assertEqual(matcher.locate(img),[])
        self.assertIs(level(img),img)
        img[:] = 90
        obj = cv2.resize(tile,(26,26))
        mask = obj[:,:,3]>0
        img[40:66,50:76][mask] = obj[:,:,:3][mask]
        fog = (img*.7+[35,30,25]).astype(np.uint8)
        self.assertEqual(matcher.locate(fog,{8}),[])
        for source in (img,fog):
            hits = matcher.locate(source,{7})
            self.assertEqual([h['species'] for h in hits],[7])
            self.assertLess(abs(hits[0]['foot'][0]-63),4)
        # The same template with competing labels must not force a species.
        twins = dict(views=np.array(['7_a','8_b']),bgra=np.stack([tile,tile]),
                     bounds=np.repeat(bank['bounds'],2,axis=0))
        ambiguous = RomMatcher(twins).locate(fog)
        self.assertEqual([h['species'] for h in ambiguous],[None])
        flat = np.zeros((16,16,3),np.float32)
        flat[:,8:] = 24
        self.assertGreater(edges(flat)@edges(flat*.6+48),.99)
        self.assertLess(edges(flat)@edges(flat.transpose(1,0,2)),.5)

    def test_joint_causal_trigger_and_gap(self):
        from live import Configurations, Tracks
        tracks = Tracks(.45)
        gate = Configurations()
        def observe(t,*xs):
            hits = [dict(species=78,foot=[x,70]) for x in xs]
            tracks.assign(t,hits)
            gate.mark(t,tracks.active,hits)
            return [h['track'] for h in hits if h.get('new_configuration')]
        self.assertEqual(observe(0,5),[])
        self.assertEqual(observe(.1,8,100),[])
        self.assertEqual(observe(.16,11,104),[1,2])
        self.assertEqual(observe(.55,20),[])
        self.assertEqual(observe(1,25,110),[])
        self.assertEqual(observe(1.31,110),[])  # do not bridge a lone proposal
        self.assertEqual(observe(1.45,110),[])
        self.assertEqual(observe(1.52,110),[tracks.serial])

    def test_recheck_after_missing_marker(self):
        from live import Configurations
        gate = Configurations()
        hit = dict(track=1,species=51,samples=2)
        gate.mark(0.,{1},[hit])
        gate.mark(.21,{1},[hit],usable=False)
        self.assertFalse(hit['new_configuration'])
        gate.mark(.27,{1},[hit])
        self.assertTrue(hit['new_configuration'])
        gate.mark(.34,{1},[hit])
        self.assertFalse(hit['new_configuration'])

    def test_shrine_registration_undoes_padding(self):
        from live import shrine_marker, SHRINE_PAD
        top = np.full((192,256,3),180,np.uint8)
        ref = np.full((576,352,3),180,np.uint8)
        cfg = dict(origin=[100,100],scale=8192)
        u,v = SHRINE_PAD
        self.assertIsNone(shrine_marker(top,ref,(u,v),cfg))
        top[117:120,115:118] = 0
        x,z = shrine_marker(top,ref,(u,v),cfg)
        for lo,hi in (x,z):
            self.assertLessEqual(lo,0)
            self.assertGreaterEqual(hi,0)
        moved = shrine_marker(top,ref,(u+10,v),cfg)
        self.assertEqual(z,moved[1])
        self.assertGreater(moved[0][0],x[1])

    def test_group_30_and_no_retroactive_at(self):
        from live import encounter_species, Online
        groups = [{'entries':[(3,1),(108,5),(21,0)]}]
        self.assertEqual(encounter_species({7402:((),groups)}),{'D04M02':{3,108}})
        session = Online({},dict(seed=1,entry_window=[0,10],offsets=[[0,0]],draw_budget=64))
        session.enter('F06',4.)
        before = session.bits
        self.assertIsNone(session.observe('D04M02',7.,((0,0),(0,0)),[dict(species=3,samples=2)]))
        self.assertEqual((session.zone,session.last,session.bits),('F06',4.,before))
