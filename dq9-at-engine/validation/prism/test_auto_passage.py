"""No MP4, recording-specific time table, or supplied seed is needed here."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from field import Pose, Tick, Unresolved
from player.pin_motion import Pose as Player
from .auto_passage import confirm, parse_args, recording, shrine_visit, windows
from .cut_probe import schedule
from .map_index import visits


class AutoPassage(unittest.TestCase):
    def test_default_is_hybrid_and_comparison_modes_are_explicit(self):
        inputs = ['rom', 'enc', 'dev', 'video', 'out']
        self.assertEqual(parse_args(inputs), parse_args(inputs+['--hybrid-edge']))
        for flags, mode, dag in [([], 'hybrid', True), (['--edge-history'], 'hybrid', True),
                                 (['--dag-edge', '--edge-history'], 'dag', True),
                                 (['--legacy'], 'legacy', False), (['--probe'], 'probe', False)]:
            args = parse_args(inputs+flags)
            self.assertEqual((args.mode, args.dag_edge), (mode, dag))
            self.assertEqual(args.edge_history, '--edge-history' in flags)
        for flags in (['--legacy', '--edge-history'], ['--probe', '--edge-history'],
                      ['--hybrid-edge', '--dag-edge'], ['--legacy', '--dag-edge']):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(inputs+flags)

    def test_first_shrine_profile_is_not_reused_on_revisits(self):
        inputs = ['rom', 'enc', 'dev', 'video', 'out']
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(inputs + ['--shrine-visit', 'first'])
        default = parse_args(inputs + ['--hall-bank', 'bank']).shrine_visit
        visits = [dict(first=30, keys=['D04M01', 'D04M02'])]
        self.assertEqual(shrine_visit(default, 0, visits, 20), 'auto')
        self.assertEqual(shrine_visit(default, 0, visits, 40), 'unknown')
        self.assertEqual(shrine_visit(default, 1, [], 40), 'unknown')
        self.assertEqual(shrine_visit('first', 1, [], 40), 'unknown')
        self.assertEqual(shrine_visit('unknown', 0, [], 20), 'unknown')

    def test_read_right_edge_and_preserve_same_title(self):
        rng = np.random.default_rng(123)
        font = {c:rng.integers(0,2,(10,10),dtype=np.uint8) for c in '東西町地方'}
        names = {'F05':'東町地方','F06':'西町地方','other':'西町地方','short':'町地方'}

        def image(text):
            band = np.zeros((18,256,3),np.uint8)
            if text:
                band[3:13,247-10*len(text):247] = np.hstack([font[c] for c in text])[:,:,None]*215
            return band

        samples = [(100,image('東町地方')), (106,image('東町地方')), (112,image('')),
                   (118,image('西町地方')), (154,image('西町地方'))]
        for targets in (set(names),{'F05','F06'}):
            result = visits(samples,font,names,targets,13)
            self.assertEqual(result['samples'],5)
            self.assertEqual([v['hits'] for v in result['visits']],[2,1,1])
            self.assertEqual(result['visits'][1]['keys'],['F06','other'])
            self.assertEqual(list(windows(result['visits'])),[(84,139,118)])
        # A short suffix match alone must not masquerade as the target.
        self.assertFalse(visits(samples,font,names,{'short'},13)['visits'])

    def test_no_transfer_from_title_or_black_alone(self):
        self.assertFalse(list(windows([dict(first=21,last=27,keys=['F06'])])))
        with self.assertRaises(Unresolved):
            confirm([('F05',1),('D04',12),('F06',20)],100,101)
        with self.assertRaises(Unresolved):
            confirm([('F05',1),('F06',20)],100,145)
        route = [('F05',30),('F06',540)]
        self.assertEqual(confirm(route,100,120),(540,False))
        self.assertEqual(confirm([('M03',0),*route],100,120),(540,True))

    def test_recording_names_do_not_supply_an_arbitrary_seed(self):
        self.assertEqual(recording(Path('test-SaCQ.mp4'),None),(None,None))
        self.assertEqual(recording(Path('other.mp4'),27),(None,27))
        self.assertEqual(recording(Path('copy [SaCQBpX6PDA].mp4'),None),('SaCQ',0x32741))
        with self.assertRaises(ValueError):
            recording(Path('copy [SaCQBpX6PDA].mp4'),42)

    def test_single_lag_preserves_generation_pose_and_pickup_order(self):
        p = Player(0,0,0,393,0,True)
        path = SimpleNamespace(poses=(p,),commands=(0,0),start=11)
        model = SimpleNamespace(nodes=[dict(xyz=(0,0,0))],
                                motion=SimpleNamespace(table=[(0,4096)]),
                                target_facing=lambda yaw:(0,0,4096))
        before = Pose((0,0,0),(0,0,4096),0)
        seq = [Tick(i,before.xyz,before.facing,0,1,before=before) for i in (11,12)]
        profiles = {1:(30,1,4),2:(60,1,3)}
        a,b = schedule(model,path,seq,11,profiles)
        self.assertEqual((a.before,a.ticks,a.true_ms,a.effective_ms),(before,3,50,50))
        self.assertEqual((a.xyz,b.before.xyz,b.xyz),((0,0,1179),(0,0,1179),(0,0,1965)))
        self.assertEqual((a.pickup,b.pickup),((0,2),(0,)))
        self.assertEqual((b.ticks,b.true_ms,b.effective_ms),(2,33,33))
