"""Independent exhaustive comparison of the clock-free birth relaxation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rta_birth_relation import (birth_guards, compile_events, compile_plan, pose_witness,
                                scaled_range, slide, witness)
from validation.audit_birth_support import audit


def plan(layers, first, guards):
    return dict(format='rta-birth-relaxation-v1', layers=layers, first=first, unresolved=[], certified=False,
                tracks=[{} for _ in first], guards=guards)


def cell(options, successors, n):
    return dict(options=options, successors=successors, before=list(range(1 << n)))


def brute(p, seed, z, cap):
    """Enumerate transitions forward without bitsets, including unknown draws."""
    raw = []
    for _ in range(cap + 1):
        raw.append(seed >> 16 & 32767)
        seed = (seed * 0x41c64e6d + 0x3039) & 0xffffffff
    full = (1 << len(p['tracks'])) - 1
    todo = [(0, c, 0, z) for c in range(len(p['layers'][0]))]
    seen, ends = set(), set()
    while todo:
        i, c, m, a = state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        node = p['layers'][i][c]
        if m not in node['before']:
            continue
        if a < cap:
            todo.append((i, c, m, a + 1))
        for t, _, g in node['options']:
            if m & (1 << t) or a + 2 > cap:
                continue
            if any(l <= raw[a + 1] < h and u <= raw[a + 2] < v
                   for _, l, h, u, v in p['guards'][g]):
                todo.append((i, c, m | (1 << t), a + 2))
        due = sum(1 << t for t, f in enumerate(p['first']) if f <= i)
        if m & due == due:
            if i == len(p['layers']) - 1 and m == full:
                ends.add(a)
            for k in node['successors']:
                todo.append((i + 1, k, m, a))
    return ends


class RelationTest(unittest.TestCase):
    def test_scaled(self):
        for n in (1, 2, 3, 12, 17, 21):
            intervals = [scaled_range(n, i, i + 1) for i in range(n)]
            for r in range(32768):
                x = int(n * ((r - 1) / 32767.0))
                self.assertTrue(intervals[x][0] <= r < intervals[x][1])

    def test_group(self):
        groups = [dict(id=12,tod=0,attr=1,entries=[(1,7),(56,6),(57,5),(63,3)]),
                  dict(id=14,tod=1,attr=1,entries=[(1,4),(56,4),(57,4),(63,5)]),
                  dict(id=15,tod=2,attr=2,entries=[(23,5),(32,5),(57,2)])]
        self.assertEqual(birth_guards(groups,1,1,{1}), ((12,0,32768,0,10924),))
        self.assertEqual(birth_guards(groups,2,1,{1}), ())
        self.assertEqual(birth_guards(groups,2,1,{57}), ((15,0,32768,27307,32768),))
        self.assertEqual(birth_guards(groups,0,0,{1})[0][0],14)

    def test_reverse_against_enumeration(self):
        # Two alternate spatial histories, order not prescribed. A deadline
        # forces track 0 to be born no later than the first sample.
        p = plan([[cell([(0,0,0),(1,0,1)], [0],2),
                   cell([(0,1,1)], [1],2)],
                  [cell([(1,2,0)], [],2),cell([(1,3,1)], [],2)]],
                 [0,1], [[(1,0,32768,0,16000)], [(2,0,32768,16000,32768)]])
        for seed in (0, 206657, 0xffffffff):
            cap, lo, hi, extra = 24, 2, 21, 5
            r = slide(p, seed, lo, hi, cap, extra)
            expected = [0] * (extra + 1)
            relaxed = 0
            for z in range(lo, hi + 1):
                ends = brute(p,seed,z,cap)
                if ends:
                    relaxed |= 1 << z
                for a in ends:
                    e = a-z-4
                    if 0 <= e <= extra:
                        expected[e] |= 1 << z
            self.assertEqual([int(c['Z_mask_hex'],16) for c in r['cases']],expected)
            self.assertEqual(int(r['relaxed_Z_mask_hex'],16),relaxed)

    def test_no_cross_path_mix(self):
        p = plan([[cell([(0,0,0)],[0],2),cell([(1,1,0)],[1],2)],
                  [cell([],[],2),cell([],[],2)]], [1,1], [[(1,0,32768,0,32768)]])
        self.assertEqual(slide(p,1,0,20,20,5)['relaxed_Z_count'],0)

    def test_joint_anchor(self):
        # A broad projected spawn AABB reaches both sightings separately,
        # but a single stationary birth anchor cannot reach both.
        nodes = [dict(xyz=[0,0,0],adj=[1],attr=1,flags=0),
                 dict(xyz=[20,0,0],adj=[0],attr=1,flags=0)]
        c = dict(node=0, box=[[0,0]]*3, self_candidate=[False], supported=True, parents=[])
        p = dict(nodes=nodes, rows=[{},{}], layers=[[c],[dict(c,parents=[0])]])
        tracks = [dict(species=[1], observations=[dict(sample=i, world=[[x,x],[0,0]])
                                                   for i,x in enumerate([3,7])])]
        groups = [dict(id=1,tod=2,attr=1,entries=[(1,1)])]
        def supported(radius):
            graph = compile_plan(p, tracks, groups, 1, anchor_radius=radius)
            return any(0 in c['before'] for c in graph['layers'][0])
        self.assertFalse(supported(1))
        self.assertTrue(supported(2))
        with self.assertRaises(ValueError):
            supported(float('nan'))

    def test_pose_witness_follows_parents(self):
        nodes = [dict(xyz=[0,0,0],adj=[1],attr=1,flags=0),
                 dict(xyz=[6,0,0],adj=[0],attr=1,flags=0)]
        def c(parents):
            return dict(node=0, box=[[0,0]]*3, self_candidate=[False], supported=True, parents=parents)
        p = dict(nodes=nodes, rows=[{},{}], layers=[[c([]),c([])],[c([1]),c([0])]])
        t = [dict(species=[1], observations=[dict(sample=1)])]
        groups = [dict(id=1,tod=2,attr=1,entries=[(1,1)])]
        graph = compile_events(compile_plan(p,t,groups,1,keep_cells=True),'hold')
        path = witness(graph,0,0,2)['event_classes']
        self.assertEqual([r['cell'] for r in pose_witness(graph,path,p)], [0,1])
        p['layers'][1][1]['parents'].clear()
        with self.assertRaises(ValueError):
            pose_witness(graph,path,p)

    def test_held_node_release(self):
        p = plan([[cell([(0,7,0)], [0], 2)], [cell([(1,7,0)], [], 2)]],
                 [0,1], [[(1,0,32768,0,32768)]])
        p['tracks'] = [dict(observations=[dict(sample=0),dict(sample=1)]),
                       dict(observations=[dict(sample=1)])]
        def count(policy):
            return slide(compile_events(p,policy),1,0,10,10)['cases'][0]['count']
        self.assertEqual(count('hold'),0)
        self.assertEqual(count('free'),7)
        p['tracks'][0]['observations'].pop()
        self.assertEqual(count('hold'),7)
        with self.assertRaises(ValueError):
            compile_events(p,'hold',budget=1)

    def test_event_order_and_witness(self):
        # Only the first guard can reserve 8, leaving 7 free at sample 1.
        # No second birth in the same sample; no crossing the two leases.
        p = plan([[cell([(0,8,0),(0,7,1),(1,7,1)], [0], 2)],
                  [cell([(1,7,1)], [], 2)]], [0,1],
                 [[(1,0,32768,0,16000)], [(2,0,32768,16000,32768)]])
        p['tracks'] = [dict(observations=[dict(sample=0),dict(sample=1)]),
                       dict(observations=[dict(sample=1)])]
        expected = dict(p, layers=[[cell([(0,8,0)], [0], 2)], [cell([(1,7,1)], [], 2)]])
        compiled = compile_events(p,'hold')
        for seed in (0, 206657, 0xffffffff):
            r = slide(compiled,seed,0,20,28,4)
            for z in range(21):
                ends = brute(expected,seed,z,28)
                for case in r['cases']:
                    y = case['Y']
                    ok = z + y in ends
                    self.assertEqual(bool(int(case['Z_mask_hex'],16) & (1 << z)), ok)
                    w = witness(compiled, seed, z, y)
                    self.assertEqual(w is not None, ok)
                    if w:
                        self.assertEqual([e['node_index'] for e in w['events']], [8,7])
                        self.assertEqual(w['events'][1]['held'], ((0,8),))
                        self.assertEqual(sum(2+e['unknown_before'] for e in w['events'])
                                         + w['unknown_after'], y)
                        self.assertLess(w['events'][0]['draws'][1],16000)
                        self.assertGreaterEqual(w['events'][1]['draws'][1],16000)

    def test_pose_link_control(self):
        # Paths permit low/low and high/high only. Pooling each sample
        # separately also permits low/high and high/low.
        p = plan([[cell([(0,1,0)], [0], 2), cell([(0,2,1)], [1], 2)],
                  [cell([(1,3,0)], [], 2), cell([(1,4,1)], [], 2)]], [0,1],
                 [[(1,0,32768,0,16000)], [(2,0,32768,16000,32768)]])
        p['tracks'] = [dict(observations=[dict(sample=i)]) for i in (0,1)]
        compiled = compile_events(p,'hold')
        result = slide(compiled,1,0,100,100)
        report = audit(compiled,result)
        self.assertGreater(report['cut_pose_links']['changed_ZY'],0)
        self.assertEqual(report['cut_pose_links']['counts'], [97])

    def test_support_audit(self):
        # Both guards exist, but only in chronological order, not at entry.
        p = plan([[cell([(0,0,0)],[0],2)], [cell([(1,1,1)],[],2)]],
                 [1,1], [[(1,0,32768,0,16000)], [(2,0,32768,16000,32768)]])
        def measure():
            return audit(p, slide(p,1,0,100,100,2))
        a = measure()
        self.assertGreater(a['pooled']['changed_ZY'], 0)
        self.assertGreater(a['entry_only']['changed_ZY'], 0)
        p['layers'][0][0]['options'].append((1,1,1))
        a = measure()
        self.assertEqual(a['full_pool_prefix'], 1)
        for key in ('entry_only', 'pooled'):
            self.assertEqual(a[key]['changed_ZY'], 0)
            self.assertEqual(a[key]['changed_relaxed_Z'], 0)

    def test_compile_no_cross_path_mix(self):
        nodes = [dict(xyz=[0,0,0],adj=[1],attr=1,flags=0),
                 dict(xyz=[6,0,0],adj=[0],attr=2,flags=0)]
        def c(n, parents):
            x = nodes[n]['xyz'][0]*4096
            return dict(node=n,box=[[x,x],[0,0],[0,0]],self_candidate=[False],
                        supported=True,parents=parents)
        positions = dict(nodes=nodes,rows=[{'t':0},{'t':1}],
                         layers=[[c(0,[]),c(1,[])],[c(0,[0]),c(1,[1])]])
        groups = [dict(id=1,tod=2,attr=1,entries=[(1,1)]),
                  dict(id=2,tod=2,attr=2,entries=[(2,1)])]
        tracks = [dict(species=[s],observations=[{'sample':1}]) for s in (1,2)]
        p = compile_plan(positions,tracks,groups,1)
        self.assertEqual(slide(p,1,0,20,20,4)['relaxed_Z_count'],0)
        positions['layers'][1][0]['parents']=[0,1]
        p = compile_plan(positions,tracks,groups,1)
        self.assertGreater(slide(p,1,0,20,20,4)['relaxed_Z_count'],0)


if __name__ == '__main__':
    unittest.main()
