"""Independent concrete enumeration and counterexamples for the ROM-only slide."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from at_chain import chain
from attempt_slide import birth_support, slide, witness
from validation.audit_attempt_gap import restrict_gap
from player.attempt_geometry import Q, geometry, heading_sectors, selectors
from rom_attempts import compile_attempts
from rta_birth_relation import compile_plan, pose_witness
from validation.audit_rom_attempts import audit_trace
from validation.audit_birth_interval import interval_support


def node(x, adj=(), flags=0, attr=1, z=0):
    return dict(xyz=(x,0,z), adj=list(adj), flags=flags, attr=attr)


def pose(x, parents=(), home=0):
    return dict(node=home, parents=list(parents), supported=True,
                box=((x*Q,x*Q),(0,0),(0,0)), self_candidate=[False])


def group(gid=7, delay=0, species=1):
    return dict(id=gid, attr=1, tod=2, delay=delay, entries=[(species,1)])


def graph(nodes, tracks, groups, attempts=2, policy='hold', budget=100):
    positions = dict(nodes=nodes, layers=[[pose(-1)], [pose(0, [0])]], rows=[{},{}])
    base = compile_plan(positions, tracks, groups, 1, heading_span=1, keep_cells=True)
    p = compile_attempts(base, nodes, groups, policy, attempts, budget)
    return json.loads(json.dumps(p)), positions


def track(target, start=1, end=1):
    return dict(species=[1], earliest=start, birth_nodes=[target],
                observations=[dict(sample=i) for i in range(start, end+1)])


def tape(seed, cap):
    out = [None]
    for _ in range(cap):
        seed = (1103515245*seed+12345) & 0xffffffff
        out.append((seed >> 16) & 32767)
    return out


class AttemptTest(unittest.TestCase):
    def test_interval_keeps_counts_and_terminal_offsets_joint(self):
        def state(mask, failures, birth, succ):
            return dict(entry_mask=mask, edges=[(-1, failures, birth, succ)])
        events = [dict(width=w, choices=(), ranges=[(0, 32768)]*w) for w in (1, 2)]
        plan = dict(format='rta-rom-attempts-v1', tracks=[{}, {}], events=events,
                    attempts_per_sample=2, layers=[
                        [state(0, [0], 1, [0])], [state(1, [0, 1], 1, [0])],
                        [state(3, [1], -1, [])]])
        def query(counts=None):
            return interval_support(plan, 7, 3, 10, 1, event_counts=counts)
        self.assertEqual(query([1, 2, 1]), [dict(start=0, stop=1, retries=1, terminal_y=[7, 8])])
        self.assertEqual(query([2, 1, 0]), [dict(start=0, stop=1, retries=0, terminal_y=[5])])
        self.assertEqual(query([1, 3, 0]), [])
        self.assertEqual(sorted({y for row in query() for y in row['terminal_y']}),
                         birth_support(plan, 7, 3, 10)['Y_at_Z'])

    def test_rank_tie_and_optional_self(self):
        nodes = [node(0, [2,1]), node(6,z=-2), node(6,z=2)]
        sig, _ = geometry(nodes, pose(0), [((Q,Q),(0,0))], [])
        self.assertEqual([w for _,w in selectors(sig, set())], [2])
        self.assertEqual([w for _,w in selectors(sig, {2})], [1])
        self.assertFalse(list(selectors(sig, {1,2})))
        c = dict(pose(0), self_candidate=[False,True])
        sig, _ = geometry(nodes,c,[((-Q,-Q),(0,0))],[])
        self.assertEqual([(len(rows),w) for rows,w in selectors(sig,set())], [(2,None),(3,None)])
        all_yaws = heading_sectors(c['box'],c['box'],0)
        ring = [node(0,[1,2,3,4]),node(6),node(-6),node(0,z=6),node(0,z=-6)]
        sig,_ = geometry(ring,pose(0),all_yaws,[])
        self.assertEqual({w for _,w in selectors(sig,set())}, {1,2,3,4})
        self.assertIn(None, {w for _,w in selectors(sig,{1})})

    def test_blocked_winner_is_not_filtered_before_selection(self):
        nodes = [node(0,[1,2]),node(4,flags=2),node(3,z=3)]
        p, _ = graph(nodes,[track(2)],[group()])
        self.assertEqual(slide(p,7,0,20,20,10)['bounded_Z_count'],0)

    def test_fallback_failure_enumeration(self):
        # Facing east, both targets behind. Raw even -> flagged node 2,
        # odd -> node 1. The *unobserved* failed attempts are still guarded.
        # Group 7 requires delay 4, so even after selecting node 1 there
        # may be a group-only failure. No arbitrary +1 is allowed.
        nodes = [node(0,[2,1]),node(-6),node(-8,flags=2)]
        p, positions = graph(nodes,[track(1)],[group(7,4),group(8,0,2)])
        for seed in (0,206657,0xffffffff):
            cap = 32
            raw = tape(seed,cap)
            result = slide(p,seed,2,28,cap,10)
            for z in range(2,29):
                ends = set()
                def visit(sample, used, a):
                    if sample == 0:
                        visit(1,0,a)
                    if used == 2 or a == cap:
                        return
                    if raw[a+1] % 2 == 0:
                        visit(sample,used+1,a+1)
                    elif a+2 <= cap and int(2*((raw[a+2]-1)/32767.0)) == 0:
                        visit(sample,used+1,a+2)
                        if sample == 1 and a+3 <= cap:
                            ends.add(a+3)
                visit(0,0,z)
                for c in result['cases']:
                    y = c['Y']
                    expected = z+y in ends
                    self.assertEqual(bool(int(c['Z_mask_hex'],16) & (1 << z)),expected)
                    if z+y > cap:
                        continue
                    w = witness(p,seed,z,y)
                    self.assertEqual(w is not None,expected)
                    if w:
                        self.assertEqual(sum(e['width'] for e in w['events']),y)
                        self.assertEqual(w['events'][-1]['choices'],[2,1])
                        self.assertEqual(w['events'][-1]['draws'][0]%2,1)
                        self.assertEqual(len(pose_witness(p,w['event_classes'],positions)),2)
        with self.assertRaises(ValueError):
            graph(nodes,[track(1)],[group()],budget=1)

    def test_singleton_fallback_and_delay_threshold(self):
        nodes = [node(0,[1]),node(-6)]
        p,_ = graph(nodes,[track(1)],[group(delay=1)])
        s = slide(p,5,0,10,10,8)
        self.assertEqual([c['count'] for c in s['cases']], [0,8,0,0,0,0,0])
        p,_ = graph(nodes,[track(1)],[group(delay=2)])
        self.assertEqual([c['count'] for c in slide(p,5,0,10,10,8)['cases']], [0,8,0,6,0,4,0])
        self.assertEqual([e['kind'] for e in witness(p,5,0,7)['events']],
                         ['group_delay','group_delay','birth'])

    def test_normal_move_releases_and_reserves_before_next_birth(self):
        nodes = [node(0,[1,2]),node(5,[4,3,2]),node(5,z=3),node(5,z=-3),node(3,attr=2)]
        first = track(1,0,1)
        p,_ = graph(nodes,[first,track(1)],[group()])
        self.assertIsNone(witness(p,5,0,4))
        first['normal_moves'] = [dict(sample=1,targets=[2])]
        p,_ = graph(nodes,[first,track(1)],[group()])
        for z in range(20):
            w = witness(p,5,z,5)
            self.assertEqual(w is not None, tape(5,25)[z+3]%2==1)
            if w:
                self.assertEqual([e['kind'] for e in w['events']],['birth','normal_move','birth'])
                self.assertEqual(w['events'][1]['choices'],[3,2])
        p,_ = graph(nodes,[first,track(2)],[group()])
        self.assertEqual(slide(p,5,0,20,20,10)['bounded_Z_count'],0)
        with self.assertRaises(ValueError):
            graph(nodes,[first,track(1)],[group()],policy='free')

    def test_oracle_separates_increments(self):
        p,_ = graph([node(0,[1]),node(-6)],[track(1)],[group(delay=4)])
        rows = [dict(atDraws=0, actors=dict(monsters=[])),
                dict(atDraws=5, actors=dict(monsters=[dict(instance=9,spawnTable=7)]))]
        route = []
        self.assertTrue(audit_trace(p,rows,[9],0,[[],[2,3]],pin=route)['joint'])
        self.assertEqual(len(route), len(rows))
        self.assertEqual(birth_support(dict(p, layers=route), 0, 0, 5)['Y_at_Z'], [3,5])
        self.assertFalse(audit_trace(p,rows,[9],0,[[],[1,1,3]])['joint'])

    def test_gap_and_birth_support(self):
        # Same poses, births and held state. Singleton fallback consumes 1
        # on crowd rejection or 2 on group delay. Both raw guards are full.
        def event(ranges, choices=()):
            return dict(width=len(ranges)+bool(choices), choices=choices,
                        node_index=53, ranges=ranges)
        full = (0, 32768)
        events = [event([full,full]), event([], [53]), event([full],[53])]
        def state(mask, birth=-1, failures=(), move=-1, succ=(0,)):
            return dict(entry_mask=mask, held=[], edges=[(move, failures, birth, succ)])
        p = dict(format='rta-rom-attempts-v1', tracks=[{}, {}], events=events,
                 attempts_per_sample=2, layers=[
                     [state(0, 0)], [state(1, failures=[1,2], move=1)],
                     [state(1, failures=[1,2])], [state(1, 0, succ=())]])
        v = restrict_gap(p, 2)
        # Block retries in sample 1, not the move. Two retries are legal
        # at sample 2, and neither retry resets the success cooldown.
        cuts = birth_support(v, 0, 10, 10)
        self.assertEqual(cuts['Y_after_birth'], [[2],[5,6,7,8,9]])
        self.assertEqual(cuts['Y_at_Z'], [5,6,7,8,9])
        self.assertEqual(birth_support(v, 0, 10, 10, cap=16)['Y_at_Z'], [5,6])
        for gap in (1,2,3,4):
            view = restrict_gap(p, gap)
            ys = birth_support(view, 0, 10, 12)['Y_at_Z']
            self.assertEqual(ys, [y for y in range(13) if witness(view,0,10,y)])
        self.assertEqual(restrict_gap(p, 4)['layers'][0], [])
        self.assertEqual(restrict_gap(p, 1, first=1)['layers'][0], [])
        self.assertEqual(slide(p,0), slide(restrict_gap(p,1),0))
        with self.assertRaises(ValueError):
            restrict_gap(p, 2, budget=2)
        # A legal prefix must not be reported when its suffix is impossible.
        self.assertEqual(birth_support(v, 0, 10, 4)['Y_after_birth'], [[],[]])

    def test_gap_context_survives_join(self):
        def state(mask, *edges):
            return dict(entry_mask=mask, held=[], edges=edges)
        # First birth either at 0 or 1. Both histories meet at the same
        # original vertex at 2, but only the earlier one can spawn there.
        birth = (-1, (), 0, (0,))
        wait = (-1, (), -1, (1,))
        p = dict(format='rta-rom-attempts-v1', layers=[
            [state(0, birth, wait)],
            [state(1, (-1, (), -1, (0,))), state(0, birth)],
            [state(1, (-1, (), 0, ()))]] )
        v = restrict_gap(p,2)
        self.assertEqual(len(v['layers'][1]), 1)
        self.assertEqual(v['layers'][0][0]['edges'], [(-1, (), 0, [0])])

    def test_blackout_absolute_bits_and_joint_predecessors(self):
        def relation(lo, pairs):
            return dict(format='rta-rom-support-v1',seed=1,lo=lo,hi=50,current_cap=60,max_y=10,
                        cases=[dict(Y=y,Z_mask_hex=hex(1<<z),count=1) for z,y in pairs])
        before = relation(10,[(10,7),(15,3)])
        after = relation(15,[(15,2),(19,3),(20,4),(24,5)])
        self.assertEqual(chain(before,after)['retained'],before)
        r = chain(before,after,reentry=True,dmin=2,dmax=2)
        self.assertEqual(r['current_AT'],[22,24])
        self.assertEqual([e['A'] for e in r['predecessors']],[17,18])
        self.assertEqual([e['after_case'] for e in r['cases']],[1,2])
        self.assertEqual(r['status'],'UNRESOLVED_FIELD_TRANSITIONS')
        self.assertTrue(chain(before,after,reentry=True)['outside_window'])
        with self.assertRaises(ValueError):
            chain(before,dict(after,seed=2),reentry=True)


if __name__ == '__main__':
    unittest.main()
