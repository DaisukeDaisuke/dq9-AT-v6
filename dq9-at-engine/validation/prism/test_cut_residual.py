from collections import defaultdict
from dataclasses import replace
import unittest

from field import Field, Q
from field_slide import Slide, Support
from micro_slide import interpretations
from shrine import Tape
from tests.test_field import GROUP12, NODES, P, RULES, step
from .cut_residual import explain, wildcard, widths
from .micro import observations


class CutResidualTests(unittest.TestCase):
    def setUp(self):
        self.model = Slide(Tape(1,128),NODES,[GROUP12],RULES)
        self.seq = {i:replace(step(i),pts=i) for i in (1,2)}
        self.spot = dict(id=9,segment=1,x=8,y=38,bound=[56])

    def test_freely_chosen_reads_are_not_freely_chosen_positions(self):
        # First directional birth S is west of P. An arbitrary species read
        # can make S a Moormon, but cannot put the same actor east of P.
        spots = {1:[self.spot],2:[self.spot]}
        lanes = {0:self.seq}
        self.assertEqual(wildcard(self.model,lanes,spots,2,48)['possible_y'],{0:[2]})
        spots[2] = [dict(self.spot,x=230)]
        info = wildcard(self.model,lanes,spots,2,48)
        self.assertEqual((info['before'],info['possible_y'],info['unfinished']),([0],{},[]))

    def test_only_final_margin_changes(self):
        # At one depth the same actor must share the same horizontal scale.
        # First span starts at 39. The second ends at 37: two pixels short.
        names = {}
        spots = {1:[dict(self.spot,x=68)],2:[self.spot]}
        def demands(f):
            return interpretations([observations(dict(f=f,spots=spots[f]),names,29,'all')],f,100)
        first, = demands(1)
        states,_ = self.model.join({Field(clock=950):Support(1<<7)},[self.seq[1]],P,first)
        options = demands(2)
        result = explain(self.model,{0:self.seq},1,2,{0:states},options,spots,names,29)
        self.assertEqual(result['nearest']['margin'],31)
        self.assertEqual(result['widths'],{0:1})
        self.assertEqual(result['edge_control']['last'],(2,1))
        self.assertEqual(result['observations'][0]['only_this_position'],0)
        self.assertEqual(next(iter(states.values())).bits,1<<9)

    def test_last_width_includes_registration_and_pickup_not_earlier_reads(self):
        first,_ = self.model.join({Field(clock=950):Support(1)},[self.seq[1]],P,[])
        parents = {replace(f,clock=950):n for f,n in first.items()}
        t = replace(self.seq[2],facing=(0,0,Q),pickup=(0,2))
        end,_ = self.model.join(parents,[t],P,[])
        n, = end.values()
        registrations = defaultdict(int)
        self.assertEqual(widths(n,registrations),{2:1<<4,4:1<<6})
        self.assertEqual(registrations,{(2,1,12,2):(1<<4)|(1<<6)})
