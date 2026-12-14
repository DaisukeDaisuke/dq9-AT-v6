import unittest
from consumers import entry_floor,entry_draws,Sweep,between
from reaction import Behaviour
from shrine import Branch,Tape,Opportunity,update
from tests.test_shrine import NODES,GROUP


class Consumers(unittest.TestCase):
    def test_proof(self):
        episode = dict(origin='a',start=1,end=5,empty_start=True,distinct_births=2,reason='two distinct births')
        ledger = dict(lower=20,origin='a',episodes=[episode,dict(origin='a',start=5,end=6,reason='battle')])
        self.assertEqual(entry_floor(ledger),24)
        ledger['episodes'].append(episode)
        with self.assertRaises(ValueError):
            entry_floor(ledger)
        self.assertEqual(entry_draws(dict(loaded_rank_sizes=[0,1,4],other=[0,2])),[2,4])

    def test_scan(self):
        schedule = Sweep({1:(30,1,4)})
        self.assertEqual(schedule.tick(33),(0,))
        self.assertEqual(schedule.tick(33),(2,))
        schedule.sweep = 30
        for full,expected in [(None,(0,2)),(True,(0,)),(False,(2,))]:
            schedule.index = 1
            self.assertEqual(schedule.tick(33,full=full),expected)
        schedule.index = 98
        for _ in range(2):
            self.assertEqual(schedule.tick(33,special=[0,1]),(0,))
        due = Sweep({},sweep=60,index=98,window_start=60)
        with self.assertRaises(ValueError):
            due.tick(33)
        self.assertEqual(due.tick(33,special=[0,1]),(0,1))
        self.assertEqual(between([(1,(2,)),(2,(0,2)),(3,(2,))],1,3),(2,4))

    def test_order(self):
        # p=12. Same total, but raw[14] permits 56 and raw[15] doesn't.
        tape = Tape(1,32)
        move = Opportunity((),(),1,after=(1,))
        birth = Opportunity((1,),(1,),1,False)
        def result(steps):
            return update(tape,NODES,[GROUP],Branch('p'),1<<12,steps,{1:56})
        self.assertFalse(result([move,birth]))
        out = result([birth,move])
        self.assertEqual(list(out.values()),[1<<15])
        self.assertEqual(next(iter(out)).actors[0].age,1)

    def test_detection_boundary(self):
        b = Behaviour(1,2,4,1,1)
        self.assertFalse(b.notices(1999,0))
        self.assertFalse(b.notices(2000,30720))
        self.assertTrue(b.notices(2000,30719))
        self.assertEqual(b.reactions(False,225),((10,0,None),))
        self.assertEqual(b.reactions(False,226),((4,0,None),))
        self.assertEqual(Behaviour(1,3,2,3,2).reactions(True,226),((6,1,0),(7,1,1)))
