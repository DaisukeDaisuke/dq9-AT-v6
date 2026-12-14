import unittest

from shrine import Actor, Branch
from validation.read_spacing import cross_map, extend, merge, short_intervals, summarize


class ReadSpacingTests(unittest.TestCase):
    def test_deferred_read_and_new_hidden_actor(self):
        parent = Branch('p', (Actor(1, 20, 0),))
        previous = {(parent, (3,)): {(5,): 1 << 9}, (parent, (1,)): {(7,): 1 << 10}}
        # Only the first left AT reaches 11. The observed actor reads draw 6,
        # not 9 or 11. A different, still hidden actor reads 11.
        child = Branch('p', (Actor(1, 20, 2, 10), Actor(2, 20, 0)), 2)
        edge = parent, {(3,): 1 << 9, (1,): 1 << 10}, child, 1 << 11, {1: 10}
        layer, labels = extend(previous, [edge], [0, 2])
        self.assertEqual(labels, ((20, 10),))
        self.assertEqual(merge(layer.values()), {(7, 5): 1 << 11, (9, 7): 1 << 13})
        self.assertEqual({ages for _, ages in layer}, {(0, 0), (0, 2)})
        self.assertEqual(summarize(merge(layer.values()))['B'], 1)

    def test_reobservation_does_not_create_another_draw(self):
        p = Branch('p', (Actor(1, 20, 0, 10),))
        prior = {(p, (0,)): {(2,): 1 << 10}}
        edge = p, {(0,): 1 << 10}, p, 1 << 10, {1: 10}
        layer, labels = extend(prior, [edge], [0])
        self.assertEqual(labels, ())
        self.assertEqual(layer, prior)
        self.assertEqual(cross_map(layer.values(), [1, 3]), {(3,): 1 << 11, (5,): 1 << 13})

    def test_same_spacing_can_support_different_reads(self):
        # A=10,d=0 and A=11,d=1 both read B=10; A=14 reads B=13.
        result = summarize({(2, 0): 1 << 10, (3, 1): (1 << 11) | (1 << 14)})
        self.assertEqual((result['A'], result['B']), (3, 2))
        self.assertEqual(result['suffixes'][1]['distinct_B_histogram'], {2: 1})

    def test_interval_crosses_observation_boundary(self):
        # Test the later group's delay, irrespective of actor storage order.
        p = Branch('p', (Actor(0, 20, 0, born_at=5.8), Actor(1, 20, 0, born_at=5.),
                         Actor(2, 22, 0, born_at=7.3), Actor(3, 20, 0, born_at=8.3)))
        self.assertEqual(list(short_intervals(p, {20: 0, 22: 3})),
                         [(5., 5.8, 20), (5.8, 7.3, 22)])
