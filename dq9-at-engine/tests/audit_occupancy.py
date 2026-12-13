import unittest

from validation.audit_occupancy import occupancy


class OccupancyTest(unittest.TestCase):
    def test_lease_source_is_not_the_local_occupancy(self):
        nodes = [{'adj': [1, 2, 3]}]
        layers = [[{'node': 0}, {'node': 1}]]
        base = {'layers': [[{'members': [0], 'geometry': (False, [(1, (), (), 2, True)], ())},
                            {'members': [1]}]]}
        state = dict(entry_mask=3, held=[(0, 2, 15), (1, 0, 12)], pose_class=0,
                     edges=[(-1, (0, 1), -1, [])])
        plan = dict(layers=[[state, dict(state, pose_class=1),
                             dict(state, held=[(0, 3, 15), (1, 0, 12)], edges=[(-1, (), -1, [])]),
                             dict(state, entry_mask=1)]],
                    events=[dict(kind='crowd_possible', node_index=1, choices=[1, 3], width=1),
                            dict(kind='group_delay', node_index=1, choices=[1, 3], width=2)])
        report = occupancy(plan, base, layers, nodes, 0, 2)
        self.assertEqual(report['homes'], {0: [0], 1: [0]})
        self.assertEqual(report['crowd_sources'], [dict(occupied=(2,), target=1,
                                                        source_leases=(0,), samples=[0])])
        self.assertEqual([(s['occupied'], len(s['retry_options'])) for s in report['support']],
                         [((2,), 2), ((3,), 0)])


if __name__ == '__main__':
    unittest.main()
