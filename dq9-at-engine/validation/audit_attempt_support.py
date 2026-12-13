"""Ablate individual ROM event families on exactly the same saved DAG."""
import argparse
import json
from pathlib import Path

from attempt_slide import slide


def suppress(plan, exclude):
    """Delete events, never their draw costs. An empty edge list is dead."""
    blocked = {i for i, e in enumerate(plan['events']) if exclude(e)}
    layers = []
    for layer in plan['layers']:
        states = []
        for state in layer:
            edges = [(move, tuple(k for k in failures if k not in blocked), birth, succ)
                     for move, failures, birth, succ in state['edges']
                     if move not in blocked and birth not in blocked]
            states.append(dict(state, edges=edges))
        layers.append(states)
    return dict(plan, layers=layers)


def audit(plan, seed, ys, z=None, cap=3000):
    controls = {
        'all': None,
        'no_failed_attempts': lambda e: e['kind'] not in ('normal_move','birth'),
        'no_group_delay': lambda e: e['kind'] == 'group_delay',
        'no_crowd_failure': lambda e: e['kind'] == 'crowd_possible',
        'no_fallback_birth': lambda e: e['kind'] == 'birth' and e['choices'],
    }
    report = {}
    for name, exclude in controls.items():
        view = plan if exclude is None else suppress(plan, exclude)
        result = slide(view, seed, 0, cap, cap, max(ys))
        masks = {c['Y']: int(c['Z_mask_hex'],16) for c in result['cases']}
        if exclude is None:
            reference = masks
        elif any(bits & ~reference[y] for y,bits in masks.items()):
            raise AssertionError('deleting a ROM transition introduced new support')
        item = dict(counts=[masks.get(y,0).bit_count() for y in ys],
                    bounded_Z=result['bounded_Z_count'], bounded_A=result['bounded_A_count'])
        if z is not None:
            item['retained'] = [bool((masks.get(y,0) >> z) & 1) for y in ys]
        report[name] = item
    return dict(certified=False, Y=ys, controls=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--seed',type=lambda s: int(s,0),required=True)
    parser.add_argument('--y',type=int,nargs='+',required=True)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.plan.read_text()),args.seed,args.y)))
