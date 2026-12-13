"""Conditional sample-distance experiment on an existing seed-free ROM plan."""
import argparse
import json
from pathlib import Path

from attempt_slide import birth_support, slide
from validation.audit_attempt_support import suppress
from rom_attempts import FORMAT, NONE


def restrict_gap(plan, gap, *, first=0, budget=2000000):
    """Require i >= first, then i >= last_birth + gap for spawn attempts.

    A normal move is not a spawn attempt. The zero-retry alternative on
    a no-birth edge remains legal while blocked. No entry age is inferred.
    """
    if plan['format'] != FORMAT or type(gap) is not int or gap < 1 or type(first) is not int or first < 0:
        raise ValueError('need a ROM plan, positive sample gap and nonnegative first sample')
    layers = plan['layers']
    frontier = {(k, first) for k in range(len(layers[0]))}
    reachable, total = [], 0
    for layer in layers:
        total += len(frontier)
        if total > budget:
            raise ValueError('gap state budget exceeded')
        reachable.append(frontier)
        following = set()
        for k, blocked in frontier:
            for _, _, birth, succ in layer[k]['edges']:
                if blocked and birth != NONE:
                    continue
                left = gap-1 if birth != NONE else max(0, blocked-1)
                following.update((j, left) for j in succ)
        frontier = following

    # Do not turn an emptied successor list into a terminal edge.
    result, children = [None]*len(layers), {}
    for i in reversed(range(len(layers))):
        current, states = {}, []
        for k, blocked in sorted(reachable.pop()):
            state, edges = layers[i][k], []
            for move, failures, birth, succ in state['edges']:
                if blocked and birth != NONE:
                    continue
                left = gap-1 if birth != NONE else max(0, blocked-1)
                targets = [children[j, left] for j in succ if (j, left) in children]
                if not targets and i+1 < len(layers):
                    continue
                edges.append((move, () if blocked else failures, birth, targets))
            if edges:
                current[k, blocked] = len(states)
                states.append(dict(state, edges=edges, blocked=blocked))
        result[i], children = states, current
    return dict(plan, layers=result, reachable_states=total, min_attempt_gap=gap,
                first_attempt_sample=first, certified=False)


def summary(result, y, z=None):
    cases = result['cases']
    row = next((c for c in cases if c['Y'] == y), None)
    report = dict(Z_count=result['bounded_Z_count'], A_count=result['bounded_A_count'],
                  Y=y, Z_at_Y=row['count'] if row else 0)
    if z is not None:
        ys = [c['Y'] for c in cases if int(c['Z_mask_hex'], 16) & (1 << z)]
        report.update(Z=z, retained=y in ys, Y_at_Z=ys)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan', type=Path)
    p.add_argument('--seed', type=lambda s: int(s, 0), required=True)
    p.add_argument('--gap', type=int, nargs='+', required=True)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--max-y', type=int, default=80)
    p.add_argument('--y', type=int, default=78)
    p.add_argument('--z', type=int)
    p.add_argument('--without-delay-node', nargs='+', type=int, default=[])
    args = p.parse_args()
    if args.z is not None and not 0 <= args.z <= 3000:
        p.error('Z must be in 0..3000')
    if not 0 <= args.y <= args.max_y:
        p.error('Y must be within the search budget')
    plan = json.loads(args.plan.read_text())
    for gap in args.gap:
        view = restrict_gap(plan, gap, first=args.first)
        omit = args.without_delay_node
        if omit:
            view = suppress(view, lambda e: e['kind'] == 'group_delay' and e['node_index'] in omit)
        result = slide(view, args.seed, max_y=args.max_y)
        report = summary(result, args.y, args.z)
        if args.z is not None:
            cuts = birth_support(view, args.seed, args.z, args.max_y)
            assert report['Y_at_Z'] == cuts['Y_at_Z']
            report.update(cuts)
        print(json.dumps(dict(certified=False, gap=gap, first=args.first,
                              without_delay_node=omit, **report)), flush=True)
        del view
