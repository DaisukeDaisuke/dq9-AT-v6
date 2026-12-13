"""Compare the sampled birth relation with a position/order-free control.
Run as python3 -m validation.audit_birth_support PLAN RESULT.
"""
import argparse
import json
from pathlib import Path

from rta_birth_relation import compile_events, slide


def audit(plan, result):
    layers = plan['layers']
    n = len(plan['tracks'])
    # slide projects node away when it ORs guard masks for each track.
    def pairs(c):
        return {(t, g) for t, _, g in c['options']}
    pool = set()
    for layer in layers:
        for c in layer:
            pool.update(pairs(c))
    # Upper control: every observed track can take any of its guards, in
    # arbitrary order. No node, sample, deadline or inter-cell constraints.
    cell = dict(options=[(t, -1, g) for t, g in sorted(pool)], successors=[],
                before=list(range(1 << n)))
    control = dict(plan, format='rta-birth-relaxation-v1', layers=[[cell]], first=[0] * n)
    args = [result[k] for k in ('seed', 'lo', 'hi', 'current_cap', 'extra_budget')]
    pooled = slide(control, *args)
    # Entry-only cannot distinguish models with one birth per sample.
    # Instead sever pose links while retaining sample-specific options and
    # enforcing the same per-track occupancy policy on the new histories.
    if plan['format'] == 'rta-birth-events-v1':
        flat = []
        for i, layer in enumerate(layers):
            opts = sorted({tuple(o) for c in layer for o in c['options']})
            flat.append([dict(options=opts, before=range(1 << n),
                              successors=[0] if i+1 < len(layers) else [])])
        base = dict(plan, format='rta-birth-relaxation-v1', layers=flat)
        paired = compile_events(base, plan['node_policy'])
        name = 'cut_pose_links'
    else:
        paired = dict(plan, layers=[layers[0]] + [
            [dict(c, options=[]) for c in layer] for layer in layers[1:]])
        name = 'entry_only'
    paired_result = slide(paired, *args)
    def compare(other):
        def masks(r):
            return {c['Y']: int(c['Z_mask_hex'], 16) for c in r['cases']}
        a, b = masks(result), masks(other)
        if a.keys() != b.keys():
            raise ValueError('different Y domains')
        return dict(counts=[b[y].bit_count() for y in sorted(b)],
                    changed_ZY=sum((a[y] ^ b[y]).bit_count() for y in a),
                    changed_relaxed_Z=(int(result['relaxed_Z_mask_hex'], 16) ^
                                       int(other['relaxed_Z_mask_hex'], 16)).bit_count())
    prefix = 0
    for layer in layers:
        if not layer or not all(pairs(c) == pool for c in layer):
            break
        prefix += 1
    report = dict(tracks=n, track_guard_pairs=len(pool), pooled=compare(pooled), certified=False)
    report[name] = compare(paired_result)
    if name == 'entry_only':
        report['full_pool_prefix'] = prefix
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan', type=Path)
    p.add_argument('result', type=Path)
    a = p.parse_args()
    print(json.dumps(audit(json.loads(a.plan.read_text()), json.loads(a.result.read_text())), indent=2))
