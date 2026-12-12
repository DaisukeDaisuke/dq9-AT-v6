"""Post-inference identification audit; NEVER imported by the solver.

Compare a complete candidate table against an independently captured truth
directory. Optional evidence/trace are diagnostic outputs, not truth inputs
to production. A tie at rank one is not identification.
"""
import argparse
import collections
import csv
import json
from pathlib import Path


def audit(candidates, truth, evidence=None, trace=None):
    truth = Path(truth)
    start = json.loads((truth / 'start.json').read_text(encoding='utf-8'))
    rows = [json.loads(l) for l in (truth / 'positions.jsonl').read_text(encoding='utf-8').splitlines()]
    z0 = start['atDraws']
    y = [r['atDraws'] - z0 for r in rows]
    a0 = z0 + y[-1]
    zb, ab = {}, {}
    hist, status = collections.Counter(), collections.Counter()
    matches = n = 0
    path_ids = set()
    with Path(candidates).open(encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            n += 1
            z, a, s = int(r['Z']), int(r['A_model']), float(r['score'])
            if int(r['frame']) != len(rows):
                raise ValueError('candidate/truth window mismatch')
            path_ids.add(r['path'])
            zb[z] = max(zb.get(z, float('-inf')), s)
            ab[a] = max(ab.get(a, float('-inf')), s)
            status[r['status']] += 1
            if z == z0:
                hist[int(r['Y_model'])] += 1
                matches += a == a0
    if not n or n != len(path_ids) * len(zb):
        raise ValueError('incomplete rectangular search')

    def ranks(d, v):
        best = max(d.values())
        return dict(count=len(d), top_count=sum(s == best for s in d.values()),
                    truth_present=v in d,
                    truth_rank=1 + sum(s > d[v] for s in d.values()) if v in d else None,
                    truth_in_top=d.get(v) == best)

    out = dict(frames=len(rows), Z=z0, Y=y[-1], A=a0, joint=n, paths=len(path_ids),
               status=dict(status), Z_stats=ranks(zb, z0), A_model_stats=ranks(ab, a0),
               truth_Z_Y_histogram=dict(hist), truth_Z_A_matches=matches,
               certified=False)
    if evidence is not None:
        per_frame = collections.defaultdict(set)
        for line in Path(evidence).read_text(encoding='utf-8').splitlines():
            if line.strip():
                f, sp, *_ = line.split()
                per_frame[int(f)].add(int(sp))
        out['evidence_species_per_frame'] = {f: sorted(s) for f, s in sorted(per_frame.items())}
    if trace is not None:
        by_path = collections.defaultdict(list)
        with Path(trace).open(encoding='utf-8') as f:
            for r in csv.DictReader(f, delimiter='\t'):
                if int(r['Z']) != z0:
                    raise ValueError('trace is a post-hoc true-Z diagnostic')
                by_path[r['path']].append(r)
        out['trace'] = {}
        for p, rs in by_path.items():
            if [int(r['frame']) for r in rs] != list(range(1, len(y)+1)):
                raise ValueError('trace/truth window mismatch')
            d = next((i+1 for i, r in enumerate(rs) if int(r['Y_model']) != y[i]), None)
            u = next((i+1 for i, r in enumerate(rs) if r['status'] == 'unsupported'), None)
            out['trace'][p] = dict(first_Y_difference=d, first_unsupported=u,
                                   final_Y=int(rs[-1]['Y_model']))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidates')
    p.add_argument('truth')
    p.add_argument('--evidence')
    p.add_argument('--trace')
    a = p.parse_args()
    print(json.dumps(audit(a.candidates, a.truth, a.evidence, a.trace), ensure_ascii=False, indent=2))