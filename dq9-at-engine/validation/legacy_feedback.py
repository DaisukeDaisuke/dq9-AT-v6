"""RETIRED experiment, preserved for analysis of the failed approach only.
The cross-Z accumulation below is NOT retrospective inference from certified AT.
Do not import this from production or use its proposals to change player paths.
Scores are heuristic, not probabilities or proof of incompatibility.
"""
import csv,json
from collections import defaultdict

SPATIAL=('dx_q12','dz_q12')
NUISANCE=('zone','lag','height_q12','clock','phase','tod')
EPS=1e-9

def read_scores(file,meta):
    scores=defaultdict(dict)
    with file.open(encoding='utf-8') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['path'] not in meta:raise ValueError('unknown path')
            z=int(row['Z']);p=row['path']
            if z in scores[p]:raise ValueError('duplicate joint history')
            end=int(row['first_unsupported_frame']) or int(row['frame'])+1
            fs=tuple((int(t.split(':')[0]),float(t.split(':')[1])) for t in row['frame_scores'].split(',') if t)
            scores[p][z]=(end,fs)
    if set(scores)!=set(meta):raise ValueError('missing path score')
    return scores

def discrimination(scores,meta):
    groups=defaultdict(list)
    for p,m in meta.items():groups[tuple(m[k] for k in NUISANCE)].append(p)
    # Compare only the common prefix before any known unsupported transition.
    stats={p:dict(wins=0,losses=0,margin=0.0,max_score=None) for p in meta}
    informative=0
    for group in groups.values():
        zs=set(scores[group[0]])
        if any(set(scores[p])!=zs for p in group):raise ValueError('inconsistent Z domain')
        for z in zs:
            end=min(scores[p][z][0] for p in group)
            comparable=[(sum(s for f,s in scores[p][z][1] if f<end),p) for p in group]
            hi=max(v for v,p in comparable);lo=min(v for v,p in comparable)
            for v,p in comparable:
                s=stats[p];s['max_score']=v if s['max_score'] is None else max(v,s['max_score'])
            if hi-lo<=EPS:continue
            informative+=1
            for v,p in comparable:
                if hi-v<=EPS:stats[p]['wins']+=1;stats[p]['margin']+=hi-lo
                else:stats[p]['losses']+=1
    return stats,informative

def propose(scores,meta,step,budget):
    stats,informative=discrimination(scores,meta)
    ranked=sorted((p for p,s in stats.items() if s['wins']),key=lambda p:(-stats[p]['margin'],-stats[p]['wins'],p))
    keys=NUISANCE+SPATIAL;seen={tuple(m[k] for k in keys) for m in meta.values()};out=[]
    # A finite local proposal, not an assertion that the true position is in it.
    # Visit every tied winner deterministically subject to the explicit budget.
    for p in ranked:
        for dx,dz in ((-step,0),(step,0),(0,-step),(0,step)):
            m=dict(meta[p]);m['dx_q12']+=dx;m['dz_q12']+=dz
            k=tuple(m[k] for k in keys)
            if k in seen:continue
            seen.add(k);out.append(m)
            if len(out)>=budget:return out,stats,informative
    return out,stats,informative

def report(out,meta,scores,rounds):
    stats,informative=discrimination(scores,meta)
    # Preserve Z AND nuisance -> tied paths, rather than ranking incomparable prefixes.
    groups=defaultdict(list)
    for p,m in meta.items():groups[tuple(m[k] for k in NUISANCE)].append(p)
    with (out/'feedback_by_z.tsv').open('w',encoding='utf-8') as f:
        f.write('Z\t'+ '\t'.join(NUISANCE)+'\tcommon_prefix_exclusive_end\tbest_prefix_model_score\tbest_paths\tcompared_paths\n')
        for group,ps in sorted(groups.items()):
            for z in sorted(scores[ps[0]]):
                end=min(scores[p][z][0] for p in ps)
                rows=[(sum(s for t,s in scores[p][z][1] if t<end),p) for p in ps]
                best=max(v for v,p in rows)
                f.write(f'{z}\t'+ '\t'.join(map(str,group))+f'\t{end}\t{best:.17g}\t{",".join(sorted(p for v,p in rows if best-v<=EPS))}\t{len(rows)}\n')
    result=dict(certified=False,informative_same_Z_nuisance_cases=informative,rounds=rounds,path_stats=stats,
                reason='heuristic ranking only; same-Z comparisons; no certified spatial correction or hard pruning')
    (out/'feedback.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')