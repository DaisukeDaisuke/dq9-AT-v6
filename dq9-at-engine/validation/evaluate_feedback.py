"""Offline only: assess the retired experiment using its historical report.
Current run.py intentionally does not produce feedback_by_z.tsv.
True Z is used ONLY for diagnostic conditioning, never by the engine.
"""
import argparse,csv,json,pathlib
import numpy as np

def evaluate(run,truth):
    run,truth=map(pathlib.Path,(run,truth))
    p=json.loads((run/'player.json').read_text(encoding='utf-8'))
    s=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    z=json.loads((truth/'start.json').read_text(encoding='utf-8'))['atDraws']
    ref=[json.loads(l) for l in (truth/'positions.jsonl').read_text(encoding='utf-8').splitlines()][:len(p['positions'])]
    t=np.array([r['actors']['playerRaw'] for r in ref],dtype=np.uint32).view(np.int32)[:,[0,2]].astype(np.int64)
    valid=np.array([r['observed_span'] for r in p['positions']]);i=np.arange(len(t));out={}
    for name,m in s['path_parameters'].items():
        j=i+m['lag'];mask=(j>=0)&(j<len(valid));mask[mask]&=valid[j[mask]]
        a=np.loadtxt(run/(name+'.tsv'),usecols=(4,6),dtype=np.int64,ndmin=2)[:len(t)]
        out[name]=float(np.sqrt(np.mean(np.sum(((a[mask]-t[mask])/4096)**2,axis=1)))) if mask.any() else None
    rows=[]
    with (run/'feedback_by_z.tsv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if int(r['Z'])!=z:continue
            best=r['best_paths'].split(',');m=s['path_parameters'][best[0]]
            keys=('zone','lag','height_q12','clock','phase','tod')
            all_paths=[k for k,v in s['path_parameters'].items() if all(v[q]==m[q] for q in keys)]
            values=[out[k] for k in best if out[k] is not None];all_values=[out[k] for k in all_paths if out[k] is not None]
            rows.append(dict(nuisance={k:m[k] for k in keys},prefix_exclusive_end=int(r['common_prefix_exclusive_end']),best_paths=best,best_scoring_rmse_range=[min(values),max(values)] if values else None,all_paths_best_rmse=min(all_values) if all_values else None,closest_paths=[k for k in all_paths if all_values and out[k]==min(all_values)]))
    return dict(oracle_conditioning_for_evaluation_only=True,truth_Z=z,path_rmse=out,conditional=rows,certified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('truth');a=p.parse_args();print(json.dumps(evaluate(a.run,a.truth),ensure_ascii=False,indent=2))