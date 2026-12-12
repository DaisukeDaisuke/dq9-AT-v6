"""Evaluate dynamic teachers, not baked prototypes. Real labels only for scoring."""
import sys,json,time,pathlib,os
import numpy as np,cv2
from ort_native import Runtime
HERE=pathlib.Path(__file__).resolve().parent
SRC=pathlib.Path(os.environ.get('DQ9_PRIOR','/mnt/data/dq9_lighting_nn'))
sys.path.append(str(SRC))
import data,evaluate as ev
from compare_lighting import paste

def candidates(enc,table_ids):
    return sorted({int(row['monsterId']) for k in table_ids for row in enc['main'][str(k)]['data'] if not row['trapMonster'] and float(row['percent'])>0 and int(row['end'])>=int(row['start'])})

def rgbtensor(clips):
    a=np.asarray(clips)
    return a.transpose(0,1,4,2,3).reshape(-1,9,24,24).astype(np.float32)/255

def bank(ids,backgrounds,seed=482):
    old=pathlib.Path('/tmp/dq9clipatlas');lit=pathlib.Path('/tmp/dq9lightingatlas');meta=json.loads((old/'meta.json').read_text());ps=json.loads((lit/'profiles.json').read_text())['profiles'];rng=np.random.default_rng(seed);allclips=[]
    for sid in ids:
        clips=[]
        for key in meta['classes'][str(sid)]['clips']:
            a=np.load(old/(key+'.npz'))['rgba'];z=np.load(lit/(key+'.npz'))
            for j in range(2):
                b=backgrounds[int(rng.integers(len(backgrounds)))];clips.append(paste(a,b,rng,'unlit'))
                f=ps[int(z['profiles'][j])]['fog'];g=min(128,f['density'][int(z['depth'][j])])/128 if f and f['enabled'] and f['mode']==0 else 0
                l=z['rgba'][j];vis=l[l[:,:,:,3]>127,:3]
                if g<=.5 and len(vis) and np.std(vis,axis=0).mean()>=8:clips.append(paste(l,b,rng,'lit'))
        allclips.append(rgbtensor(clips))
    v=max(map(len,allclips));x=np.zeros((len(ids),v,9,24,24),np.float32);valid=np.zeros((len(ids),v),bool)
    for k,a in enumerate(allclips):x[k,:len(a)]=a;valid[k,:len(a)]=True
    return x,valid

def main():
    cv2.setNumThreads(1);grid,detail,rows=data.labels();ids=np.array([1,23,32,56,57,63],np.int64) # union of enc.json 12,14,15
    held=ev.oracle([r for r in grid if r['seq']==98800],rows)
    temporal=[o for o in ev.oracle([dict(r,objects=[v[1:] for v in r['objects']]) for r in detail if r['seq']==98800],rows) if o['temporal']]
    bg=data.training_backgrounds(rows,np.random.default_rng(482),128)
    t=time.perf_counter();x,v=bank(ids,bg);prep=time.perf_counter()-t
    enc=Runtime(HERE/'encoder.onnx',threads=2);match=Runtime(HERE/'match.onnx',threads=2)
    def run(q,x,v,ids):return match.run({'query_embedding':q,'teacher_frames':x,'teacher_valid':v,'candidate_ids':ids},['candidate_scores','species_id','best_score'])
    result={'runtime':enc.version,'candidate_ids':ids.tolist(),'teacher_counts':v.sum(1).tolist(),'teacher_prep_s':prep,'groups':{}}
    for name,items in [('heldout',held),('temporal',temporal),('static', [dict(o,clip=np.repeat(o['clip'][-1:],3,axis=0)) for o in temporal])]:
        q=enc.run({'roi_frames':rgbtensor([o['clip'] for o in items])},['embedding'])['embedding'];t=time.perf_counter();y=run(q,x,v,ids);sec=time.perf_counter()-t
        # Direct raw-image teacher input and separately encoded embeddings must agree.
        e=enc.run({'roi_frames':x.reshape(-1,9,24,24)},['embedding'])['embedding'];s=(q@e.T).reshape(len(q),*v.shape);s=np.where(v,s,-2).max(2);np.testing.assert_allclose(s,y['candidate_scores'],atol=2e-5)
        order=np.array([5,2,0,4,1,3]);yy=run(q,x[order],v[order],ids[order]);np.testing.assert_array_equal(yy['species_id'],y['species_id']);np.testing.assert_allclose(yy['candidate_scores'],y['candidate_scores'][:,order],atol=2e-5)
        r=run(q,x[:1,:1],v[:1,:1],ids[:1]);assert np.all(r['species_id']==ids[0]);truth=np.array([o['species'] for o in items]);a=np.sort(y['candidate_scores'],axis=1)
        result['groups'][name]={'n':len(truth),'correct':int((truth==y['species_id']).sum()),'batch_match_ms':sec*1000,'rows':[{'frame':o['frame'],'truth':int(o['species']),'pred':int(y['species_id'][i]),'score':float(a[i,-1]),'margin':float(a[i,-1]-a[i,-2]),'scores':y['candidate_scores'][i].tolist()} for i,o in enumerate(items)]}
        print(name,result['groups'][name]['correct'],len(truth),sec,flush=True)
    # Per-query measured with a live raw teacher batch. No cached teacher features.
    q=enc.run({'roi_frames':rgbtensor([held[0]['clip']])},['embedding'])['embedding'];times=[]
    for _ in range(3):t=time.perf_counter();run(q,x,v,ids);times.append((time.perf_counter()-t)*1000)
    result['one_query_match_ms_median']=float(np.median(times));result['checks']=['runtime teacher images','candidate permutation','one candidate / one view','separate encoder cosine equivalence'];(HERE/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result['one_query_match_ms_median'],flush=True)
    enc.close();match.close()
if __name__=='__main__':main()