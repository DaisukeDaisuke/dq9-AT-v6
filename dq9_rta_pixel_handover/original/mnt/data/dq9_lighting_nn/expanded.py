"""Double the original paired sample count. Compare same-sized control.
Reject very dense fog (>1/2) and near-uniform lit render as class-positive
augmentation; substitute ordinary render instead. Thresholds selected from
teacher visibility, not real-label optimization. Exploratory follow-up.
"""
from compare_lighting import *

def main():
    cv2.setNumThreads(1);meta=json.loads((LIT/'meta.json').read_text());old=json.loads((OLD/'meta.json').read_text());ps=json.loads((LIT/'profiles.json').read_text())['profiles'];grid,detail,rows=data.labels();fresh=json.loads((OUT/'new_labels.json').read_text());rng=np.random.default_rng(1515);bg=data.training_backgrounds(rows,rng,1600);keys=[];ids=[]
    for sid,v in meta['classes'].items():
        if sid not in old['classes']:continue
        for key in v['clips']:
            if (OLD/(key+'.npz')).exists():keys.append(key);ids.append(int(sid))
    n=len(keys);ids=np.array(ids);classes=np.unique(ids);seeds=rng.integers(0,2**32,(n,2));bgi=rng.integers(0,len(bg),(n,2));seeds2=rng.integers(0,2**32,(n,2));bgi2=rng.integers(0,len(bg),(n,2));held=ev.oracle([r for r in grid if r['seq']==98800],rows);new=ev.oracle([r for r in fresh if r['seq'] in (160000,200000)],rows);real=held+new
    temporal=[o for o in ev.oracle([dict(r,objects=[v[1:] for v in r['objects']]) for r in detail if r['seq']==98800],rows) if o['temporal']];static=[dict(o,clip=np.repeat(o['clip'][-1:],3,axis=0)) for o in temporal];negative=[r for r in fresh if r['seq'] in (125000,140000)];test=[];rng=np.random.default_rng(91832)
    for sid in classes:
        for j in range(2):
            p=LIT/f'test-{sid}-{j}.npz'
            if not p.exists():continue
            a=np.load(p)['rgba'];r=negative[int(rng.integers(len(negative)))];b=data.region(data.clip(r['seq'],r['frame']),int(rng.integers(16,240)),int(rng.integers(16,176)),32,32);test.append(dict(species=int(sid),clip=paste(a,b,rng,'lit'),temporal=True))
    result={}
    for mode in ('expanded_control','expanded_visible_lighting'):
        X=np.empty((2*n,2,3,1728),np.float32);start=time.perf_counter();lit_count=0
        for i,key in enumerate(keys):
            a=np.load(OLD/(key+'.npz'))['rgba'];z=np.load(LIT/(key+'.npz'));l=z['rgba']
            for j in range(2):
                p=paste(a,bg[bgi[i,j]],np.random.default_rng(seeds[i,j]),'unlit');X[2*i,j]=p.transpose(0,3,1,2).reshape(3,1728)/255.
                f=ps[int(z['profiles'][j])]['fog'];g=min(128,f['density'][int(z['depth'][j])])/128 if f and f['enabled'] and f['mode']==0 else 0
                vis=l[j][l[j,:,:,:,3]>127,:3];valid=g<=.5 and np.std(vis,axis=0).mean()>=8
                use=mode!='expanded_control' and valid;lit_count+=int(use)
                p=paste(l[j] if use else a,bg[bgi2[i,j]],np.random.default_rng(seeds2[i,j]),'lit' if use else 'unlit');X[2*i+1,j]=p.transpose(0,3,1,2).reshape(3,1728)/255.
        prep=time.perf_counter()-start;params=fit(X,np.repeat(ids,2));del X;p=OUT/f'{mode}.onnx';b=export(params,p);b.update(prep_seconds=prep,solve_seconds=params[-1],samples=n*4,actual_lit_samples=lit_count);del params;print(mode,b,flush=True)
        rt=Runtime(p,threads=2);m={'build':b};result[mode]=m
        for name,items in [('real98800',held),('real_new',new),('real_all',real),('real_temporal',temporal),('real_last_only',static),('novel_pose_lighting',test)]:
            m[name]=ev.class_report(rt,items,classes);print(mode,name,m[name].get('top1'),m[name].get('n'),m[name].get('top5'),flush=True)
        rt.close();(OUT/'expanded_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()