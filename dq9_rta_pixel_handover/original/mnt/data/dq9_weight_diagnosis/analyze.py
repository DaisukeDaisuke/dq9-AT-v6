"""Direct-weight ablations. The old/new inputs and teacher banks are identical.
Development: 78000 and 195000; 98800 retrospective. Fresh replay never selects weights.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
import sys,json,time,pathlib,cv2,numpy as np,scipy.linalg as la
HERE=pathlib.Path(__file__).resolve().parent
SCALE=pathlib.Path('/mnt/data/dq9_dynamic_scale');OLD=pathlib.Path('/mnt/data/dq9_dynamic_teacher/encoder.onnx')
sys.path.insert(0,str(SCALE));from evaluate_scale import *
from prior_build import weights,encode as graph_encode
from graph import Graph
from compare_lighting import paste
import evaluate_scale as es
HERE=pathlib.Path(__file__).resolve().parent

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def raw(x):return x.reshape(-1,5184)
def spatial(x,w):return (x.reshape(-1,3,1728)@w['spatial']+w['spatial_bias']).reshape(len(x),-1)
def latent(x,w):return spatial(x,w)@w['temporal']+w['bias']
def scores(q,z,v,ids):
    sim=(unit(q)@unit(z).T);cls=np.repeat(np.asarray(ids),v.shape[1])[v.ravel()];s=np.stack([sim[:,cls==i].max(1) for i in ids],1)
    return s,sim,cls
def summarize(s,rr,ids):
    out=[]
    for a,o in zip(s,rr):
        j=ids.index(o['truth']);c=np.argmax(np.where(np.arange(len(ids))==j,-np.inf,a));out.append(dict(seq=o['seq'],frame=o['frame'],type=o['type'],truth=o['truth'],pred=ids[int(a.argmax())],rival=ids[c],margin=float(a[j]-a[c]),scores=a.tolist(),box=o['box']))
    return out
def learn_metric(w):
    # Independent ROM-only fit, using 12 views per available species. No real labels.
    rng=np.random.default_rng(12576);_,_,rows=data.labels();bg=data.training_backgrounds(rows,rng,128);atlas=pathlib.Path('/tmp/dq9clipatlas');meta=json.loads((atlas/'meta.json').read_text());xs=[];yy=[]
    for sid,v in meta['classes'].items():
        keys=v['clips'];ix=np.linspace(0,len(keys)-1,min(12,len(keys))).astype(int)
        for i in ix:
            a=np.load(atlas/(keys[i]+'.npz'))['rgba']
            for j in range(2):xs.append(paste(a,bg[int(rng.integers(len(bg)))],rng,'unlit'));yy.append(int(sid))
    x=rgbtensor(xs);y=np.array(yy);z=unit(latent(x,w));cent=[];res=[]
    for k in np.unique(y):
        a=z[y==k];m=a.mean(0);cent.append(m);res.append(a-m)
    c=np.stack(cent);c-=c.mean(0);r=np.concatenate(res);B=c.T@c/len(c);N=r.T@r/len(r);d=len(B);ridge=float(np.trace(N)/d);N.flat[::d+1]+=ridge
    e,U=la.eigh(B,N);e=np.maximum(e,0);M=(U*(e/(e+.3)))@U.T;M*=d/np.trace(M)
    # Retain original metric as a floor; discriminative directions augment it.
    e,U=la.eigh(.5*np.eye(d,dtype=np.float32)+.5*M);T=(U*np.sqrt(np.maximum(e,0)))@U.T
    return T.astype(np.float32),dict(samples=len(y),classes=len(cent),ridge=ridge,gradient_updates=0)

def main():
    cv2.setNumThreads(1);t0=time.perf_counter();g,t=es.getlabels();items=es.oracle(g,t);_,_,rows=data.labels();bg=data.training_backgrounds(rows,np.random.default_rng(482),128)
    wo=weights(OLD);wn=weights(SCALE/'encoder_3072.onnx');w768=weights(SCALE/'encoder_768.onnx');
    print('prefix max difference',np.max(np.abs(wn['temporal'][:,:768]-w768['temporal'])),flush=True)
    T,fit=learn_metric(wo);wfix={**wo,'temporal':wo['temporal']@T,'bias':wo['bias']@T};print('metric fit',fit,time.perf_counter()-t0,flush=True)
    gg=Graph('DQ9DirectClassSeparationMetric');graph_encode(gg,'roi_frames',wfix,'embedding');gg.save(HERE/'metric_encoder.onnx',[('roi_frames',['batch',9,24,24])],[('embedding',['batch',768])])
    # Secondary fixed correction: retain old projection; attenuate last 2304 modes
    # of nested new projection, which the stage analysis identifies as added modes.
    wtail={**wn,'temporal':wn['temporal']*np.r_[np.ones(768),np.full(2304,.25)].astype(np.float32),'bias':wn['bias']*np.r_[np.ones(768),np.full(2304,.25)].astype(np.float32)}
    gg=Graph('DQ9TailAttenuatedProjection');graph_encode(gg,'roi_frames',wtail,'embedding');gg.save(HERE/'tail_encoder.onnx',[('roi_frames',['batch',9,24,24])],[('embedding',['batch',3072])])
    models={'prior768':wo,'new768':w768,'new3072':wn,'metric768':wfix,'tail3072':wtail};result={};all_diag=[];banks={}
    for name,ids in IDS.items():
        rr=[o for o in items if scene(o['seq'],o['frame'])==name]
        if not rr:continue
        x,v=bank(ids,bg,482);q=rgbtensor([o['clip'] for o in rr]);z=x[v];banks[name]=(x,v)
        np.savez_compressed(HERE/f'bank-{name}.npz',x=(z*255+.5).astype(np.uint8),valid=v,ids=ids)
        res={};result[name]=res;stages={};pre={}
        for label,w in models.items():
            zz=latent(z,w);qq=latent(q,w);s,sim,cls=scores(qq,zz,v,ids);res[label]=summarize(s,rr,ids)
            if label in ('prior768','new3072'):
                pre[label]=(qq,zz,sim,cls)
                for st,fn in [('spatial',lambda x:spatial(x,w)),('final',lambda x:latent(x,w))]:
                    a,_,_=scores(fn(q),fn(z),v,ids);stages[label+'_'+st]=summarize(a,rr,ids)
        a,_,_=scores(raw(q),raw(z),v,ids);stages['raw']=summarize(a,rr,ids)
        # Centering is a distinct operation. Mean subtraction before spatial PCA.
        for label,w in [('prior768',wo),('new3072',wn)]:
            mu=-w['spatial']@w['spatial_bias'];a,_,_=scores(raw(q.reshape(-1,3,1728)-mu),raw(z.reshape(-1,3,1728)-mu),v,ids);stages[label+'_centered_pixels']=summarize(a,rr,ids)
        # Fixed winners in full new metric: exact per-block contributions to the
        # full cosine margin, using FULL normalization (sum equals final margin).
        qq,zz,sim,cls=pre['new3072'];qnorm=unit(qq);znorm=unit(zz)
        for i,o in enumerate(rr):
            pos=np.where(cls==o['truth'])[0];neg=np.where(cls!=o['truth'])[0];p=pos[sim[i,pos].argmax()];n=neg[sim[i,neg].argmax()];delta=qnorm[i]*(znorm[p]-znorm[n]);a=[float(delta[j:j+768].sum()) for j in range(0,3072,768)]
            all_diag.append(dict(seq=o['seq'],frame=o['frame'],type=o['type'],truth=o['truth'],rival=int(cls[n]),positive_teacher=int(p),negative_teacher=int(n),block_margin=a,full_margin=float(sim[i,p]-sim[i,n]),query_energy=[float(np.sum(qnorm[i,j:j+768]**2)) for j in range(0,3072,768)],stage={k:b[i] for k,b in stages.items()}))
        print(name,{k:(sum(a['pred']==a['truth'] for a in v),len(v)) for k,v in res.items()},flush=True)
        # Contact sheet for actual errors and teacher winners (old/new matched on same bank).
        panels=[]
        for i,o in enumerate(rr):
            if all(res[k][i]['pred']==o['truth'] for k in ('prior768','new3072')):continue
            qq,zz,sim,cls=pre['new3072'];p=np.where(cls==o['truth'])[0];n=np.where(cls!=o['truth'])[0];p=p[sim[i,p].argmax()];n=n[sim[i,n].argmax()];a=np.full((112,420,3),235,np.uint8)
            for j,(im,txt) in enumerate([(q[i,6:9],f"real {o['truth']}"),(z[p,6:9],f'true {cls[p]}'),(z[n,6:9],f'rival {cls[n]}')]):
                a[20:92,j*100:j*100+72]=cv2.resize((im.transpose(1,2,0)[:,:,::-1]*255).astype(np.uint8),(72,72),interpolation=cv2.INTER_NEAREST);cv2.putText(a,txt,(j*100,15),0,.36,(0,0,0),1)
            cv2.putText(a,str(o['frame']),(305,20),0,.4,(0,0,0),1);cv2.putText(a,f"old {res['prior768'][i]['pred']}",(305,40),0,.4,(0,0,0),1);cv2.putText(a,f"new {res['new3072'][i]['pred']}",(305,60),0,.4,(0,0,0),1);cv2.putText(a,f"fix {res['metric768'][i]['pred']}",(305,80),0,.4,(0,0,0),1);panels.append(a)
        if panels:cv2.imwrite(str(HERE/f'errors-{name}.jpg'),np.vstack(panels))
    flat={k:[o for a in result.values() for o in a[k]] for k in models};summary={k:{str(seq):{typ:[sum(o['truth']==o['pred'] for o in a if o['seq']==seq and o['type']==typ),sum(o['seq']==seq and o['type']==typ for o in a)] for typ in ('grid','temporal')} for seq in (78000,98800,195000)} for k,a in flat.items()}
    # Only 78000+195000 development may select variant. Tie favors prior, then smaller.
    select=max(models,key=lambda k:(sum(o['pred']==o['truth'] for o in flat[k] if o['seq'] in (78000,195000)), -list(models).index(k)))
    out={'fit':fit,'summary':summary,'selected_on_development':select,'rows':result,'stage_diagnostics':all_diag,'seconds':time.perf_counter()-t0};(HERE/'analysis.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(summary,select,flush=True)

if __name__=='__main__':main()