"""Analytic paired-background correction and runtime teacher background ablation.
No held-out images in weight construction. All candidate bank variants use identical
pose and appearance draws; only the background changes. Development choice frozen
before loading fresh_labels.json for inference.
"""
from analyze import *
import copy
HERE=pathlib.Path(__file__).resolve().parent
AT=pathlib.Path('/tmp/dq9clipatlas');LIT=pathlib.Path('/tmp/dq9lightingatlas');FRESH=pathlib.Path('/tmp/dq9diagnose')

def fg(a,b,rng,mode):
    state=copy.deepcopy(rng.bit_generator.state); black=paste(a,np.zeros_like(b),rng,mode);after=copy.deepcopy(rng.bit_generator.state);rng.bit_generator.state=state;white=paste(a,np.full_like(b,255),rng,mode);rng.bit_generator.state=after
    # Black/white renders share EXACT geometry/lighting. Rounding is <= 1 level.
    trans=np.clip((white.astype(np.float32)-black)/255,0,1);return black.astype(np.float32),trans
def composite(p,t,b):
    if b.shape[1:3]!=(24,24):b=np.stack([cv2.resize(a,(24,24),interpolation=cv2.INTER_AREA) for a in b]);return np.clip(np.rint(p+t*b),0,255).astype(np.uint8)
    return np.clip(np.rint(p+t*b),0,255).astype(np.uint8)

def paired_fit(wo):
    rng=np.random.default_rng(18224);_,_,rows=data.labels();bgs=data.training_backgrounds(rows,rng,256);meta=json.loads((AT/'meta.json').read_text());a0=[];a1=[];a2=[]
    for sid,c in meta['classes'].items():
        keys=c['clips'];ix=np.linspace(0,len(keys)-1,min(16,len(keys))).astype(int)
        for i in ix:
            a=np.load(AT/(keys[i]+'.npz'))['rgba'];b=bgs[rng.integers(len(bgs))];b2=bgs[rng.integers(len(bgs))];p,t=fg(a,b,rng,'unlit');a0.append(composite(p,t,b));a1.append(composite(p,t,b2));a2.append(paste(a,b2,rng,'unlit'))
    Z=[spatial(rgbtensor(a),wo) for a in (a0,a1,a2)];d=Z[0].shape[1];res={}
    for name,other in [('paired_exact',Z[1]),('paired_random',Z[2])]:
        P=(Z[0]+other)*.5;D=(Z[0]-other)/np.sqrt(2);m=P.mean(0);P-=m;S=P.T@P/len(P);N=D.T@D/len(D);N.flat[::d+1]+=.003;e,U=la.eigh(S,N,subset_by_index=[d-768,d-1],driver='gvx');e=np.maximum(e[::-1],0);W=(U[:,::-1]*np.sqrt(e/(e+.35))).astype(np.float32);w={**wo,'temporal':W,'bias':-m@W};g=Graph('DQ9PairedBackgroundMetric');graph_encode(g,'roi_frames',w,'embedding');g.save(HERE/(name+'.onnx'),[('roi_frames',['batch',9,24,24])],[('embedding',['batch',768])]);res[name]=w;print(name,len(P),'nuisance_trace',float(np.trace(N)),flush=True)
    return res

def layers(ids,bgs,seed=482):
    meta=json.loads((AT/'meta.json').read_text());ps=json.loads((LIT/'profiles.json').read_text())['profiles'];rng=np.random.default_rng(seed);all_p=[];all_t=[];all_b=[];counts=[]
    for sid in ids:
        count=0
        for k in meta['classes'][str(sid)]['clips']:
            a=np.load(AT/(k+'.npz'))['rgba'];z=np.load(LIT/(k+'.npz'))
            for j in range(2):
                b=bgs[int(rng.integers(len(bgs)))];p,t=fg(a,b,rng,'unlit');all_p.append(p);all_t.append(t);all_b.append(composite(p,t,b));count+=1
                f=ps[int(z['profiles'][j])]['fog'];density=min(128,f['density'][int(z['depth'][j])])/128 if f and f['enabled'] and f['mode']==0 else 0;l=z['rgba'][j];vis=l[l[:,:,:,3]>127,:3]
                if density<=.5 and len(vis) and np.std(vis,axis=0).mean()>=8:
                    p,t=fg(l,b,rng,'lit');all_p.append(p);all_t.append(t);all_b.append(composite(p,t,b));count+=1
        counts.append(count)
    v=np.arange(max(counts))[None,:]<np.array(counts)[:,None];return np.asarray(all_p),np.asarray(all_t),rgbtensor(all_b),v

def background(o):
    # Outer ring from actual screenshot. Never read target interior. Static last
    # image for grid; for temporal use the last box on the last frame, estimate
    # same local color across clip. This is a teacher generation parameter only.
    s,f=o['seq'],o['frame'];im=(cv2.imread(str(FRESH/str(s)/f'frame-{f:06}.ppm'))[192:,:,::-1] if s in (160000,190000) else es.image(s,f));x,y,w,h=o['box'];r=max(6,round(max(w,h)*.35));yy,xx=np.mgrid[max(0,y-r):min(192,y+h+r),max(0,x-r):min(256,x+w+r)];mask=(xx<x)|(xx>=x+w)|(yy<y)|(yy>=y+h);a=im[yy,xx][mask];return np.median(a,axis=0).astype(np.float32) if len(a) else np.array([80,100,80],np.float32)

def evaluate_items(items,models,banks,tag,selected=None):
    result={};rt=Runtime(SCALE/'match_vectors.onnx',2);encs={k:Runtime(p,2) for k,p in models.items()};t0=time.perf_counter()
    for name,ids in IDS.items():
        rr=[o for o in items if o['map']==name];
        if not rr:continue
        p,t,base,v=banks[name];q=rgbtensor([o['clip'] for o in rr]);orig=bank(ids,BGS,482);np.testing.assert_array_equal(orig[1],v);err=float(np.abs(orig[0][v]-base).max());print('teacher reconstruction max',name,err,flush=True)
        result[name]={}
        for key,enc in encs.items():
            qz=es.encode(enc,q);basez=es.teach(enc,orig[0],v);bb=es.match(rt,qz,basez,v,ids)['candidate_scores'];result[name][key+'_fixed']=summarize(bb,rr,ids)
            # Project premultiplied foreground and per-channel transmission
            # once. Affine projection allows exact composition in latent space.
            w=weights(models[key]);p0=rgbtensor(np.rint(p).astype(np.uint8));Z=latent(p0,w);# t in RGB, repeated for all pixels in each channel
            delta=[]
            for c in range(3):
                d=np.zeros_like(t);d[...,c]=t[...,c];a=d.transpose(0,1,4,2,3).reshape(-1,9,24,24).astype(np.float32);delta.append(latent(a,w)-latent(np.zeros_like(a[:1]),w))
            out=[]
            for i,o in enumerate(rr):
                b=background(o);zz=Z+sum(d*(b[c]/255) for c,d in enumerate(delta));ss,_,_=scores(qz[i:i+1],zz,v,ids);out+=summarize(ss,[o],ids)
            result[name][key+'_local']=out
            # Runtime verification of exact composite: quantization can create a small error.
            a=np.clip((p+t*background(rr[0])),0,255).astype(np.float32)/255;ax=a.transpose(0,1,4,2,3).reshape(-1,9,24,24);za=es.encode(enc,ax);zb=unit(Z+sum(d*(background(rr[0])[c]/255) for c,d in enumerate(delta)));np.testing.assert_allclose(za,zb,atol=2e-4)
        print(tag,name,{k:(sum(a['pred']==a['truth'] for a in b),len(b)) for k,b in result[name].items()},flush=True)
    for e in encs.values():e.close()
    rt.close();return result

def main():
    global BGS
    cv2.setNumThreads(1);wo=weights(OLD);paired_fit(wo);_,_,rows=data.labels();BGS=data.training_backgrounds(rows,np.random.default_rng(482),128);banks={k:layers(ids,BGS) for k,ids in IDS.items() if k!='ruins'}
    g,t=es.getlabels();items=es.oracle(g,t);items=[{**o,'map':es.scene(o['seq'],o['frame'])} for o in items];models={'prior':OLD,'new3072':SCALE/'encoder_3072.onnx','paired_exact':HERE/'paired_exact.onnx','paired_random':HERE/'paired_random.onnx'}
    dev=evaluate_items(items,models,banks,'development');keys=list(next(iter(dev.values())));select=max(keys,key=lambda k:(sum(o['pred']==o['truth'] for v in dev.values() for o in v[k] if o['seq'] in (78000,195000)),-keys.index(k)))
    # Record choice BEFORE fresh data is loaded/evaluated.
    (HERE/'selection.json').write_text(json.dumps({'selected':select,'selection':'78000+195000 only','development':dev},indent=2),encoding='utf-8');print('selected',select,flush=True)
    fresh=[]
    for row in json.loads((HERE/'fresh_labels.json').read_text()):
        s,f=row['seq'],row['frame'];im=cv2.imread(str(FRESH/str(s)/f'frame-{f:06}.ppm'))[192:,:,::-1].copy()
        for o in row['objects']:fresh.append(dict(seq=s,frame=f,truth=o[0],box=o[1:],type='grid',map=row['mode'],clip=np.repeat(data.roi(im,o[1:])[None],3,axis=0)))
    # Only fixed baselines and preselected correction reported as confirmatory;
    # other frozen variants also recorded to diagnose (not select on test).
    new=evaluate_items(fresh,models,banks,'fresh');(HERE/'correction.json').write_text(json.dumps({'selected':select,'development':dev,'fresh':new,'weights_from':'ROM only','new_frames_after':{'160000':160600,'190000':190600}},indent=2),encoding='utf-8')
if __name__=='__main__':main()