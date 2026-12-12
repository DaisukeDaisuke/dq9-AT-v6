"""ROM and ordered screenshots only; offline CPU smoother, no truth/DSM input."""
import argparse, json, math, pathlib
from functools import lru_cache
import numpy as np
from PIL import Image
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.sparse import diags, vstack, csr_matrix
from rom_assets import Assets
from vision import MapAdapter, arrow
from movement import Motion, State, bounds, export_position, TAU, VMAX

def observations(assets, adapter, frames):
    adapter.last=None;prev=None;out=[]
    for a in frames:
        assert a.shape==(384,256,3)
        bottom=a[192:];count=0 if prev is None else int(np.count_nonzero(np.any(bottom!=prev,axis=2)))
        out.append(dict(map=adapter.observe(a[:192]),arrow=arrow(bottom,assets.arrow_palette),changed=bool(count),changed_pixels=count));prev=bottom
    return out

def visual_ticks(obs):
    # Display interval, inferred from screenshots. A 2-frame/3-frame render
    # cadence suggests 2/3 ticks; not a proof of hidden game update count.
    last=None;out=[]
    for i,o in enumerate(obs):
        if o['changed_pixels']>500:
            out.append(2 if last is None else min(3,max(1,i-last)));last=i
        else:out.append(0)
    if out:out[0]=0
    return out

def displacement(obs,motion,angle_bias=0.,initial_speed=0,angle_input=None,tick_override=None,initial_yaw=None):
    """Free-motion prior. Two ticks per fresh large scene change is a hypothesis."""
    angles=[None if o['arrow'] is None else o['arrow']['angle'] for o in obs] if angle_input is None else angle_input
    first=next((a for a in angles if a is not None),0.);s=State(0,0,round((first+angle_bias)*4096)%TAU if initial_yaw is None else initial_yaw%TAU,initial_speed);out=[]
    schedule=visual_ticks(obs) if tick_override is None else tick_override
    for i,o in enumerate(obs):
        a=angles[i];target=None if a is None else round((a+angle_bias)*4096)%TAU
        ticks=schedule[i]
        if i==0:ticks=0
        s=motion.step(s,target,ticks,a is not None);out.append((s.x,s.z))
    return np.array(out,dtype=float)

@lru_cache(maxsize=8192)
def bnd(v,s):return bounds(v,s)

def choose_track(obs,delta):
    """Viterbi marker association, gaps allowed. No hidden actor identity."""
    ts=[];pts=[];ranges=[];scales=[]
    for i,o in enumerate(obs):
        m=o['map']
        if m is None or not m['mini']:continue
        r=np.array([[bnd(x,m['scale']),bnd(z,m['scale'])] for x,z,_ in m['mini']],float);p=r.mean(axis=2)
        ts.append(i);pts.append(p);ranges.append(r);scales.append(m['scale'])
    if not ts:return {},float('inf')
    costs=np.zeros(len(pts[0]));back=[]
    for j in range(1,len(ts)):
        prev,curr=pts[j-1],pts[j];expected=delta[ts[j]]-delta[ts[j-1]];unit=4096*4096/scales[j];u=curr[None,:,:]-prev[:,None,:]-expected
        loss=np.sum((np.maximum(np.abs(u)-unit*.40,0)/unit)**2,axis=2)
        loss+=np.maximum(np.linalg.norm(curr[None,:,:]-prev[:,None,:],axis=2)-1200*(ts[j]-ts[j-1])-unit,0)**2/unit**2
        c=costs[:,None]+loss;back.append(c.argmin(axis=0));costs=c.min(axis=0)
    k=int(costs.argmin());track={}
    for j in range(len(ts)-1,-1,-1):
        track[ts[j]]=ranges[j][k]
        if j:k=int(back[j-1][k])
    return track,float(costs.min())

def infer_bias(obs,motion):
    def calc(b):
        d=displacement(obs,motion,b,VMAX if obs[0]['map'] else 0);tr,score=choose_track(obs,d)
        if not tr:return 1e9,d,tr
        t=np.array(sorted(tr));r=np.array([tr[i] for i in t]);l=r[:,:,0]-d[t];h=r[:,:,1]-d[t];offset=np.median((l+h)/2,axis=0);err=np.maximum(l-offset,0)+np.maximum(offset-h,0)
        return float(np.mean(np.minimum(np.sum(err*err,axis=1)/4096**2,16)))+score/max(1,len(t))*.05,d,tr
    vals=[(calc(b)[0],b) for b in np.linspace(-math.pi,math.pi,16,endpoint=False)];_,b=min(vals)
    v=minimize_scalar(lambda x:calc(x)[0],bounds=(b-math.pi/8,b+math.pi/8),method='bounded',options={'xatol':.003});_,d,tr=calc(v.x)
    return float(v.x),d,tr

def select_entry(assets,obs,d,track):
    if not track:return None
    t=min(track);m=obs[t]['map'];r=track[t]
    # An initial fade is a hypothesis of entry, not proof of previous map.
    if t<30:return None
    valid=[]
    for key in m['map_candidates']:
        for e in assets.entries[key]:
            p=np.array(e['raw'])[[0,2]]+d[t];err=np.linalg.norm(np.maximum(r[:,0]-p,0)+np.maximum(p-r[:,1],0))/4096
            if err<.8:valid.append((err,key,e))
    valid.sort(key=lambda x:x[0]);unique={tuple(v[2]['raw']) for v in valid}
    if len(unique)!=1:return None
    err,key,e=valid[0];return dict(map=key,source=e['source'],raw=e['raw'],facing=e['facing'],residual=err,status='unique_static_candidate_not_observed_source')

def smooth(obs,d,track,entry):
    if not track:return None
    n=len(obs);lo=np.full((n,2),-np.inf);hi=np.full((n,2),np.inf)
    for i,r in track.items():lo[i]=r[:,0];hi[i]=r[:,1]
    if entry is not None:
        p=np.array(entry['raw'])[[0,2]];lo[0]=p-.01;hi[0]=p+.01
    weight=np.array([10. if not o['changed'] or (i<min(track) and o['arrow'] is None) else 1. for i,o in enumerate(obs[1:],1)]);A=diags([-weight,weight],[0,1],shape=(n-1,n),format='csr');rhs=np.diff(d,axis=0)*weight[:,None]
    ts=np.array(sorted(track));mid=np.array([track[i].mean(axis=1) for i in ts]);w=.035
    C=csr_matrix((np.full(len(ts),w),(np.arange(len(ts)),ts)),shape=(len(ts),n));A=vstack([A,C]).tocsr();rhs=np.vstack([rhs,mid*w]);out=[]
    # Solve for corrections about a nominal path, not about large absolute
    # world coordinates. Dense BVLS is appropriate for this 180-frame PoC.
    anchor=np.array(entry['raw'])[[0,2]] if entry else track[min(track)].mean(axis=1)-d[min(track)]
    nominal=d+anchor;rhs=rhs-A@nominal
    for k in range(2):
        fit=lsq_linear(A.toarray(),rhs[:,k],bounds=(lo[:,k]-nominal[:,k],hi[:,k]-nominal[:,k]),method='bvls',tol=1e-9,max_iter=1000)
        if not fit.success:raise RuntimeError(f'bounded smoother failed: {fit.message}')
        out.append(fit.x+nominal[:,k])
    if entry is not None:
        # Before the first visible movement cue, carry the entry position as
        # a hypothesis, never extrapolate a spurious trajectory through fade.
        start=next((i for i,o in enumerate(obs) if o['arrow'] is not None),0)
        for k in range(2):out[k][:start]=anchor[k]
    return np.rint(np.array(out).T).astype(np.int64)

def estimate(assets,adapter,frames):
    obs=observations(assets,adapter,frames);motion=Motion(assets);bias,d,tr=infer_bias(obs,motion);entry=select_entry(assets,obs,d,tr);p=smooth(obs,d,tr,entry)
    if p is None:return dict(observations=obs,positions=[],entry=None)
    first=min(tr);last=max(tr);rows=[]
    for i,(x,z) in enumerate(p):
        m=obs[i]['map'];rows.append(dict(index=i,**export_position(x,z),map_candidates=m['map_candidates'] if m else [],map_names=m['map_names'] if m else [],marker_constraint=i in tr,observed_span=first<=i<=last,quality='estimated' if first<=i<=last else 'entry_extrapolation' if entry and i<first else 'unanchored_extrapolation'))
    return dict(observations=obs,positions=rows,entry=entry,angle_bias=bias,free_displacement=d.tolist(),chosen_track={str(i):r.tolist() for i,r in tr.items()})

def read_frames(path):
    files=sorted(pathlib.Path(path).glob('*.ppm'),key=lambda p:int(p.stem))
    if not files:raise ValueError('Expected consecutively numbered .ppm frames')
    return (np.array(Image.open(p).convert('RGB')) for p in files)

def main():
    a=argparse.ArgumentParser();a.add_argument('rom');a.add_argument('frames');a.add_argument('out');args=a.parse_args();assets=Assets(args.rom);adapter=MapAdapter(assets)
    result=estimate(assets,adapter,read_frames(args.frames));pathlib.Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()