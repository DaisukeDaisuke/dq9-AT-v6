"""Existing finite whole-path sampler; bridge to field/AT, not exhaustive physics."""
import itertools,json
import numpy as np
from .estimate import visual_ticks
from .movement import Motion,State,TAU,VMAX
from .boundary import entry_boundary


def paths(a,assets,result,out):
    boundary=entry_boundary(result);entry=boundary['entry']
    p=result.get('positions',[])
    if boundary['kind']!='entry_hypothesis' or not p:
        # No fictitious zero clock or empty actors at the first observation.
        # Expansion of the missing prehistory is still unresolved.
        (out/'hypotheses.tsv').write_text('',encoding='utf-8')
        (out/'unresolved_history.json').write_text(json.dumps(boundary,ensure_ascii=False,indent=2),encoding='utf-8')
        return {}
    obs=result['observations'];track=result['chosen_track'];motion=Motion(assets)
    ticks=visual_ticks(obs);bias=result['angle_bias']
    if set(a.clock)!={0}:raise ValueError('entry clock must be zero')
    zones=sorted({m['id'] for m in assets.maps if m['key']==entry['map']}&{20001,20002,20063})
    if not zones:raise ValueError('no supported field map observed')
    first=next((o['arrow']['angle'] for o in obs if o['arrow']),0.)
    s=State(0,0,round((first+bias)*4096)%TAU,VMAX if obs[0]['map'] else 0);yaws=[]
    for i,o in enumerate(obs):
        t=None if o['arrow'] is None else round((o['arrow']['angle']+bias)*4096)%TAU
        s=motion.step(s,t,ticks[i] if i else 0,t is not None);yaws.append(s.yaw)
    entries=[];meta={};seen=set()
    choices=itertools.product(zones,a.offset,a.offset,a.lag,a.height,a.clock,a.phase,a.tod,a.active,a.entry_draws)
    for zone,dx,dz,lag,height,clock,phase,tod,active,entry_draws in choices:
        key=(zone,dx,dz,lag,height,clock,phase,tod,active,entry_draws)
        if key in seen:continue
        seen.add(key)
        ix=sorted(map(int,track));xy=np.array([[r['raw_x'],r['raw_z']] for r in p],dtype=np.int64);offset=np.array([dx,dz]);delta=[]
        for i in ix:
            r=np.array(track[str(i)]);delta.append(np.clip(xy[i]+offset,r[:,0],r[:,1])-xy[i])
        for k in range(2):xy[:,k]+=np.rint(np.interp(np.arange(len(p)),ix,np.array(delta)[:,k])).astype(np.int64)
        name=f'p{len(entries):06d}';f=out/(name+'.tsv')
        with f.open('w',encoding='utf-8') as w:
            for i in range(len(p)):
                j=max(0,min(len(p)-1,i+lag))
                # The anchor itself is the ROM entry, not the lag-shifted or offset path.
                x,y,z,yaw=(entry['raw'][0],entry['raw'][1],entry['raw'][2],entry['facing'] or 0) if i==0 else (xy[j,0],height,xy[j,1],yaws[j])
                w.write(f'{i+1}\t{zone}\t0\t{yaw}\t{x}\t{y}\t{z}\t-\n')
        entries.append(f'{name}\t{clock}\t{active}\t{phase}\t{tod}\t{json.dumps(str(f.resolve()),ensure_ascii=False)}\tentry_hypothesis\t{entry_draws}\n')
        meta[name]=dict(zone=zone,dx_q12=dx,dz_q12=dz,lag=lag,height_q12=height,clock=clock,phase=phase,tod=tod,active=active,entry_draws=entry_draws,boundary=boundary)
    if not entries:raise ValueError('no sampled path satisfies chosen mini-map track')
    (out/'hypotheses.tsv').write_text(''.join(entries),encoding='utf-8');return meta