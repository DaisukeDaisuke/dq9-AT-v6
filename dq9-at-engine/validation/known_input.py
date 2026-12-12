"""TEST ONLY. DSM inputs never reach estimate.py's production entrypoint.
Replay free motion with known touch/dpad direction; visual update schedule
and screen/world yaw=0 are assumptions, not RAM-derived parameters.
"""
import math, json, argparse, pathlib
import numpy as np
from rom.rom_assets import Assets
from player.movement import Motion, VMAX, TAU, State
from player.estimate import displacement, visual_ticks

def read_dsm(path,motion):
    start=None;held=0;out=[]
    for line in pathlib.Path(path).open(encoding='utf-8'):
        if not line.startswith('|'):continue
        s=line.split('|')[2];x,y,on=map(int,s[13:].split()[:3]);keys=s[:13]
        if on:
            if start is None:start=(x,y);held=0
            held+=1
        else:start=None;held=0
        # Standard DSM order R L D U T S B A Y X W E G.
        right,left,down,up=(keys[i]!='.' for i in range(4));dpad=None
        if up:dpad=4 if left else 5 if right else 0
        elif down:dpad=6 if left else 7 if right else 1
        elif left:dpad=2
        elif right:dpad=3
        if start is not None and held>=5:
            dx,dz=x-start[0],y-start[1];angle=motion.touch(dx,dz) if math.hypot(dx,dz)>=8 else None;mode='touch'
        elif dpad is not None:angle=motion.dpad[dpad];mode='dpad'
        else:angle=None;mode='idle'
        out.append((angle,mode))
    return out

def run_known(assets,inputs,result,start):
    m=Motion(assets);obs=result['observations'];angles=[];pairs=[]
    for i,o in enumerate(obs):
        # Align known-input stream with visual arrow by a global lag search,
        # independently of any RAM or true coordinates.
        if o['arrow'] is not None:pairs.append((i,o['arrow']['angle']))
    def errors(lag):
        e=[]
        for i,a in pairs:
            b=inputs[start+i+lag][0]
            if b is not None:e.append(abs((a-b/4096+math.pi)%(2*math.pi)-math.pi))
        return e
    lags=[(float(np.mean(errors(l))),l) for l in range(-6,7) if errors(l)];lag=min(lags)[1] if lags else 0
    for i,o in enumerate(obs):
        ang,mode=inputs[start+i+lag]
        # Visible control gate: do not assume input implies locomotion during
        # a fade. Allows arrow-visible touch or dpad in a recognized map.
        if (mode=='touch' and o['arrow'] is None) or (mode=='dpad' and not o['map']):ang=None
        angles.append(None if ang is None else ang/4096)
    entry=result.get('entry');midmap=result['observations'][0]['map'] is not None
    d=displacement(obs,m,0.,VMAX if midmap else 0,angle_input=angles,initial_yaw=entry['facing'] if entry else None)
    p=(d+np.array(entry['raw'])[[0,2]]).tolist() if entry else None
    timing=None
    if entry:
        # Input can be held during fade; source explicitly gates movement on
        # brightness transition. Find the control-enable hypothesis using
        # marker intervals, not ground truth. Keep the integrated result raw.
        tr=result['chosen_track'];ix=np.array([int(i) for i in tr]);b=np.array(list(tr.values()));anchor=np.array(entry['raw'])[[0,2]]
        first=next((i for i,x in enumerate(angles) if x is not None),0);candidates=[]
        for enable in range(first,min(int(ix[0])+1,first+13)):
            dd=displacement(obs,m,0.,0,angle_input=[None if i<enable else x for i,x in enumerate(angles)],initial_yaw=entry['facing']);pp=dd+anchor
            err=np.maximum(b[:,:,0]-pp[ix],0)+np.maximum(pp[ix]-b[:,:,1],0);score=float(np.sqrt(np.mean(np.sum(err*err,axis=1)))/4096);candidates.append((score,enable,pp))
        if candidates:
            score,enable,pp=min(candidates,key=lambda x:x[0]);timing=dict(enable_index=enable,visual_constraint_rmse=score,absolute_positions=pp.tolist(),candidates=[dict(enable_index=i,visual_constraint_rmse=s) for s,i,_ in candidates])
    e=np.degrees(errors(lag));return dict(known_input_lag=lag,angle_comparisons=len(e),arrow_angle_median_deg=float(np.median(e)) if len(e) else None,arrow_angle_p95_deg=float(np.percentile(e,95)) if len(e) else None,free_displacement=d.tolist(),absolute_positions=p,entry_timing_hypothesis=timing,visual_ticks=visual_ticks(obs),mode_counts={mode:sum(inputs[start+i+lag][1]==mode for i in range(len(obs))) for mode in ('touch','dpad','idle')},entry=entry)

def selftest(assets):
    m=Motion(assets);out=[]
    for label,angle in zip(['up','down','left','right','up-left','up-right','down-left','down-right'],m.dpad):
        s=m.step(State(0,0,angle,VMAX),angle,2);out.append(dict(direction=label,angle_raw=angle,delta_raw=[s.x,s.z],length_raw=math.hypot(s.x,s.z)))
    assert all(abs(r['length_raw']-786)<2 for r in out)
    assert m.touch(3,4)==m.touch(30,40)==m.touch(60,80)
    s=State(0,0,0,0);increments=[]
    for _ in range(7):t=m.step(s,0,2);increments.append(t.z-s.z);s=t
    assert increments==[0,160,320,480,640,786,786],increments
    return dict(dpad=out,acceleration_raw=increments,touch_length_invariance=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rom');p.add_argument('movie');p.add_argument('results');p.add_argument('start',type=int);p.add_argument('out');a=p.parse_args();assets=Assets(a.rom);inputs=read_dsm(a.movie,Motion(assets));result=json.loads(pathlib.Path(a.results).read_text(encoding='utf-8'));r=run_known(assets,inputs,result,a.start);r['unit_tests']=selftest(assets);pathlib.Path(a.out).write_text(json.dumps(r,indent=2),encoding='utf-8')