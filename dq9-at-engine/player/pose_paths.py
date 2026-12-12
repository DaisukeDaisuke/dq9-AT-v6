"""Finite coherent image-pose hypotheses using the 3zip movement/smoother.

This is a sampled subset of the image inverse, not a continuous solver.
Bias candidates are inferred from image prefixes only. Each entire
trajectory is carried as a relation label in pose_region, so independent
choices at each frame cannot invent a path. Missing suffix is not clamped.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from .estimate import infer_bias, displacement, choose_track, select_entry, smooth, visual_ticks
from .movement import Motion, State, TAU, VMAX
from .observations import observations, read_frames
from .minimap_vision import MapAdapter
from rom.rom_assets import Assets


def generate(rom, images, out, end, lag, active, phase, tod, calibration, max_step=1541, bias_radius=0.):
    out.mkdir(exist_ok=False, parents=True)
    assets=Assets(rom)
    obs=observations(assets,MapAdapter(assets),read_frames(images))
    if end+max(0,lag)>len(obs) or any(c<1 or c>len(obs) for c in calibration):
        raise ValueError("need actual lookahead frames or explicitly missing suffix solver")
    motion=Motion(assets)
    biases=[infer_bias(obs[:n],motion)[0] for n in calibration]
    # This finite parameter set is not a certified angular interval.
    samples=sorted(set(biases+[sum(biases)/len(biases),min(biases)-bias_radius,max(biases)+bias_radius]))
    entries=[]
    descriptions=[]
    for bias in samples:
        d=displacement(obs,motion,bias,VMAX if obs[0]["map"] else 0)
        track,_=choose_track(obs,d)
        entry=select_entry(assets,obs,d,track)
        if entry is None or entry["map"]!="F01":
            continue
        pos=smooth(obs,d,track,entry)
        first=next((o["arrow"]["angle"] for o in obs if o["arrow"]),0.)
        s=State(0,0,round((first+bias)*4096)%TAU,VMAX if obs[0]["map"] else 0)
        yaws=[]
        for i,(o,ticks) in enumerate(zip(obs,visual_ticks(obs))):
            target=None if o["arrow"] is None else round((o["arrow"]["angle"]+bias)*4096)%TAU
            s=motion.step(s,target,ticks if i else 0,target is not None)
            yaws.append(s.yaw)
        for dx,dz,da in [(0,0,0),(-1,0,0),(1,0,0),(0,0,-1),(0,0,1)]:
            # One-raw perturbations are correlated over the entire visible
            # trajectory, not independent per-frame pose choices.
            path=[];valid=True
            for i in range(end):
                j=i+lag
                if i==0 or j<0:
                    x,h,z=entry["raw"];yaw=entry["facing"] or 0
                else:
                    x,z=map(int,pos[j]);h=entry["raw"][1]
                    yaw=yaws[j]
                    if obs[j]["arrow"] is not None:
                        x+=dx;z+=dz;yaw=(yaw+da)%TAU
                    if j in track:
                        box=track[j]
                        if not (box[0,0]<=x<=box[0,1] and box[1,0]<=z<=box[1,1]):
                            valid=False;break
                if path and max(abs(x-path[-1][0]),abs(z-path[-1][2]))>max_step:
                    valid=False;break
                path.append((x,h,z,yaw))
            if not valid:
                continue
            if path in [v for _,v in entries]:
                continue
            name=f"p{len(entries):04d}.tsv"
            dest=out/name
            with dest.open("w",encoding="utf-8") as f:
                for i,(x,h,z,yaw) in enumerate(path,1):
                    f.write(f"{i}\t20001\t0\t{yaw}\t{x}\t{h}\t{z}\t-\n")
            entries.append((dest,path))
            descriptions.append(dict(path=name,bias=bias,dx=dx,dz=dz,dyaw=da,
                                     active=active,phase=phase,tod=tod,lag=lag))
    if not entries:
        raise ValueError("UNRESOLVED_POSITION: no sampled coherent path")
    (out/"manifest.tsv").write_text("".join(f"{json.dumps(str(p.resolve()))}\t{active}\t{phase}\t{tod}\n" for p,_ in entries),encoding="utf-8")
    (out/"domain.json").write_text(json.dumps(dict(certified=False,continuous_remainder="UNRESOLVED",
          image_count=len(obs),end=end,calibration=calibration,biases=biases,max_step=max_step,bias_radius=bias_radius,
          hypotheses=descriptions),indent=2),encoding="utf-8")
    return len(entries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom",type=Path);p.add_argument("images",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--end",type=int,required=True);p.add_argument("--lag",type=int,required=True)
    p.add_argument("--active",type=int,required=True);p.add_argument("--phase",type=int,required=True)
    p.add_argument("--tod",type=int,required=True);p.add_argument("--calibration",type=int,nargs="+",required=True)
    p.add_argument("--bias-radius",type=float,default=0.,help="finite sensitivity hypotheses, not a certified interval")
    a=p.parse_args()
    print(generate(a.rom,a.images,a.out,a.end,a.lag,a.active,a.phase,a.tod,a.calibration,bias_radius=a.bias_radius))