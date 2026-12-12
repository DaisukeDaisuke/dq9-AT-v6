"""Offline comparison only. Never imported by production estimate.py."""
import argparse, json, pathlib
import numpy as np

def metric(p,t):
    if not len(p):return None
    d=np.linalg.norm((p-t)/4096,axis=1)
    return dict(n=len(d),rmse=float(np.sqrt(np.mean(d*d))),median=float(np.median(d)),p95=float(np.percentile(d,95)),maximum=float(d.max()),last=float(d[-1]),chunk_matches=int(np.sum(np.all(p.astype(np.int64)//65536==t.astype(np.int64)//65536,axis=1))))

def evaluate(result,truth,known,lag=3):
    t=np.array([r['actors']['playerRaw'] for r in truth],np.uint32).view(np.int32)[:,[0,2]].astype(np.int64);p=np.array([[r['raw_x'],r['raw_z']] for r in result['positions']]);valid=np.array([r['observed_span'] for r in result['positions']]);out={}
    for l in (0,lag):
        i=np.arange(l,len(p));i=i[valid[i]];out[f'image_only_lag_{l}']=metric(p[i],t[i-l])
    i=np.arange(lag,len(p));out['all_frames_lag_3_including_unobserved']=metric(p[i],t[i-lag]);i=i[valid[i]]
    tr=result['chosen_track'];j=np.array([k for k in i if str(k) in tr]);mid=np.array([np.array(tr[str(k)]).mean(axis=1) for k in j]);out['marker_midpoint_same_association']=metric(mid,t[j-lag])
    d=np.array(known['free_displacement']);out['known_input_relative']=metric(d[i]-d[i[0]],t[i-lag]-t[i[0]-lag]);out['known_input_absolute']=metric(np.array(known['absolute_positions'])[i],t[i-lag]) if known['absolute_positions'] is not None else None
    timing=known.get('entry_timing_hypothesis');out['known_input_visual_timing_absolute']=metric(np.array(timing['absolute_positions'])[i],t[i-lag]) if timing else None
    out['map_observed']=sum(o['map'] is not None for o in result['observations']);out['marker_observed']=len(tr);out['arrow_observed']=sum(o['arrow'] is not None for o in result['observations']);out['entry']=result['entry'];out['arrow_angle_median_deg']=known['arrow_angle_median_deg'];out['arrow_angle_p95_deg']=known['arrow_angle_p95_deg'];out['known_input_modes']=known['mode_counts'];out['known_input_lag']=known['known_input_lag'];return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('truth');p.add_argument('known');p.add_argument('out');a=p.parse_args();r=json.loads(pathlib.Path(a.results).read_text(encoding='utf-8'));t=[json.loads(l) for l in pathlib.Path(a.truth).open(encoding='utf-8')];k=json.loads(pathlib.Path(a.known).read_text(encoding='utf-8'));pathlib.Path(a.out).write_text(json.dumps(evaluate(r,t,k),ensure_ascii=False,indent=2),encoding='utf-8')