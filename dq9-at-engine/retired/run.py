"""ROM + native screenshots -> correlated AT/path/Y model candidates.
No DSM/DST/RAM or previous experiment data enters this process."""
import argparse,base64,csv,json,pathlib,subprocess,sys
from collections import defaultdict
ROOT=pathlib.Path(__file__).resolve().parent
from rom.rom_assets import Assets,nitro
from player.minimap_vision import MapAdapter
from player.estimate import estimate
from player.observations import read_frames
from player.hypotheses import paths
import numpy as np
import cv2
from vision import extract,baseline

def resources(rom,out):
    out.mkdir();b=pathlib.Path(rom).read_bytes();fs=nitro(b)
    def get(k):a,z=fs[k];return b[a:z]
    for k in ('encfld.bin','encmons.bin','fld_mons_data.bin'):(out/k).write_bytes(get('data/prm/'+k))
    members=dict(json.loads(subprocess.check_output(['node',str(ROOT/'rom/gp2_bridge.cjs')],input=get('data/pack_lv5/path.gp2'))))
    for k in ('F01P00.bin','F02P00.bin','F63P00.bin'):(out/k).write_bytes(base64.b64decode(members[k]))

def image_evidence(a,meta,out):
    teachers=out/'teachers';teachers.mkdir();sp=set()
    for zone in sorted({m['zone'] for m in meta.values()}):sp.update(extract.map_species(a.rom,zone)[0])
    for id,name,k,v,t,billboard,pose in extract.extract(a.rom,sp,a.temporal):
        for yaw in range(16):cv2.imwrite(str(teachers/(f'{id}-{yaw}-35.png' if pose=='bind' else f'{id}-{yaw}-35-{pose}.png')),extract.mask(v,t,yaw*np.pi/8,np.deg2rad(35)))
    bank=list(baseline.templates(teachers,a.temporal));rows=[];evidence=[];tracks=[]
    if not bank:raise ValueError('no ROM teacher templates')
    if a.temporal:
        from vision import probe,temporal
        temporal.init(a.frames,teachers)
        # Reuse the exact relative-colour extractor; prepare only used masks.
        probe.BANK=[(s,ang,m,w,None) for s,ang,m,w in bank]
    for file in sorted(pathlib.Path(a.frames).glob('*.ppm'),key=lambda p:int(p.stem)):
        frame=int(file.stem)
        if frame%a.stride:continue
        im=cv2.imread(str(file))[192:];groups=baseline.detect(im,bank,a.temporal);selected=groups[:a.proposals]
        if a.temporal:
            flat=[alt for g in selected for alt in [g]+g.get('alternatives',[])]
            for alt in flat:
                idx=alt['template'];s,ang,m,w,prep=probe.BANK[idx]
                if prep is None:probe.BANK[idx]=(s,ang,m,w,probe.prep(m))
                alt.update(probe.added(im,alt))
            if all((pathlib.Path(a.frames)/f'{frame+d}.ppm').exists() for d in temporal.OFF):
                enriched=temporal.scan(dict(seq=None,frame=frame,groups=flat))['groups']
                for alt,extra in zip(flat,enriched):alt.update(extra)
        rows.append(dict(frame=frame,groups=selected))
        for gi,g in enumerate(selected):
            for alt in [g]+g.get('alternatives',[]):
                evidence.append((frame,alt['species'],max(0.,float(alt['score']))) )
                tracks.append((f'G_{frame}_{gi}',frame,alt['species'],max(0.,float(alt['score']))))
    (out/'observations.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8');(out/'evidence.tsv').write_text(''.join(f'{f}\t{s}\t{w}\n' for f,s,w in evidence),encoding='utf-8')
    # Per-frame recognition alternatives are not verified identities. Never
    # assert that two groups are distinct or that all groups are true objects.
    (out/'tracks.tsv').write_text(''.join(f'{i}\t{f}\t{s}\tspecies\tw={w}\n' for i,f,s,w in tracks),encoding='utf-8')

def summarize(out,meta):
    best=defaultdict(float);zbest=defaultdict(float);n=0;ac=set();status=defaultdict(int);best_score=-1;groups=defaultdict(lambda:defaultdict(set))
    with (out/'candidates.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            n+=1;score=float(r['score']);best[r['path']]=max(best[r['path']],score);zbest[int(r['Z'])]=max(zbest[int(r['Z'])],score);ac.add(int(r['A_model']));status[r['status']]+=1;best_score=max(best_score,score)
            for g in r.get('track_history','').split(';'):
                if not g:continue
                id,kind,births=g.split(':');groups[id][kind].add(int(r['Z']))
                if births:groups[id]['concrete_birth_match'].add(int(r['Z']))
    summary=dict(certified=False,reason='conditional entry-rooted model only; unknown entry/occupancy, incomplete field model, sampled paths/clock, heuristic image evidence; no hard exclusions',unknown_history_unresolved=True,joint=n,initial_at=len(zbest),model_current_at=len(ac),paths=len(meta),best_score=best_score,top_paths=[p for p,v in best.items() if v==best_score],top_z=[z for z,v in zbest.items() if v==best_score],status=dict(status),path_scores=dict(best),path_parameters=meta)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k not in ('path_parameters','path_scores','top_z','top_paths')},ensure_ascii=False))
    (out/'history_summary.json').write_text(json.dumps(dict(certified=False,meaning='per detector group, alternative species; no independent identity or certainty claimed; not a hard filter',groups={g:{k:len(v) for k,v in d.items()} for g,d in groups.items()}),indent=2),encoding='utf-8')

def main():
    if len(sys.argv)>1 and sys.argv[1]=="reverse-pose":
        from reverse_pose import main as reverse_main
        return reverse_main(sys.argv[2:])
    if len(sys.argv)>1 and sys.argv[1]=="rank-pose":
        from rank_pose import main as rank_main
        return rank_main(sys.argv[2:])
    if len(sys.argv)>1 and sys.argv[1] in ("build-pose","observe-pose"):
        from pose_pipeline import main as pose_main
        return pose_main(sys.argv[1:])
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('rom');p.add_argument('frames');p.add_argument('out',type=pathlib.Path);p.add_argument('--seed',required=True);p.add_argument('--lo',type=int,required=True);p.add_argument('--hi',type=int,required=True)
    p.add_argument('--clock',type=int,nargs='+',required=True);p.add_argument('--height',type=int,nargs='+',required=True);p.add_argument('--active',type=int,nargs='+',required=True);p.add_argument('--entry-draws',type=int,nargs='+',default=[0],help='hypothesized pre-field initialization consumption, not a universal constant');p.add_argument('--phase',type=int,nargs='+',default=[0,1]);p.add_argument('--tod',type=int,nargs='+',default=[0,1]);p.add_argument('--offset',type=int,nargs='+',default=[-128,0,128]);p.add_argument('--lag',type=int,nargs='+',default=[-3,0,3]);p.add_argument('--stride',type=int,default=30);p.add_argument('--proposals',type=int,default=8);p.add_argument('--temporal',action='store_true',help='regenerate animated bank and attach relative colour/temporal diagnostics; no unvalidated classifier')
    p.add_argument('--feedback-rounds',type=int,choices=[0],default=0,help='legacy compatibility: only 0 is allowed; retrospective feedback is disconnected')
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    if a.stride<1 or a.proposals<1:raise ValueError('positive stride/proposals required')
    if set(a.clock)!={0}:p.error('entry-rooted run requires --clock 0; nonzero mid-field calibration is not an entry condition')
    if min(a.active)<1 or min(a.entry_draws)<0:p.error('invalid active frame or entry consumption')
    nums=sorted(int(f.stem) for f in pathlib.Path(a.frames).glob('*.ppm'))
    if nums!=list(range(1,len(nums)+1)):raise ValueError('frames must be 1.ppm ... N.ppm without gaps')
    assets=Assets(a.rom);r=estimate(assets,MapAdapter(assets),read_frames(a.frames));(a.out/'player.json').write_text(json.dumps(r,ensure_ascii=False),encoding='utf-8');meta=paths(a,assets,r,a.out)
    if not meta:
        # The unknown earlier lifetime is not an empty candidate set.
        summary=dict(certified=False,status='UNRESOLVED_HISTORY',candidate_range=[a.lo,a.hi],
                     current_at_unknown=True,reason='missing entry/trajectory; virtual root not yet expanded')
        (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False));return
    resources(a.rom,a.out/'rom');image_evidence(a,meta,a.out)
    (a.out/'parameters.json').write_text(json.dumps({k:str(v) if isinstance(v,pathlib.Path) else v for k,v in vars(a).items()},ensure_ascii=False,indent=2),encoding='utf-8')
    binary=a.out/'engine';subprocess.run(['g++','-std=c++20','-O3',str(ROOT/'src/engine.cpp'),'-o',str(binary)],check=True)
    # AT is not certified by this engine. The image-derived paths are inputs,
    # not coordinates to be revised from a ranking over unconfirmed ATs.
    subprocess.run([str(binary),str(a.out/'rom'),str(a.out/'hypotheses.tsv'),str(a.out/'evidence.tsv'),a.seed,str(a.lo),str(a.hi),str(a.out/'candidates.tsv'),'--tracks',str(a.out/'tracks.tsv')],check=True)
    summarize(a.out,meta)
if __name__=='__main__':main()
