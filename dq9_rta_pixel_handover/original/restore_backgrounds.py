"""Recreate the exact historical seed-482 background input from project frames."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
from restore_paths import ROOT,prepare

EXPECTED='a44bb63e96c2a1e9160b10938f2d363fb50b4546f47cf53eaf9822b3d6ab469f'

def restore_backgrounds(rom, work, out):
    # data.training_backgrounds samples the visual labels from 78000 only.
    # Reproduce the original v8 step-2 cadence; intermediate frames remain
    # unrendered exactly as in the original experiment. Save only needed pixels.
    import os,cv2
    os.environ['DQ9_CAPTURE_ROOT']=str(work/'tmp/dq9long')
    os.environ['DQ9_LABELS']=str(work/'mnt/data/dq9_lighting_nn/labels')
    sys.path.insert(0,str(work/'mnt/data/dq9_lighting_nn'))
    import data
    sys.path.pop(0)
    cv2.setNumThreads(1)
    _,_,rows=data.labels()
    need={max(2,f-78000-d) for s,f in rows if s==78000 for d in (0,10,20)}
    assert all(n%2==0 for n in need)
    folder=work/'tmp/dq9long/monster-78000/screenshots';folder.mkdir(parents=True,exist_ok=True)
    exe=ROOT/'tmp/dq9research/emu/desmume/movie-native/dq9-movie'
    dst=ROOT/'tmp/dq9research/states/story-checkpoint/story-checkpoint-78000/story-78000.dst'
    movie=ROOT/'mnt/data/story.dsm';m=Path(str(dst)+'.meta').read_text(encoding='utf-8').split()
    cmd=[str(exe),str(Path(rom).resolve()),str(movie),'--restore',str(dst),'--allow-crc-mismatch']
    if m[4]=='1':cmd+=['--seed',m[5]]
    with (out.parent/'background-capture.log').open('w',encoding='utf-8') as err:
        p=subprocess.Popen(cmd,cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8')
        def recv():
            while True:
                line=p.stdout.readline()
                if not line:raise RuntimeError('v8 emulator stopped')
                if line.startswith('{'):
                    r=json.loads(line)
                    if r.get('ok') is False:raise RuntimeError(r)
                    return r
        def send(s):p.stdin.write(s+'\n');p.stdin.flush();return recv()
        try:
            assert recv()['frame']==78000
            for n in range(2,max(need)+1,2):
                r=send('step 2');assert r['frame']==r['renderedFrame']==78000+n
                if n in need:send('screenshot '+str(folder/f'{n}.ppm'))
            send('quit')
        finally:
            if p.poll() is None:p.terminate()
            p.wait()
    bg=data.training_backgrounds(rows,np.random.default_rng(482),128)
    np.save(out,bg,allow_pickle=False)
    actual=hashlib.sha256(out.read_bytes()).hexdigest()
    if actual!=EXPECTED:raise RuntimeError(f'Background SHA-256 mismatch: {actual}')
    print(json.dumps({'backgrounds':str(out),'shape':bg.shape,'sha256':actual,'captured_frames':len(need)}),flush=True)
    return bg

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rom',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    restore_backgrounds(a.rom,prepare(work_dir=a.out.parent/'work'),a.out)