"""Full rendering with v9, saving only the 12 original verification frames."""
import argparse, hashlib, json, subprocess
from pathlib import Path
from restore_paths import ROOT

CASES={
    'dq9-98800-360s':(98800,'tmp/dq9research/states/story-checkpoint/story-checkpoint-98800-v7/story-98800.dst',(99150,99160,99170,102730,102740,102750)),
    'dq9-195000-150s':(195000,'tmp/dq9capstates/story-checkpoints-v8/story-195000.dst',(197050,197060,197070,197330,197340,197350)),
}
ROM_SHA='b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'

def capture_fixtures(rom,out):
    rom=Path(rom).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    exe=ROOT/'tmp/dq9v9/desmume/movie-native/dq9-movie';movie=ROOT/'mnt/data/story.dsm'
    expected=json.loads((ROOT/'fixture_hashes.json').read_text(encoding='utf-8'))
    for name,(start,rel,frames) in CASES.items():
        dst=ROOT/rel;directory=out/name;directory.mkdir(exist_ok=True)
        m=Path(str(dst)+'.meta').read_text(encoding='utf-8').split()
        cmd=[str(exe),str(rom),str(movie),'--restore',str(dst),'--allow-crc-mismatch']
        if m[4]=='1':cmd+=['--seed',m[5]]
        with (directory/'stderr.log').open('w',encoding='utf-8') as err:
            p=subprocess.Popen(cmd,cwd=directory,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8')
            def recv():
                while True:
                    line=p.stdout.readline()
                    if not line:raise RuntimeError('Emulator stopped')
                    if line.startswith('{'):
                        r=json.loads(line)
                        if not r.get('ok'):raise RuntimeError(r)
                        return r
            def send(s):p.stdin.write(s+'\n');p.stdin.flush();return recv()
            try:
                assert recv()['frame']==start;send('render 1');cur=start
                for f in frames:
                    while cur<f:
                        n=min(600,f-cur);r=send(f'step {n}');cur+=n
                        assert r['frame']==r['renderedFrame']==cur
                    target=directory/f'frame-{f:06}.ppm';send(f'screenshot "{target}"')
                    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected[f'{name}/{target.name}'],target
                send('quit')
            finally:
                if p.poll() is None:p.terminate()
                p.wait()
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rom',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    capture_fixtures(a.rom,a.out)