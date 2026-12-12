"""Exact v9 native screenshots, sampled at explicit emulator frame numbers."""
import argparse,json,pathlib,subprocess

def capture(exe,rom,movie,dst,out,targets):
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    meta=pathlib.Path(str(dst)+'.meta').read_text(encoding='utf-8').split()
    cmd=[str(exe.resolve()),str(rom.resolve()),str(movie.resolve()),'--restore',str(dst.resolve()),'--allow-crc-mismatch']
    if meta[4]=='1':cmd+=['--seed',meta[5]]
    with (out/'v9-stderr.log').open('w',encoding='utf-8') as err:
        q=subprocess.Popen(cmd,cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',bufsize=1)
        def recv():
            while True:
                l=q.stdout.readline()
                if not l:raise RuntimeError('v9 exited')
                if l.startswith('{'):
                    r=json.loads(l)
                    if not r['ok']:raise RuntimeError(r)
                    return r
        def send(s):q.stdin.write(s+'\n');q.stdin.flush();return recv()
        try:
            f=recv()['frame'];assert f==int(meta[3]);send('render 1')
            for target in sorted(set(targets)):
                if target<=f:raise ValueError('capture target must be after checkpoint')
                while f<target:
                    r=send(f'step {min(600,target-f)}');f=r['frame'];assert r['renderedFrame']==f
                send(f'screenshot "{out}/frame-{f}.ppm"')
            send('quit')
        finally:
            if q.poll() is None:q.terminate()
            q.wait()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('exe','rom','movie','dst','out'):p.add_argument('--'+k,type=pathlib.Path,required=True)
    p.add_argument('--frames',required=True,help='comma-separated frame numbers or start:end:stride (inclusive end)')
    a=p.parse_args();s=a.frames
    targets=list(range(int(s.split(':')[0]),int(s.split(':')[1])+1,int(s.split(':')[2]))) if ':' in s else list(map(int,s.split(',')))
    capture(a.exe,a.rom,a.movie,a.dst,a.out,targets)