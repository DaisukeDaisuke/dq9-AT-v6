import argparse,json,subprocess,time
from pathlib import Path
def capture(exe,rom,movie,dst,out,n):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    m=Path(str(dst)+'.meta').read_text(encoding='utf-8').split();start=int(m[3]);t=time.perf_counter()
    cmd=[str(exe),str(rom),str(movie),'--restore',str(dst),'--allow-crc-mismatch']
    if m[4]=='1':cmd+=['--seed',m[5]]
    with (out/'stderr.txt').open('w') as err:
        p=subprocess.Popen(cmd,cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',bufsize=1)
        def recv():
            while True:
                l=p.stdout.readline()
                if not l:raise RuntimeError('emulator terminated')
                if l.startswith('{'):
                    r=json.loads(l)
                    if not r.get('ok'):raise RuntimeError(r)
                    return r
        def send(s):p.stdin.write(s+'\n');p.stdin.flush();return recv()
        try:
            assert recv()['frame']==start
            send('render 1')
            for i in range(0,n,600):
                k=min(600,n-i);r=send(f'step {k} "{out}"');assert r['frame']==r['renderedFrame']==start+i+k
                print(start,i+k,time.perf_counter()-t,flush=True)
            send('quit')
        finally:
            if p.poll() is None:p.terminate()
            p.wait()
    files=sorted(out.glob('frame-*.ppm'));assert len(files)==n
    (out/'capture.json').write_text(json.dumps(dict(start=start,count=n,elapsed=time.perf_counter()-t,render=1,crc_override=True,seed=m[5])),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('exe');p.add_argument('rom');p.add_argument('movie');p.add_argument('dst');p.add_argument('out');p.add_argument('n',type=int);capture(**vars(p.parse_args()))