"""Replay supplied checkpoint, capture pixels only. No actors, RAM or Lua calls."""
import argparse,json,pathlib,subprocess,time

def capture(exe,rom,movie,dst,root,count):
    exe,rom,movie,dst,root=map(lambda p:pathlib.Path(p).resolve(),(exe,rom,movie,dst,root))
    meta=pathlib.Path(str(dst)+'.meta').read_text(encoding='utf-8').split(); start=int(meta[3])
    out=root/f'monster-{start}';out.mkdir(parents=True,exist_ok=True); imgs=out/'screenshots';imgs.mkdir(exist_ok=True)
    cmd=[str(exe),str(rom),str(movie),'--restore',str(dst),'--allow-crc-mismatch']
    if meta[4]=='1':cmd+=['--seed',meta[5]]
    t=time.perf_counter()
    with (out/'capture.stderr').open('w',encoding='utf-8') as err:
        p=subprocess.Popen(cmd,cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',bufsize=1)
        def recv():
            while True:
                line=p.stdout.readline()
                if not line:raise RuntimeError('emulator exited')
                if line.startswith('{'):
                    r=json.loads(line)
                    if r.get('ok') is False:raise RuntimeError(r)
                    return r
        def send(s):p.stdin.write(s+'\n');p.stdin.flush();return recv()
        try:
            assert recv()['frame']==start
            for i in range(2,count+1,2):
                assert send('step 2')['frame']==start+i
                send('screenshot '+str(imgs/f'{i}.ppm'))
                if i%300==0:print(start,i,round(time.perf_counter()-t,2),flush=True)
            send('quit')
        finally:
            if p.poll() is None:p.terminate()
            p.wait(timeout=10)
    (out/'capture.json').write_text(json.dumps(dict(start=start,count=count,capture_stride=2,seconds=time.perf_counter()-t,crc_override=True,seed_from_checkpoint=meta[4]=='1')),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('exe');p.add_argument('rom');p.add_argument('movie');p.add_argument('dst');p.add_argument('root');p.add_argument('count',type=int);capture(**vars(p.parse_args()))