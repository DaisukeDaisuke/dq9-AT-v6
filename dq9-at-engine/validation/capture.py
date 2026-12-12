"""TEST FIXTURE ONLY: restore supplied movie checkpoint and produce frames.
Emulator truth is in a separate file, never passed into estimate.py.
Existing DST metadata may require the historical seed flag on restore.
No new input injection or RAM modification is performed by this script.
"""
import argparse,hashlib,json,pathlib,subprocess

# User explicitly rejected this distributed checkpoint. Reject its bytes even
# if renamed; do not reject a genuinely regenerated 78000F state by its name.
INVALID_DSTS={'e346a8275f282c9e525ba02a1f86aa78ba18a73bf140144fcae745d812ab04aa'}

def check_checkpoint(dst):
    if hashlib.sha256(pathlib.Path(dst).read_bytes()).hexdigest() in INVALID_DSTS:
        raise ValueError('User-rejected story-78000.dst; use the accepted 98800F checkpoint or regenerate a valid checkpoint')

def capture(exe,rom,movie,dst,out,count=180,allow_crc_mismatch=False):
    exe,rom,movie,dst,out=map(lambda p:pathlib.Path(p).resolve(),(exe,rom,movie,dst,out));check_checkpoint(dst);out.mkdir(parents=True,exist_ok=True)
    images=out/'screenshots';images.mkdir(exist_ok=True);truth=out/'truth';truth.mkdir(exist_ok=True)
    meta=pathlib.Path(str(dst)+'.meta').read_text(encoding='utf-8').split();assert meta[0]=='DQ9MOVIE2';start=int(meta[3]);cmd=[str(exe),str(rom),str(movie),'--restore',str(dst)]
    if meta[4]=='1':cmd+=['--seed',meta[5]] # required by supplied checkpoint metadata
    if allow_crc_mismatch:cmd+=['--allow-crc-mismatch']
    with (truth/'stderr.log').open('w',encoding='utf-8') as err,(truth/'positions.jsonl').open('w',encoding='utf-8') as f:
        proc=subprocess.Popen(cmd,cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',bufsize=1)
        def recv():
            while True:
                line=proc.stdout.readline()
                if not line:raise RuntimeError('emulator exited: '+str(proc.poll()))
                if not line.startswith('{'):continue
                r=json.loads(line)
                if r.get('ok') is False:raise RuntimeError(r)
                return r
        def send(s):proc.stdin.write(s+'\n');proc.stdin.flush();return recv()
        try:
            r=recv();assert r['frame']==start,r
            (truth/'start.json').write_text(json.dumps(r),encoding='utf-8')
            for i in range(1,count+1):
                r=send('step 1');assert r['frame']==start+i,r
                send('screenshot '+str(images/f'{i}.ppm'))
                a=send('actors');assert a['frame']==start+i,a
                # Only the ground-truth position and map ID are saved.
                f.write(json.dumps({'atDraws':r.get('atDraws'),'actors':{'frame':a['frame'],'mapRaw':a['mapRaw'],'playerRaw':a['playerRaw'],'monsters':a.get('monsters',[])}})+'\n')
            send('quit')
        finally:
            if proc.poll() is None:proc.terminate()
            proc.wait(timeout=10)
    return images,truth/'positions.jsonl'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('exe');p.add_argument('rom');p.add_argument('movie');p.add_argument('dst');p.add_argument('out');p.add_argument('--count',type=int,default=180);p.add_argument('--allow-crc-mismatch',action='store_true');a=p.parse_args();print(capture(a.exe,a.rom,a.movie,a.dst,a.out,a.count,a.allow_crc_mismatch))