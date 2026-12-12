"""Validation only: full-render v9, guest timing fields, read-only PC sampling.

Never import this into image inference. The timing fields are ground truth,
not OBS observations. This experiment targets the accepted 98800F checkpoint.
"""
import argparse, collections, hashlib, json, pathlib, struct, subprocess
from capture import check_checkpoint
p=argparse.ArgumentParser()
for k in ('exe','rom','movie','dst','output'): p.add_argument(k)
p.add_argument('--count',type=int,default=1800)
p.add_argument('--allow-crc-mismatch',action='store_true')
p.add_argument('--registers',action='store_true')
p.add_argument('--keep-images',action='store_true',help='retain original PPMs in external output directory for visual inspection')
a=p.parse_args()
for k in ('exe','rom','movie','dst'):
    setattr(a,k,str(pathlib.Path(getattr(a,k)).resolve()))
check_checkpoint(a.dst)
if a.count <= 0: p.error('--count must be positive')
out=pathlib.Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
if a.keep_images: (out/'images').mkdir(exist_ok=True)
meta=pathlib.Path(a.dst+'.meta').read_text(encoding='utf-8').split()
if meta[0]!='DQ9MOVIE2' or int(meta[3])!=98800:
    p.error('This fixture requires the accepted 98800F checkpoint')
args=[a.exe,a.rom,a.movie,'--restore',a.dst]
if meta[4]=='1': args+=['--seed',meta[5]]
if a.allow_crc_mismatch: args+=['--allow-crc-mismatch']
with (out/'stderr.log').open('w',encoding='utf-8') as err, (out/'timing.jsonl').open('w',encoding='utf-8') as f:
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',cwd=out)
    def recv():
        while True:
            s=proc.stdout.readline()
            if not s: raise RuntimeError('emulator exited')
            if s.startswith('{'):
                r=json.loads(s)
                if r.get('ok') is False: raise RuntimeError(r)
                return r
    def send(s):
        proc.stdin.write(s+'\n');proc.stdin.flush();return recv()
    def mem(addr,n): return bytes.fromhex(send(f'memory {addr:#x} {n}')['hex'])
    def sample(s,photo):
        eff,true,speed,anim,ticks,pending=struct.unpack('<IIiIII',mem(0x020f378c,24))
        counter,=struct.unpack('<I',mem(0x02114af0,4))
        r={'frame':s['frame'],'atDraws':s['atDraws'],'effective_ms':eff,'true_ms':true,'speed':speed,'animation_q12':anim,'ticks':ticks,'pending':pending,'loop':counter}
        if a.registers:
            reg=send('registers 9');r['pc']=reg['pc'];r['lr']=reg['regs'][14];r['sp']=reg['regs'][13];r['cpsr']=reg['cpsr']
        if photo:
            path=(out/'images'/f"{s['frame']}.ppm") if a.keep_images else out/'current.ppm'; send('screenshot '+json.dumps(str(path),ensure_ascii=False)); raw=path.read_bytes().split(b'\n',3)[3]; assert len(raw)==256*384*3
            r['upper']=hashlib.sha256(raw[:256*192*3]).hexdigest();r['lower']=hashlib.sha256(raw[256*192*3:]).hexdigest()
        f.write(json.dumps(r)+'\n');f.flush()
    try:
        s=recv();assert s['frame']==98800;sample(s,False)
        for i in range(a.count):
            s=send('step 1');assert s['frame']==98801+i;sample(s,True)
        send('quit')
    finally:
        if proc.poll() is None:proc.terminate()
        proc.wait()

rows=[json.loads(s) for s in (out/'timing.jsonl').read_text(encoding='utf-8').splitlines()]
events=[]
for x,y in zip(rows,rows[1:]):
    diff=y['loop']-x['loop']
    if diff not in (0,1): raise RuntimeError('Cannot resolve main-loop counter delta: '+str(diff))
    if diff: events.append(y)
hist=collections.Counter(f"{x['ticks']}tick/{x['true_ms']}ms" for x in events)
gaps=[(a['frame'],b['frame']) for a,b in zip(events,events[1:])]
summary={'frames':len(rows)-1,'loop_events':len(events),'update_histogram':dict(hist),
         'sum_reported_ticks':sum(x['ticks'] for x in events),'sum_reported_true_ms':sum(x['true_ms'] for x in events),
         'abnormal_events':[{'frame':x['frame'],'ticks':x['ticks'],'true_ms':x['true_ms']} for x in events if (x['ticks'],x['true_ms'])!=(2,33)],
         'long_gaps':[{'from':a,'to':b,'gap':b-a} for a,b in gaps if b-a>2],
         'same_pixels_by_counter_change':dict(collections.Counter(str((a['upper']==b['upper'] and a['lower']==b['lower'],a['loop']!=b['loop'])) for a,b in zip(rows[1:],rows[2:]))),
         'fixture_sha256':hashlib.sha256(pathlib.Path(a.dst).read_bytes()).hexdigest()}
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))