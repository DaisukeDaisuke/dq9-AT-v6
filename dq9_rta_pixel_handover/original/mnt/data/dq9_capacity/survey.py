"""Survey actual later movie segments with v8; only pixel captures."""
import pathlib,subprocess,json,time,sys
from PIL import Image,ImageDraw
exe=pathlib.Path('/tmp/dq9research/emu/desmume/movie-native/dq9-movie');rom='/tmp/dq9research/game.nds';movie='/mnt/data/story.dsm';dst=pathlib.Path('/tmp/dq9capstates/story-checkpoints-v8/story-200000.dst');meta=pathlib.Path(str(dst)+'.meta').read_text().split();root=pathlib.Path('/tmp/dq9survey');root.mkdir(exist_ok=True);targets=[202000,204000,206000,208000,210000,212000,214000,216000,218000,220000,222000,224000,226000,228000,230000,232000,234000,236000,238000,240000,242000,244000,246000,248000,250000,252000,254000,256000,258000,260000,262000,264000,266000,268000,270000]
cmd=[str(exe),rom,movie,'--restore',str(dst),'--allow-crc-mismatch']
if meta[4]=='1':cmd+=['--seed',meta[5]]
with (root/'stderr').open('w') as e:
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=e,text=True,bufsize=1,cwd=root)
 def recv():
  while True:
   l=p.stdout.readline()
   if not l:raise RuntimeError('exit')
   if l.startswith('{'):
    x=json.loads(l)
    if x.get('ok') is False:raise RuntimeError(x)
    return x
 def send(s):p.stdin.write(s+'\n');p.stdin.flush();return recv()
 now=recv()['frame'];t=time.perf_counter()
 try:
  for f in targets:
   while now<f-1:
    n=min(600,f-1-now);now=send(f'step {n}')['frame']
   now=send('step 1')['frame'];send('screenshot '+str(root/f'{f}.ppm'));print(f,time.perf_counter()-t,flush=True)
   # Save checkpoint so positive scenes can be replayed per frame independently.
   send('save '+str(root/f'{f}.dst'))
  send('quit')
 finally:
  if p.poll() is None:p.terminate()
  p.wait()