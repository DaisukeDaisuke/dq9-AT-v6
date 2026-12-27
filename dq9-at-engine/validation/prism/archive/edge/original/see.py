from validation.prism.auto_passage import decode
from validation.prism.first_walk import Survey
from validation.prism.seeded_passage import RUNS
import cv2 as cv, numpy as np, json,sys
from pathlib import Path
root=Path.home(); dev=root/'work/phase'; out=Path(__file__).parent
cv.setNumThreads(1)
s=Survey(root/'tools/baserom_dqix_jpn.nds',dev/'enc.json',dev)
for key in sys.argv[1:]:
 video,=[p for p in root.glob('*.mp4') if p.stem.endswith('['+RUNS[key]+']')]
 for p in json.loads(Path(f'/tmp/dq9-auto/{key}-res.json').read_text())['passages']:
  if 'failed' not in p:continue
  fail=p['failed']; start,stop,_=p['window']; f=p[fail]['cuts'][-1][0]; d=json.loads(Path(f'/tmp/dq9-audit/{start}-final.json').read_text()); ob,=[o for o in d['observations'] if not o['only_this_position']]; x,y=ob['spot']; first=ob['segment']
  frames=decode(video,start,stop); tr,data=s.read(key,frames,read_player=False,selected=(fail,)); rows={a.f:a.spots for a in data[fail] if a.spots};assert [x,y] in [[b['x'],b['y']] for b in rows[f]]
  np.save(out/f'{start}.npy',frames[f-75:f+46,:,256:]); (out/f'{start}-spots.json').write_text(json.dumps(rows))
  print(start, f, 'segment delta',first-f,'counts',d['counts'],'nearest',d['nearest'],'traj',[(i-f,b['x'],b['y'],b['bound']) for i,r in rows.items() for b in r if b['segment']==first and abs(i-f)<=21],flush=True)
  imgs=[]
  for k in (-18,-12,-6,-3,0,3,6,12,18):
   a=frames[f+k,:,256:].copy(); a=cv.resize(a,None,fx=1.5,fy=1.5,interpolation=0); b=cv.copyMakeBorder(a,24,0,2,2,cv.BORDER_CONSTANT); cv.putText(b,f'{key} {start+f/30:.1f} {k:+}f   '+','.join('%d:%d'%(v['x'],v['y']) for v in rows.get(f+k,[])),(4,17),0,.50,(0,210,255) if k==0 else (240,240,240));imgs.append(b)
  cv.imwrite(str(out/f'{start}.png'),np.vstack([np.hstack(imgs[i:i+3]) for i in (0,3,6)]));del frames
