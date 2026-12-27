from validation.prism.seeded_passage import *
from validation.prism.first_walk import ray,direction
import pickle,subprocess,numpy as np
base=Path.home();rom=base/'tools/baserom_dqix_jpn.nds';dev=base/'work/phase';out=Path('/tmp/sa-hall');cv.setNumThreads(1)
if __name__=='__main__':
 survey=Survey(rom,dev/'enc.json',dev);video,=base.glob('*SaCQ*.mp4')
 cmd=['ffmpeg','-v','error','-ss','5313','-threads','3','-i',str(video),'-t','82','-an','-vf','crop=1920:720:0:0,scale=512:192:flags=area,fps=30','-pix_fmt','bgr24','-f','rawvideo',str(out/'frame.bin'),'-y'];subprocess.run(cmd,check=True)
 frames=np.memmap(out/'frame.bin','uint8','r').reshape(-1,192,512,3)
 transitions,fields=survey.read('SaCQ',frames[:1440]);print(transitions,flush=True);pickle.dump(fields,open(out/'fields','wb'))
 for k,v in fields.items():print(k,v[0].f,v[-1].f)
 for s in fields['F06']:
  if s.f>=1285 and ((s.f%5==0) or s.spots):print(s)
 for f in range(1380,len(frames)):
  top,b=frames[f,:,:256],frames[f,:,256:];r=ray(b);o=direction(b)
  if f%3==0:
   key,m=survey.reader.locate(top,b,right_edge=RIGHT_EDGE);print(f,round(5313+f/30,3),key,m,r,o,int(b.mean()))
