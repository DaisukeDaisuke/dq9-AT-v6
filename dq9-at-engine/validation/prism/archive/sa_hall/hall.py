from probe import *
from validation.prism.seeded_passage import *
from rom.rom_assets import Assets
from player.movement import State
from field_slide import witness
from collections import Counter
from live import Route
assets=Assets(rom);tape=Tape(SEEDS[RUNS['SaCQ']],25000);motion=Motion(assets);model=Slide(tape,*resources(rom,[7402])[7402],load_behaviours(rom),motion=motion,budget=16384);entry=assets.entries['D04M02'][0];frames=np.memmap(out/'frame.bin','uint8','r').reshape(-1,192,512,3);reader=Route(assets,load_font(rom))
marks={f:reader.locate(frames[f,:,:256],frames[f,:,256:],right_edge=RIGHT_EDGE)[1] for f in range(1884,2173,3)}
def sim(cuts):
 s=State(0,65536,12867,0);cost=0;errors=[]; idx=-1
 for f in range(1870,2173):
  if idx+1<len(cuts) and f==cuts[idx+1]+1:idx+=1
  s=motion.step(s,None if idx<0 else assets.dpad[[0,4,2,4,0,4,0][idx]],2)
  if f in marks:
   e=[(v-(lo+hi)/2)/2048 for v,(lo,hi) in zip([s.x,s.z],marks[f])];cost+=sum(a*a for a in e);errors.append((f,*[round(a,1) for a in e]))
 return cost,errors
cuts=[1879,1926,1963,2023,2068,2109,2116]
for _ in range(10):
 for i in range(len(cuts)):
  best=min(range(max(cuts[i]-6,cuts[i-1]+1 if i else 1871),min(cuts[i]+7,cuts[i+1] if i<6 else 2170)),key=lambda t:sim(cuts[:i]+[t]+cuts[i+1:])[0]);cuts[i]=best
 print(cuts,sim(cuts)[0])
print(sim(cuts)[1]);
w=start(model,entry);ticks=[]
for f in range(cuts[0],2173):
 i=sum(c<=f for c in cuts)-1;t=w.step(model,f,assets.dpad[[0,4,2,4,0,4,0][i]],0,None,None,0);ticks.append(t)
 if f%10==0:print(f,[round(x/4096,2) for x in w.xyz],t.home)
zlist=[4022,5080,5097,6800,6817,16185];root=Support(sum(1<<z for z in zlist));cells=clock_cells(model.groups,[33]*len(ticks));print(cells)
parents={Field(clock=lo):root for lo,hi in cells};ends,_=model.join(parents,ticks,ticks[-1].xyz,());print(len(ends));
for f,n in list(ends.items())[:16]:
 for a in numbers(n.bits):
  z,bs=witness(n,a);print(z,[(b.born,B,B-z,b.birth,[round(x/4096,1) for x in b.pos],next(s for s,wt in model.groups[0]['entries'] if model.species[30,s]>>B&1)) for b,B in bs])
