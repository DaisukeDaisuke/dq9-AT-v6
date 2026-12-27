from collections import defaultdict
import gzip,pickle,sys,glob
from pathlib import Path
def load(p):return pickle.load(gzip.open(p,'rb'))
def actors(d,sp):
 for (i,actors,ages),mask in d.items():
  for r,age in zip(actors,ages):
   for (g,s),m in sp.items():
    if g==r[2] and (valid:=mask&(m<<age)):yield i,r,s,valid
if __name__=='__main__':
 for arg in sys.argv[1:]:
  for p in sorted(glob.glob(arg)):
   prev,bits,d,sp=load(p);print(p,prev,bits.bit_count(),len(d)); by=defaultdict(lambda:defaultdict(int));coord=defaultdict(set)
   for i,r,s,valid in actors(d,sp):
    born,b,g,h,x,y,z,seen,tracks,state=r;key=(b,tracks,born>prev);coord[key].add((x/4096,z/4096,born));by[key][s]|=valid
   for key,c in sorted(by.items()):
    print(key,' '.join(str((round(min(l),2),round(max(l),2))) for l in zip(*coord[key])),{s:m.bit_count() for s,m in sorted(c.items())})
