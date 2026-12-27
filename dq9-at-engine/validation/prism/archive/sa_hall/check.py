from probe import *
from validation.prism.first_hall import *
from validation.prism.seeded_passage import birth_support,bits_of
import pickle
fields=pickle.load(open(out/'fields','rb'));survey=Survey(rom,dev/'enc.json',dev);atlas=MapLoads(rom);rules=load_behaviours(rom);maps=resources(rom,[20005,20006]);
for s in fields['F06']:
 if s.f==1215:s.spots.append(dict(id=88,segment=1215,x=15,y=55,bound=[88]))
for margin in [48,64,80]:
 def tail(model,rows,walks,cut,box):
  print(margin,birth_support(rows,range(1,9)))
  return west_exit(model,rows,walks,cut,box,fields['F06'],survey.assets,8)
 opts=argparse.Namespace(lower=605,width=20000,west_end=540,bias=(-64,0,64),marker=3,delta=(33,),tod=1,fade=8,budget=16384,anchor=margin,geometry='all',short_touch=True,uncollected=False)
 r=solve(maps,atlas,rules,survey,KEY,fields,opts,continue_west=tail);print(margin,r.get('exit'),r['F06']['final']);print([p for p in r['F06']['cuts'][-1]['paths'] if p['A']==16129])
