from probe import *
from validation.prism.seeded_passage import *
from rom.rom_assets import Assets
from types import SimpleNamespace
from field_slide import witness,cut_widths
assets=Assets(rom);atlas=MapLoads(rom);maps=resources(rom,[20005,20006,7402]);motion=Motion(assets);rules=load_behaviours(rom);tape=Tape(SEEDS[RUNS['SaCQ']],50000);fields=pickle.load(open(out/'fields','rb'));model=Slide(tape,*maps[20006],rules,motion=motion,budget=16384)
for anchor in [48,64,80]:
 args=SimpleNamespace(short_touch=True,west_end=540,delta=[33],bias=[-64,0,64],tod=1,marker=3,fade=8,anchor=anchor,geometry='all')
 root=Support(((1<<20000)-1)<<605)
 for name,src,dest in [('F05','M03','F06'),('F06','F05','D04')]:
  entry,=[e for e in assets.entries[name] if e['source']==src];box=atlas.walk_edges[name+'>'+dest]['exit_box_q12'];model=Slide(tape,*maps[20005 if name=='F05' else 20006],rules,motion=motion,budget=16384)
  rows,info=leg(model,fields[name],assets,name,entry,root,box,args);print(anchor,name,info['final'],info['cuts'][-1]['states'])
  if name=='F05':root=handoff(model,rows,atlas.load('F06').draws)
 for bias,r in rows.items():
  w=start(model,entry);pending=[];contact=None;errs=[]
  for row in movement_samples(fields['F06'],True)[0]:
   t=w.step(model,row.f,row.angle if row.angle is not None else assets.dpad[0],bias if row.angle is not None else 0,None,None,0)
   if row.f<=1285: continue
   err=marker_error(row,w.xyz,assets.configs['F06']);errs.append(err or 0)
   pending.append(replace(t,generate=contact is None))
   if contact is None and all(lo<=x<=hi for x,(lo,hi) in zip(w.xyz,box)):contact=row.f;print('contact',bias,contact,w.xyz,max(errs));
   if contact and row.f>=contact+8:break
  for tail in [0,8]:
   ticks=pending[:contact-1285+tail] if contact else pending
   ends,_=model.join(r,ticks,ticks[-1].xyz,());print('end',tail,bias,contact,max(errs),[(d,list(numbers(b))) for (y,d),b in cut_widths(ends).items()]);
   for f,n in list(ends.items())[:3]:print(f.clock,[(a.born,a.state,f.ms-a.since) for a in f.actors],list(numbers(n.bits)))
