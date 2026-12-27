from pathlib import Path
import json,numpy as np
from PIL import Image,ImageFont,ImageDraw
w=Path.home()/'work'; d=Path(__file__).parent
def font(n,weight=500):
 f=ImageFont.truetype(str(w/'at-study/noto.ttf'),n);f.set_variation_by_axes([weight]);return f
F=font(18);S=font(16);B=font(20,650);H=font(26,720);fg='#edf4fc';dim='#b8c8db';accent='#70efda';alert='#ffcf6f'
def canvas(x,y):
 global im,g
 im=Image.new('RGB',(x,y),'#0d1622');g=ImageDraw.Draw(im)
def txt(x,y,s,f=F,c=fg):g.text((x,y),s,font=f,fill=c,anchor='lt')
canvas(1460,1800);txt(24,21,'画面端の8件   /   同一の追跡片で、色票の極大点は何に乗っているか',H);txt(24,65,'元動画を256×192に縮小して切り出し、3倍で表示。丸は対象の採用点（足元ではない）。点なしはその片の提案なし。',F,dim)
for j,t in enumerate(['−0.20 秒','−0.10 秒','矛盾した標本','＋0.10 秒']):txt(362+281*j,110,t,B,alert if j==2 else dim)
for m,(i,f,key,name,note) in enumerate([(10828,1068,'Qi6','とっしんこぞう','荷台の縁で点が左へ飛ぶ'),(11769,1254,'SaCQ','ウィングスネーク','胴体から翼へ移る'),(11921,1305,'xFM','マタンゴ','下端に笠だけ残る'),(10701,1152,'SaCQ','テンツク','左下に姿の一部が残る'),(6515,1314,'SaCQ','ウィングスネーク','胴の色はまだ追える'),(5856,1287,'Qi6','マタンゴ','左端でも笠と胴が見える'),(6817,1158,'xFM','マタンゴ','左端だが矛盾は奥行き'),(5138,768,'xFM','ガチャコッコ','下から進入。矛盾は左右')]):
 a=np.load(d/f'{i}.npy');js=json.loads((d/f'{i}-spots.json').read_text()); sp=js[str(f)][0];y=150+204*m
 txt(24,y+16,f'{key}   {i+f/30:.1f} 秒',B);txt(24,y+56,name);txt(24,y+92,note,S,dim);txt(24,y+133,'X : '+' → '.join(str(next((q['x'] for q in js.get(str(f+k),[]) if q['segment']==sp['segment']),'–')) for k in (-6,-3,0,3)),F,accent)
 for j,k in enumerate([-6,-3,0,3]):
  x=312+281*j; x0=21 if i==5138 else 0; y0=91 if i in (6817,5856) else 130
  pic=Image.fromarray(a[k+75,y0:y0+62,x0:x0+90,::-1]).resize((270,186),Image.Resampling.NEAREST);im.paste(pic,(x,y))
  if k==0:g.rectangle((x-2,y-2,x+271,y+187),outline=alert,width=2)
  for v in js.get(str(f+k),[]):
   if v['segment']!=sp['segment']:continue
   xx=x+1+(v['x']-x0)*3; yy=y+1+(v['y']-y0)*3
   for rad,col,th in [(9,'#142331',3),(8,accent,2)]:g.ellipse((xx-rad,yy-rad,xx+rad,yy+rad),outline=col,width=th)
im.save(w/'dq9-edge-review.png')
canvas(1320,866);txt(24,22,'xFM   /   矛盾した標本より前に、同じ姿がいつ見えていたか',H);txt(24,70,'枠はその個体に対応したモデル上の出生標本。映像時刻とゲーム更新の一致は仮説。',F,dim)
for j,(i,f,t,frames,born,note) in enumerate([(6817,1158,'6855.6秒のマタンゴ   /   左上の紫の笠',[1104,1110,1116,1119,1122,1128],1122,'f1110から薄い笠。f1119には濃い。位置を外して残る対応は f1122 出生のみ。'),(5138,768,'5163.6秒のガチャコッコと同時に映る、もみじこぞう   /   左から入る赤い葉',[717,720,723,726,729,732],726,'f720で検出開始。種の採用は f729。ガチャコッコの位置だけを外したとき、もみじこぞうの対応は f726 出生のみ。')]):
 a=np.load(d/f'{i}.npy');y=130+j*370;txt(24,y,t,B)
 for u,n in enumerate(frames):
  x=24+215*u;txt(x,y+46,f'f{n}   {i+n/30:.2f}秒',S,alert if n==born else dim);pic=Image.fromarray(a[n-f+75,:72,:68,::-1]).resize((204,216),Image.Resampling.NEAREST);im.paste(pic,(x,y+78))
  if n==born:g.rectangle((x-3,y+75,x+206,y+296),outline=alert,width=3)
 txt(24,y+315,note,F,dim)
im.save(w/'dq9-edge-timing.png')
