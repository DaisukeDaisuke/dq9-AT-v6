from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
w=Path.home()/'work';s=Path('/tmp/dq9-edge.L7JD81');im=Image.new('RGB',(1380,1250),'#101b2c');g=ImageDraw.Draw(im)
def txt(x,y,text,size=19,colour='#f0f6ff',weight=500):
 f=ImageFont.truetype(str(w/'at-study/noto.ttf'),size);f.set_variation_by_axes([weight]);g.text((x,y),text,colour,f,anchor='lt')
txt(22,20,'端の敵を読む前に、DAG は何を予測していたか',29,weight=700);txt(22,66,'SaCQ：1枚目までで軌跡を選び、直近の入力を維持すると仮定。各行の f は切り出し先頭から 30 Hz。',18,'#b7cbe5')
for j,(i,f,ks,title,notes) in enumerate([(6515,1314,[1272,1274,1290,1302],'SaCQ  /  左奥で次の出生。種の候補は、手前の個体と分けて照合する。',['ここまでで予測','全枝で出生済み（仮説）','上端の木に青い翼','上の像に {88,145}']),(10701,1152,[1110,1119,1125,1134],'SaCQ  /  既にいるテンツクと、上から入る別のテンツク。',['ここまでで予測','上端に別のピンク','左上の木に一部重なる','上の像に {51}']),(6817,1158,[1137,1146,1155,1188],'xFM  /  左のマタンゴと、木の奥に現れる別個体。対応の事後検査。',['マタンゴの初回採用','上端に別の像','両方がまだ見える','上の像に {51}'])]):
 a=np.load(s/f'{i}.npy');y=115+377*j;txt(22,y,title,21,'#77ecd9',650)
 for l,k in enumerate(ks):
  x=22+336*l;txt(x,y+38,f'f{k}   /   {i+k/30:.2f} 秒',17,'#bad1e9');img=Image.fromarray(a[k-f+75,:,:,::-1]);im.paste(img.resize((328,246),Image.Resampling.NEAREST),(x,y+65));txt(x,y+326,notes[l],18)
im.save(w/'dq9-edge-predictions.png')
