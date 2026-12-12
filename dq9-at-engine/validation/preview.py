"""Render image-space evidence on actual captured frames (no truth required)."""
import argparse,json,pathlib
from PIL import Image,ImageDraw
def main():
    p=argparse.ArgumentParser();p.add_argument('frames',type=pathlib.Path);p.add_argument('observations',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
    rows=json.loads(a.observations.read_text(encoding='utf-8'));a.out.mkdir(parents=True,exist_ok=True)
    for r in rows:
        f=r['frame'];im=Image.open(a.frames/f'{f}.ppm').convert('RGB');d=ImageDraw.Draw(im)
        for i,g in enumerate(r['groups']):
            x,y,w,h=g['bbox'];y+=192;d.rectangle((x,y,x+w,y+h),outline='yellow' if i==0 else 'cyan',width=1);d.text((x,max(192,y-10)),str(g['species']),fill='yellow')
        im.save(a.out/f'{f}.png')
if __name__=='__main__':main()