"""Regenerate omitted bulk screenshots using original capture metadata, not weights."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from restore_paths import ROOT, prepare
ROM_SHA='b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'
GROUPS=('dq9long','dq9newclips','dq9capclips','dq9scale-v9','dq9diagnose','dq9-195000-150s','dq9-98800-360s')
def jobs():
    for group in GROUPS:
        for p in sorted((ROOT/'tmp'/group).rglob('capture.json')):
            yield group,p.relative_to(ROOT),json.loads(p.read_text(encoding='utf-8'))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--list',action='store_true');p.add_argument('--all',action='store_true');p.add_argument('--group',action='append',choices=GROUPS);p.add_argument('--rom',type=Path);a=p.parse_args()
    if a.list:
        for g,d,m in jobs():print(g,d,m)
        return
    if not a.rom or not(a.all or a.group):p.error('Specify --rom and --all or --group')
    rom=a.rom.resolve();h=hashlib.sha256()
    with rom.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=ROM_SHA:raise ValueError('ROM SHA-256 differs from original experiment')
    work=prepare(copy_all=True);dstroot=work/'tmp';data=work/'mnt/data';movie=data/'story.dsm'
    game=dstroot/'dq9research/game.nds'
    if not game.exists():game.symlink_to(rom)
    for g,rel,m in jobs():
        if not a.all and g not in a.group:continue
        start=m['start'];n=m['count'];dd=work/rel.parent
        base=dstroot/('dq9research/states' if start in (78000,98800,185000) else 'dq9capstates')
        options=list(base.rglob(f'story-{start}.dst'))
        if len(options)!=1:raise RuntimeError(f'Missing/ambiguous checkpoint {start}: {options}')
        dst=options[0]
        if 'capture_stride' in m:
            stride=m['capture_stride'];target=dd/'screenshots'
            if target.exists() and all((target/f'{i}.ppm').is_file() for i in range(stride,n+1,stride)):continue
            exe=dstroot/'dq9research/emu/desmume/movie-native/dq9-movie'
            cmd=[sys.executable,str(data/'dq9_capacity/capture_screen.py'),str(exe),str(rom),str(movie),str(dst),str(dd.parent),str(n),'--stride',str(stride)]
        else:
            if all((dd/f'frame-{i:06}.ppm').is_file() for i in range(start+1,start+n+1)):continue
            exe=dstroot/'dq9v9/desmume/movie-native/dq9-movie'
            cmd=[sys.executable,str(data/'dq9_dynamic_scale/capture_v9.py'),str(exe),str(rom),str(movie),str(dst),str(dd),str(n)]
        print('REGENERATE',rel.parent,start,n,flush=True);subprocess.run(cmd,check=True)
if __name__=='__main__':main()