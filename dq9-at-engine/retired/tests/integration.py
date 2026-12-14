"""Run against freshly generated run directory. Invariants independent of truth."""
import argparse,csv,json,pathlib
def check(run):
    p=pathlib.Path(run);s=json.loads((p/'summary.json').read_text(encoding='utf-8'));seen=set();counts={};rng={};n=0
    params=json.loads((p/'parameters.json').read_text(encoding='utf-8'));seed=int(params['seed'],0);lo=params['lo'];hi=params['hi']
    def state(i):
        a=0x41c64e6d;b=0x3039;x=seed
        while i:
            if i&1:x=(a*x+b)&0xffffffff
            b=(a*b+b)&0xffffffff;a=(a*a)&0xffffffff;i>>=1
        return x
    with (p/'candidates.tsv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            z,y,a=map(int,(r['Z'],r['Y_model'],r['A_model']));k=(r['path'],z);assert k not in seen;seen.add(k);assert a==z+y and lo<=z<=hi and y>=0
            if a not in rng:rng[a]=state(a)
            assert int(r['state_model'])==rng[a];counts[r['path']]=counts.get(r['path'],0)+1;n+=1
    assert n==s['joint'] and len(counts)==s['paths'] and all(v==hi-lo+1 for v in counts.values()) and not s['certified'];print(f'PASS {n} correlated histories; no candidate silently removed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();check(a.run)