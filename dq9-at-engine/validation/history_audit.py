"""Independent audit of entry-rooted reverse compatibility.

No import by run.py. 'oracle' constructs diagnostic world-coordinate
observations from newly captured truth; these must never be fed to production.
"""
import argparse,collections,csv,json,pathlib

def truth_rows(path):
    path=pathlib.Path(path)
    return (json.loads((path/'start.json').read_text(encoding='utf-8')),
            [json.loads(x) for x in (path/'positions.jsonl').read_text(encoding='utf-8').splitlines()])

def oracle(path,frames,tolerance,out):
    _,rows=truth_rows(path)
    if tolerance<0 or any(i<1 or i>len(rows) for i in frames):raise ValueError('invalid oracle parameters')
    with pathlib.Path(out).open('w',encoding='utf-8') as f:
        for i in sorted(set(frames)):
            for a in rows[i-1]['actors']['monsters']:
                x,y,z=[(v if v<2**31 else v-2**32)/4096 for v in a['xyzRaw']]
                f.write(f'R_{a["instance"]}\t{i}\t{a["species"]}\tworld_xz\t{x}\t{z}\t{tolerance}\n')

def audit(candidates,truth):
    start,rows=truth_rows(truth);z0=start['atDraws'];a0=rows[-1]['atDraws'];zs=collections.defaultdict(set);current=collections.defaultdict(set);counts=collections.Counter();true=[];all_z=set();all_a=set()
    with pathlib.Path(candidates).open(encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if int(r['frame'])!=len(rows):raise ValueError('truth/candidate window mismatch')
            z,a=int(r['Z']),int(r['A_model']);s=r['track_joint'];counts[s]+=1;zs[s].add(z);current[s].add(a);all_z.add(z);all_a.add(a)
            if z==z0 and a==a0 and s=='model_match':true.append(dict(path=r['path'],history=r['track_history']))
    possible=zs['model_match']|zs['unresolved'];possible_a=current['model_match']|current['unresolved']
    return dict(certified=False,Z=z0,A=a0,all_Z=len(all_z),all_model_A=len(all_a),joint_status=dict(counts),model_match_Z=len(zs['model_match']),model_match_A=len(current['model_match']),match_or_unresolved_Z=len(possible),match_or_unresolved_A=len(possible_a),truth_Z_in_model_match=z0 in zs['model_match'],truth_A_in_model_match=a0 in current['model_match'],true_joint_matches=true,unknown_non_entry_or_unsampled_history='not represented; cannot hard exclude')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    a=s.add_parser('oracle');a.add_argument('truth');a.add_argument('out');a.add_argument('--frames',type=int,nargs='+',required=True);a.add_argument('--tolerance',type=float,default=.5)
    a=s.add_parser('audit');a.add_argument('candidates');a.add_argument('truth');a=p.parse_args()
    if a.mode=='oracle':oracle(a.truth,a.frames,a.tolerance,a.out)
    else:print(json.dumps(audit(a.candidates,a.truth),ensure_ascii=False,indent=2))