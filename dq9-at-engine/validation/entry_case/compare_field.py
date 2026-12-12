"""Diagnostic ablation. Player coordinates and yaw are oracle measurements in every run."""
from pathlib import Path
import argparse
import csv
import json
import subprocess

def signed(n):
    return n if n < 2**31 else n-2**32

def schedule(row, mode, split):
    f = row['f']
    if f < 98848:
        return 0,0
    if mode == 'fixed':
        return (33,0) if f%2==0 else (0,33)
    if mode == 'phase':
        return (33,0) if f%2==split%2 and f>=98848+split%2 else (0,33)
    # Two schedules specific to this fixture, calibrated using measured zone timer increments.
    # No subsequent AT, actor or timer data is used to decide when to spawn.
    if f < split:
        return {98848:41,98851:25,98854:50,98859:29,98861:50}.get(f,0),0
    if f == split:
        return (27 if split==98862 else 43),0
    return (33,0) if (f-split)%2==0 else (0,33)

def run(a,path,mode,out):
    data = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
    z = data[79]['at']
    if data[79]['f'] != 98880 or len(data)<820:
        raise ValueError('Need full runs with intervention before 98880')
    split = next(x['f']-1 for x in data if 98861 < x['f'] < 98870 and x['changed_pixels']>500)
    if split not in (98862,98863):
        raise ValueError('Unmodeled entry')
    inputs = []
    for s in data:
        if s['encounter']:
            break
        sm,mm = schedule(s,mode,split)
        values = [s['f']-98800,*map(signed,s['player']),s['yaw'],sm,mm]
        inputs.append(' '.join(map(str,values)))
    proc = subprocess.run([a.exe,a.romdir,str(z)],input='\n'.join(inputs)+'\n',text=True,
                          encoding='utf-8',capture_output=True,check=True)
    answer = proc.stdout.splitlines()
    if len(answer)!=len(inputs):
        raise ValueError('Truncated engine run')
    first = {}
    for i,line in enumerate(answer):
        s = data[i]
        f,y,t,n,unsupported,actors,attempt,requests,positions = line.split('\t')
        if int(f)!=s['f']:
            raise ValueError('Frame mismatch')
        actor_set = sorted(tuple(map(int,p.split(':'))) for p in actors.split(',') if p)
        for key, diff in [('Y',int(f)>=98881 and int(y)!=s['at']-z),
                          ('timer',int(f)>=98848 and int(t)!=s['zone0_timer']),
                          ('node',int(f)>=98848 and int(n)!=s['node']),
                          ('actors',int(f)>=98881 and actor_set!=sorted((m[0],m[1]) for m in s['enemies'])),
                          ('unsupported',int(unsupported))]:
            if diff:
                first.setdefault(key,int(f))
    if a.traces:
        with (a.traces/(path.stem+'-'+mode+'.tsv')).open('x',encoding='utf-8') as detail:
            detail.write('frame\tY\ttimer\tnode\tunsupported\tslot_species\tattempt\trequests\tslot_xyz_state_node\n'+'\n'.join(answer)+'\n')
        if proc.stderr:
            with (a.traces/(path.stem+'-'+mode+'-99250.txt')).open('x',encoding='utf-8') as test:
                test.write(proc.stderr)
    out.writerow([path.stem,mode,z,split,f,*[first.get(k,'') for k in ('Y','timer','node','actors','unsupported')],
                  z+int(y),s['at']])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','romdir','runs','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--traces',type=Path)
    a=p.parse_args()
    a.exe=a.exe.resolve()
    if a.traces:
        a.traces.mkdir(parents=True,exist_ok=False)
    with a.out.open('x',encoding='utf-8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['case','clock','Z','split','end','first_Y_diff','first_timer_diff','first_node_diff',
                      'first_slot_species_diff','first_unsupported','model_end','v9_end'])
        for path in sorted(a.runs.glob('*.jsonl')):
            for mode in ('fixed','phase','calibrated'):
                run(a,path,mode,out)

if __name__=='__main__':
    main()
