"""Prepare an editable tree for the last analytic detector/adapter fit.

The original snapshots are immutable. This command does not fit any weights.
Capture only frames used by the original human-labelled train/cal/test sets.
The prerequisite teacher-rebuild output must have passed restore_teachers.py.
"""
import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from generate_onnx import generate
from restore_paths import ROOT, prepare
from restore_project_inputs import sha, ROM_SHA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rom', type=Path, required=True)
    p.add_argument('--teachers', type=Path, required=True)
    p.add_argument('--out', type=Path, default=ROOT/'editable-fit')
    a = p.parse_args()
    rom = a.rom.resolve()
    if sha(rom) != ROM_SHA:
        raise ValueError('ROM mismatch')
    work = a.out.resolve()
    if work == ROOT or work.is_relative_to(ROOT/'mnt') or work.is_relative_to(ROOT/'tmp'):
        raise ValueError('Refusing to modify the source snapshot')
    teachers = a.teachers.resolve()
    banks = json.loads((ROOT/'bank_inventory.json').read_text(encoding='utf-8'))
    for rel, record in banks.items():
        if sha(teachers/'banks'/Path(rel).name) != record['sha256']:
            raise ValueError(f'Teacher mismatch: {rel}')
    prepare(copy_all=True, work_dir=work)
    generate(ROOT, work)
    for rel in banks:
        dst = work/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(teachers/'banks'/Path(rel).name, dst)
    for name in ('dq9clipatlas', 'dq9lightingatlas'):
        dst = work/'tmp'/name
        if not dst.exists():
            dst.symlink_to(teachers/'work/tmp'/name, target_is_directory=True)
    game = work/'tmp/dq9research/game.nds'
    if not game.exists():
        game.symlink_to(rom)
    data = work/'mnt/data'
    labels = json.loads((data/'dq9_roi_repair/scale_labels.json').read_text(encoding='utf-8'))
    rows = labels['train'] + labels['cal'] + sum(labels['groups'].values(), [])
    requests = defaultdict(set)
    for row in rows:
        s, f = row['seq'], row['frame']
        requests[s].update(max(s+1, f-d) for d in (0, 10, 20))
    exe = work/'tmp/dq9v9/desmume/movie-native/dq9-movie'
    movie = data/'story.dsm'
    for start, wanted in sorted(requests.items()):
        if start == 195000:
            folder = work/'tmp/dq9-195000-150s'
        elif start in (160000, 190000):
            folder = work/f'tmp/dq9diagnose/{start}'
        elif start in (78000, 98800):
            folder = work/f'tmp/dq9scale-v9/{start}'
        else:
            raise ValueError(f'Unexpected original fit sequence {start}')
        dstroot = work/'tmp'/('dq9research/states' if start in (78000,98800) else 'dq9capstates')
        ds = list(dstroot.rglob(f'story-{start}.dst'))
        if len(ds) != 1:
            raise ValueError(f'Expected one DST: {ds}')
        dst = ds[0]
        folder.mkdir(parents=True, exist_ok=True)
        m = Path(str(dst)+'.meta').read_text(encoding='utf-8').split()
        cmd = [str(exe),str(rom),str(movie),'--restore',str(dst),'--allow-crc-mismatch']
        if m[4]=='1': cmd += ['--seed',m[5]]
        with (folder/'sparse-capture.log').open('w', encoding='utf-8') as err:
            proc = subprocess.Popen(cmd,cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8')
            def recv():
                while True:
                    line = proc.stdout.readline()
                    if not line: raise RuntimeError('Emulator stopped')
                    if line.startswith('{'):
                        result = json.loads(line)
                        if not result.get('ok'): raise RuntimeError(result)
                        return result
            def send(s):
                proc.stdin.write(s+'\n');proc.stdin.flush();return recv()
            try:
                assert recv()['frame']==start
                send('render 1');cur=start
                for f in sorted(wanted):
                    while cur < f:
                        n=min(600,f-cur);r=send(f'step {n}');cur+=n
                        assert r['frame']==r['renderedFrame']==cur
                    target=folder/f'frame-{f:06}.ppm'
                    if not target.exists(): send(f'screenshot "{target}"')
                send('quit')
            finally:
                if proc.poll() is None: proc.terminate()
                proc.wait()
        print(f'{start}: {len(wanted)} labelled/history frames ready',flush=True)
    print('Editable fit tree:',work,flush=True)
    print('Run scale_repair.py and adapt_species.py in',data/'dq9_roi_repair',flush=True)

if __name__ == '__main__': main()