"""Reproduce original ROM-derived teacher banks without fitting weights.

Rendering every species preserves original lighting RNG order. Existing source
and atlas files are left unchanged. Background patches are regenerated from the
original Project movie and checkpoint, with the preserved visual labels.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from restore_paths import ROOT, prepare

ROM_SHA = 'b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'
ATLAS = ('tmp/dq9clipatlas', 'tmp/dq9lightingatlas')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=ROOT/'teacher-rebuild')
    ap.add_argument('--reuse-rendered', action='store_true', help='Reuse previously rendered atlases in this output directory')
    ap.add_argument('--verify', action='store_true', help='Run reconstructed latest ONNX on the 4 real-image cases')
    a = ap.parse_args(); rom=a.rom.resolve(); out=a.out.resolve()
    if digest(rom) != ROM_SHA:
        raise ValueError('ROM SHA-256 differs from original JPN experiment')
    if out == ROOT or out.is_relative_to(ROOT/'mnt') or out.is_relative_to(ROOT/'tmp'):
        raise ValueError('Output must not overwrite preserved inputs')
    out.mkdir(parents=True, exist_ok=True)
    work = prepare(work_dir=out/'work', skip=ATLAS)
    renderer = work/'mnt/data/dq9_dynamic_teacher/renderer'
    start=time.monotonic(); jobs=[]
    for script, rel in zip(('atlas.py','lighting.py'), ATLAS):
        target=work/rel
        if a.reuse_rendered and (target/'meta.json').is_file():
            continue
        if target.exists() and any(target.iterdir()):
            raise ValueError(f'Refusing to overwrite existing atlas: {target}')
        target.mkdir(parents=True, exist_ok=True)
        log=(out/(script+'.log')).open('w',encoding='utf-8')
        # Preserve original triangle-strip winding for the historical unlit atlas.
        source=(work/'mnt/data/dq9_two_onnx/atlas.py') if script=='atlas.py' else renderer/script
        job=subprocess.Popen([sys.executable,str(source),str(rom),str(target)],stdout=log,stderr=subprocess.STDOUT)
        jobs.append((job,log,script))
    for job,log,script in jobs:
        rc=job.wait();log.close()
        if rc:raise RuntimeError(f'{script} failed; see {out}')
    atlas_inventory=json.loads((ROOT/'atlas_inventory.json').read_text(encoding='utf-8'))
    atlas_report={}
    for rel in ATLAS:
        name=Path(rel).name;original=atlas_inventory[name]['files'];folder=work/rel
        actual={p.name:digest(p) for p in folder.glob('*.npz')}
        different=sorted(k for k in set(actual)|set(original) if actual.get(k)!=original.get(k))
        atlas_report[name]=dict(files=len(actual),mismatch_count=len(different),mismatches=different)
        if different:raise RuntimeError(f'{name}: original atlas SHA-256 mismatch: {different[:20]}')
    print(json.dumps(atlas_report),flush=True)
    sys.path.insert(0,str(work/'mnt/data/dq9_dynamic_teacher'))
    os.environ['DQ9_PRIOR']=str(work/'mnt/data/dq9_lighting_nn')
    import verify
    import cv2
    cv2.setNumThreads(1)
    from restore_backgrounds import restore_backgrounds, EXPECTED
    bgpath=out/'backgrounds-seed482.npy'
    if bgpath.exists():
        if digest(bgpath)!=EXPECTED:raise ValueError('Existing background SHA-256 mismatch')
        bg=np.load(bgpath,allow_pickle=False)
    else:
        bg=restore_backgrounds(rom,work,bgpath)
    bank_dir=out/'banks';bank_dir.mkdir(exist_ok=True)
    result=[]
    inventory=json.loads((ROOT/'bank_inventory.json').read_text(encoding='utf-8'))
    for rel,meta in sorted(inventory.items()):
        if not rel.startswith('mnt/data/dq9_dynamic_scale/'):continue
        ids=np.array(meta['ids'],np.int64);x,v=verify.bank(ids,bg,482)
        xx=(x[v]*255+.5).astype(np.uint8)
        name=Path(rel).name;target=bank_dir/name
        if not target.exists():np.savez_compressed(target,x=xx,valid=v,ids=ids)
        actual=digest(target);same=actual==meta['sha256']
        if not same:raise RuntimeError(f'{name}: original SHA-256 mismatch')
        # Both historically required directory placements; use exact bytes.
        import shutil
        for location,record in inventory.items():
            if Path(location).name==name:
                assert record['sha256']==actual
                p=work/location;p.parent.mkdir(parents=True,exist_ok=True)
                if p.exists():
                    if digest(p)!=actual:raise RuntimeError(f'Existing bank differs: {p}')
                else:shutil.copy2(target,p)
        row=dict(bank=name,teacher_count=int(v.sum()),ids=ids.tolist(),array_equal=same,
                 original_sha256=meta['sha256'],regenerated_sha256=actual)
        result.append(row);print(json.dumps(row),flush=True)
    report=dict(rom_sha256=ROM_SHA,seconds=time.monotonic()-start,banks=result,atlas=atlas_report)
    (out/'teacher_rebuild_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not all(x['array_equal'] for x in result):
        raise RuntimeError('Rebuilt teachers differ from preserved banks; original banks remain available')
    if a.verify:
        from restore_fixture_frames import capture_fixtures
        fixtures=out/'fixtures';capture_fixtures(rom,fixtures)
        env=dict(os.environ)
        with (out/'verification.json').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(ROOT/'verify_latest.py'),'--bank-dir',str(bank_dir),'--fixture-root',str(fixtures)],env=env,stdout=log,check=True)
    print('ROM teacher restoration complete',report['seconds'],flush=True)

if __name__=='__main__': main()