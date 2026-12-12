"""Run the preserved latest graphs against original NPZs and real v9 pixels."""
from pathlib import Path
import sys, os, json, hashlib
import numpy as np
import cv2
from restore_paths import ROOT, prepare
from generate_onnx import generate

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--bank-dir',type=Path);ap.add_argument('--fixture-root',type=Path);args_cli=ap.parse_args()
    work=prepare(); data=work/'mnt/data'
    sys.path.insert(0,str(data/'dq9_size_debug'))
    import evaluate_sizes as e
    from size_probe import Runtime
    for m in (e,e.rf,sys.modules['evaluate_scale'],sys.modules['verify'],sys.modules['ort_native']):
        assert Path(m.__file__).resolve().is_relative_to(work),m.__file__
    out=ROOT/'generated'; generated=generate(ROOT,out)
    model=out/'mnt/data/dq9_roi_repair/repaired_fused.onnx'; raw=out/'mnt/data/dq9_roi_repair/repaired_raw_teacher.onnx'
    expected='11e47d3293fcb3878088e03a8681a0e070bd2d048f76fec4490c08dc1c5ecbcc'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==expected
    # Prohibit fallback to source-session project directories even when they
    # happen to exist on the same machine as this extracted ZIP.
    original_roots=('/mnt/data/dq9_', '/tmp/dq9', '/mnt/data/story.dsm')
    allowed=[ROOT]+[p.resolve() for p in (args_cli.bank_dir,args_cli.fixture_root) if p is not None]
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.chdir'):return
        if not args or isinstance(args[0],int):return
        p=os.fsdecode(args[0]); q=Path(p).absolute()
        if str(q).startswith(original_roots) and not any(q.is_relative_to(p) for p in allowed):
            raise RuntimeError(f'Forbidden original source path: {q}')
    sys.addaudithook(guard)
    B=e.banks() if args_cli.bank_dir is None else None
    R=Runtime(raw,2); C=Runtime(model,2)
    enc=Runtime(out/'mnt/data/dq9_dynamic_teacher/encoder.onnx',2)
    records=[]
    # Different maps, same original screenshots. No teacher generation or fitting.
    for name,folder,f in [('wollo','dq9-98800-360s',99170),('ruins','dq9-98800-360s',102750),('elafita','dq9-195000-150s',197070),('elafita','dq9-195000-150s',197350)]:
        path=(args_cli.fixture_root or work/'tmp')/folder
        ims=[]
        for n in (f-20,f-10,f):
            im=cv2.imread(str(path/f'frame-{n:06}.ppm'));assert im is not None and im.shape==(384,256,3)
            ims.append(im[192:,:,::-1].copy())
        a=np.load((args_cli.bank_dir or data/'dq9_dynamic_scale')/f'bank-{name}.npz');v=a['valid'];x=np.zeros((*v.shape,9,24,24),np.float32);x[v]=a['x'].astype(np.float32)/255
        ids=a['ids'];np.testing.assert_array_equal(ids,e.IDS[name]);assert int(v.sum())==len(a['x'])
        zz=e.teach(enc,x,v)
        if B is not None:
            vv,z=B[name];np.testing.assert_array_equal(v,vv);np.testing.assert_allclose(z,zz,atol=1e-6)
        args=dict(frames=e.rf.tensor(np.stack(ims)),threshold=np.array([-100],np.float32),**e.rf.st0(),teacher_valid=v,candidate_ids=ids)
        y=R.run(dict(args,teacher_frames=x),e.rf.FULL);q=C.run(dict(args,teacher_embedding=zz),e.rf.FULL)
        np.testing.assert_allclose(y['candidate_scores'],q['candidate_scores'],atol=4e-5);np.testing.assert_array_equal(y['species_id'],q['species_id']);np.testing.assert_allclose(y['boxes'],q['boxes'],atol=1e-5)
        ds=e.physical_policy([d for d in e.rf.convert(q) if e.rf.passgate(d,(.625,.11544733494520187))])
        if f==99170: assert any(d['species']==57 for d in ds),ds
        if f==102750: assert any(d['species']==30 for d in ds),ds
        if f==197070: assert len(ds)==1 and ds[0]['species']==142,ds
        if f==197350: assert not ds,ds
        records.append(dict(map=name,frame=f,teacher_count=int(v.sum()),ids=ids.tolist(),max_raw_cached_score_difference=float(np.max(np.abs(y['candidate_scores']-q['candidate_scores']))),detections=ds))
    libs=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'libonnxruntime.so' in line and line.split()[-1].startswith('/')})
    assert libs and all(not str(Path(p).resolve()).startswith(original_roots) or Path(p).resolve().is_relative_to(ROOT) for p in libs),libs
    R.close();C.close();enc.close()
    print(json.dumps(dict(onnxruntime=C.version,runtime_paths=libs,model_sha256=expected,generated=generated,checks=records,source_root=str(ROOT),original_path_guard=True),ensure_ascii=False,indent=2))

if __name__=='__main__': main()