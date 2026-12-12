"""Restore every directly edited experimental ONNX without ROM/video.

The saved tensors are content-deduplicated. Only the unchanged portions
of the original RBF initializers are read back from the original detector.
No numerical fit is performed in this restore path.
"""
import hashlib
import json
import subprocess
import sys
import numpy as np
from direct_basis_repair import P,S,SRC,graph,tensors,fields

def restore():
    meta=json.loads((P/'DIRECT_WEIGHT_INDEX.json').read_text(encoding='utf-8'))
    a=tensors(graph(P/SRC),fields)
    with np.load(P/'DIRECT_WEIGHT_PAYLOAD.npz',allow_pickle=False) as bank:
        for name,entry in meta.items():
            out={}
            for k,info in entry.items():
                v=bank[info['key']]
                if hashlib.sha256(v.tobytes()).hexdigest()!=info['sha256']:
                    raise RuntimeError('tensor hash mismatch')
                if info['kind']=='append':
                    orig=a[k]
                    if k.endswith('_W'):
                        n=orig.shape[1]-5
                        v=np.concatenate([orig[:,:n],v,orig[:,n:]],axis=1)
                    else:v=np.concatenate([orig,v])
                if hashlib.sha256(v.tobytes()).hexdigest()!=info['full_sha256']:
                    raise RuntimeError('reconstructed tensor mismatch')
                out[k]=v
            np.savez_compressed(P/name,**out)
    for script in ('direct_basis_repair.py','direct_projection_repair.py','direct_constrained_repair.py','direct_k64_diverse.py','direct_k64_fused_verify.py'):
        subprocess.run([sys.executable,script],cwd=P,check=True)
    from direct_projection_repair import export
    with np.load(P/'projection_null_0.005.npz',allow_pickle=False) as f:w=dict(f)
    for scales in ((16,),(32,),(64,),(16,32),(16,64),(32,64),(16,32,64)):
        weights={k:v.copy() for k,v in w.items()}
        for s in S:
            if s not in scales:weights[f'{s}_coeff'][:]=0
        export(P/SRC,P/('ablation_'+'_'.join(map(str,scales))+'.onnx'),weights,.5)
    n=0
    for line in (P/'DIRECT_MODEL_SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((P/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('model hash mismatch: '+name)
        n+=1
    print('Directly edited experimental ONNX SHA256:',n,'/',n)

if __name__=='__main__':restore()