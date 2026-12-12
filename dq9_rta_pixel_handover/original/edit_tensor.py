"""Inspect/extract/replace initializer tensors in a generated ONNX (not in-place)."""
import argparse
import json
from pathlib import Path
import numpy as np
from generate_onnx import transform, sha

TYPES={1:'<f4',7:'<i8',9:'?',11:'<f8',6:'<i4',2:'u1',3:'i1',10:'<f2'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--tensor')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--extract',type=Path)
    mode.add_argument('--replace',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args();old=a.model.read_bytes();info=[];hits=0
    if (a.extract or a.replace) and not a.tensor:p.error('Specify --tensor')
    if a.replace and (not a.out or a.out.resolve()==a.model.resolve() or a.out.exists()):
        p.error('Specify a new --out path; original is never overwritten')
    def visit(i,name,dims,dtype,raw):
        nonlocal hits
        if a.tensor and name!=a.tensor:return raw
        info.append(dict(name=name,shape=dims,dtype=dtype,bytes=len(raw),sha256=sha(raw)))
        hits+=1
        if a.extract or a.replace:
            v=np.frombuffer(raw,dtype=TYPES[dtype]).reshape(dims)
            if a.extract:
                with a.extract.open('xb') as f:np.save(f,v,allow_pickle=False)
            if a.replace:
                w=np.load(a.replace,allow_pickle=False)
                if v.shape!=w.shape or v.dtype!=w.dtype:raise ValueError('Shape/dtype mismatch')
                return w.tobytes(order='C')
        return raw
    new=transform(old,visit)
    if a.tensor and hits!=1:raise ValueError(f'Tensor match count: {hits}')
    if a.replace:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open('xb') as f:f.write(new)
    print(json.dumps(dict(input_sha256=sha(old),output_sha256=sha(new),tensors=info),indent=2))

if __name__=='__main__':main()