"""Compare every (finite path, frame, Z) with independent concrete output."""
import argparse
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pose_region_view import evaluate
from node_y_view import read_graph, rows


def compare(prefix, concrete, seed, lo, hi):
    result=evaluate(prefix,[],seed,lo,hi)
    end,vertices,_,_=read_graph(prefix)
    meta,=rows(prefix,".meta.tsv")
    count=int(meta.get("path_count",1))
    n=hi-lo+1
    expected=np.full((count,end,n),-1,dtype=np.int32)
    for _,u,v,k,nk,mask in result["supported_edges"]:
        f,y,_=vertices[v]
        bits=np.unpackbits(np.frombuffer(int(mask,16).to_bytes((n+7)//8,"little"),dtype=np.uint8),
                           bitorder="little")[:n].astype(bool)
        a=expected[k[0],f-1]
        if np.any((a[bits]!=-1)&(a[bits]!=y)):
            raise ValueError("nonexclusive Y within one fixed path")
        a[bits]=y
    actual=np.fromfile(concrete,dtype=np.uint32).reshape(expected.shape)
    missing=int(np.count_nonzero(expected<0))
    mismatch=int(np.count_nonzero(actual!=expected))
    print(dict(checks=actual.size,missing=missing,mismatch=mismatch))
    if missing or mismatch:
        raise ValueError("concrete comparison failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix",type=Path);p.add_argument("concrete",type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--lo",type=int,default=0);p.add_argument("--hi",type=int,default=5000)
    a=p.parse_args()
    compare(a.prefix,a.concrete,a.seed,a.lo,a.hi)