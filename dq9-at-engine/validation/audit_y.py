"""Evaluate all finite pose hypotheses against held-out v9 consumption logs.
This is diagnostic. None of these selections becomes an inference input.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("logs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--paths",type=int,default=15)
    p.add_argument("--hi",type=int,default=5000)
    args=p.parse_args()
    y=np.memmap(args.reference,dtype="<u4",mode="r",shape=(args.paths,820,args.hi+1))
    rows=[]
    for line in args.logs.read_text(encoding="utf-8").splitlines():
        entry=json.loads(line)
        z=entry["Z"]
        oracle=np.full(821,-1,dtype=np.int64)
        for frame,at in entry["changes"]:
            oracle[frame-98800:]=at-z
        if np.any(oracle[81:]<0):
            raise ValueError("invalid v9 log")
        failed=y[:,80:,z]!=oracle[81:]
        first=[int(np.flatnonzero(f)[0])+98881 if f.any() else None for f in failed]
        rows.append(dict(Z=z,shift_frame=entry["shift_frame"],AT_99620=int(z+oracle[-1]),
                         first_mismatch=first,all_frames_match=[i for i,f in enumerate(first) if f is None],
                         model_AT_99620=(z+y[:,-1,z]).tolist()))
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(rows,f,indent=2)
    for origin in sorted({r["shift_frame"] for r in rows}):
        group=[r for r in rows if r["shift_frame"]==origin]
        print(origin,len(group),"no exact path",[r["Z"] for r in group if not r["all_frames_match"]])


if __name__=="__main__":
    main()
