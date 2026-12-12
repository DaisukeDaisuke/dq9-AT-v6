"""Compare per-path, per-Z current consumption and best joint match count."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def expand(d, paths):
    if d["status"] != "FINITE_DOMAIN" or d["lo"] != 0 or not d["seeded"]:
        raise ValueError("expected complete seeded results starting at zero")
    n = d["hi"]+1
    expected = np.full((paths,n,2),-1,dtype=np.int64)
    for c in d["cases"]:
        zs = int(c["Z_mask_hex"],16)
        indices = np.flatnonzero(np.unpackbits(np.frombuffer(
            zs.to_bytes((n+7)//8,"little"),dtype=np.uint8),bitorder="little"))
        for p in range(paths):
            if not c["path_mask"] & (1<<p):
                continue
            y = expected[p,indices,0]
            if np.any((y >= 0) & (y != c["Y"])):
                raise AssertionError("contradictory terminal Y")
            expected[p,indices,0] = c["Y"]
            expected[p,indices,1] = np.maximum(expected[p,indices,1],c["matches"])
    if np.any(expected<0):
        raise AssertionError("missing path or Z")
    return expected.reshape(-1,2)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("exe",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("results",nargs="+",type=Path)
    a=p.parse_args()
    manifest=a.build/"paths/manifest.tsv"
    paths=len(manifest.read_text(encoding="utf-8").splitlines())
    data=[json.loads(r.read_text(encoding="utf-8")) for r in a.results]
    with tempfile.TemporaryDirectory() as temp:
        hits=Path(temp)/"hits.tsv"
        output=Path(temp)/"out"
        with hits.open("w",encoding="utf-8") as f:
            for i,d in enumerate(data):
                if not d["observations"]:
                    raise ValueError("no tracks to verify")
                for j,track in enumerate(d["observations"]):
                    for h in track:
                        print(i,j,h["frame"],h["species"],*h["dx"],file=f)
        subprocess.run([a.exe.resolve(),a.build/"rom",manifest,str(a.seed),
                        str(data[0]["hi"]),hits,output],check=True)
        truth=np.loadtxt(output,dtype=np.int64,ndmin=2)
        for i,d in enumerate(data):
            expected=expand(d,paths)
            np.testing.assert_array_equal(expected,truth[:,[0,i+1]])
            print(a.results[i],len(expected),"PASS")


if __name__=="__main__":
    main()
