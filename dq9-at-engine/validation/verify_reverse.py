"""Compare fixed F01 inverse queries to concrete support, bit per path and Z."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reverse_pose import reverse
from node_y_view import rows


def verify(graph, reference, seed, hi):
    meta, = rows(graph, ".meta.tsv")
    paths = int(meta.get("path_count", 1))
    end = int(meta["target_frame"])
    data = reference.read_bytes()
    if end not in (732,820) or len(data) != paths*(hi+1):
        raise ValueError("incompatible fixture or reference length")
    examples = ROOT/"validation"/"pose_examples"
    queries = [[[dict(frame=560,node=78,species=1)], [dict(frame=732,node=8,species=1)]]]
    for name in (["moomon"] if end==732 else ["moomon","right_slime","right_moomon"]):
        queries.append(json.loads((examples/(name+".json")).read_text(encoding="utf-8")))
    for bit, tracks in enumerate(queries):
        result = reverse(graph,tracks,seed,hi=hi,explain=True)
        if result["status"]!="FINITE_DOMAIN":
            raise RuntimeError(result["status"])
        got = [0]*paths
        for case in result["cases"]:
            for p in range(paths):
                if case["path_mask"] & (1<<p):
                    got[p] |= int(case["Z_mask_hex"],16)
        for p in range(paths):
            expected = int("".join("1" if b & (1<<bit) else "0"
                                    for b in data[p*(hi+1):(p+1)*(hi+1)][::-1]),2)
            if expected!=got[p]:
                raise AssertionError(f"bit {bit}, path {p}, {(expected^got[p]).bit_count()} mismatches")
        print(bit,"PASS",result["histories"],"histories",result["distinct_A"],"current ATs")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--seed",type=int,default=194290)
    p.add_argument("--hi",type=int,default=5000)
    a = p.parse_args()
    verify(a.graph,a.reference,a.seed,a.hi)
