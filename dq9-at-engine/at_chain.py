"""Join independently solved field epochs across an uncertain number of draws.
A transition joins individual cases, never the independent projections of Z and Y.
"""
import argparse
import json
from pathlib import Path

from at_relation import set_bits


def span(bits, width):
    """Union bits << d for d in 0..width, clipped by caller at the next window."""
    covered=1
    while covered<=width:
        add=min(covered,width+1-covered)
        bits |= bits<<add
        covered+=add
    return bits


def chain(before, after, *, reentry=False, dmin=0, dmax=None):
    if dmin<0 or (dmax is not None and dmax<dmin):
        raise ValueError("invalid transition consumption")
    for record in (before,after):
        if record.get("status")!="FINITE_DOMAIN" or not record.get("seeded"):
            raise ValueError("need two complete seeded relations")
    if before["seed"]!=after["seed"]:
        raise ValueError("seed mismatch")
    info=dict(certified=False,same_lcg_assumed=True,dmin=dmin,dmax=dmax,
              first_graph=before["graph_id"],second_graph=after["graph_id"])
    if not reentry:
        return dict(info,status="UNRESOLVED_CONTINUATION",
                    reason="blackout alone cannot clear actors, occupancy and clocks",
                    retained=before)
    lo,hi=after["lo"],after["hi"]
    width=hi-lo+1
    # One range per predecessor AT. Its path, terminal, score, Z and Y
    # remain recoverable from predecessor case IDs and the original relation.
    origins={}
    for i,c in enumerate(before["cases"]):
        for j in set_bits(int(c["Z_mask_hex"],16)):
            a=before["lo"]+j+c["Y"]
            origins.setdefault(a,[]).append(i)
    reachable=0
    outside=False
    links=[]
    for a,ids in sorted(origins.items()):
        left=a+dmin
        right=None if dmax is None else a+dmax
        outside |= left<lo or right is None or right>hi
        l=max(left,lo)
        r=hi if right is None else min(hi,right)
        if r>=l:
            reachable |= span(1<<(l-lo),r-l)
        links.append(dict(A=a,before_cases=ids,Z_range=[left,right]))
    cases=[]
    current=0
    for i,c in enumerate(after["cases"]):
        common=int(c["Z_mask_hex"],16)&reachable
        if common:
            cases.append(dict(c,after_case=i,Z_mask_hex=hex(common)))
            current |= common<<c["Y"]
    return dict(info,status="UNRESOLVED_WINDOW" if outside else "FINITE_DOMAIN",
                assumed_new_entry=True,predecessors=links,cases=cases,lo=lo,hi=hi,
                current_AT=[lo+x for x in set_bits(current)],
                distinct_A=current.bit_count(),seed=after["seed"],seeded=True,
                graph_id=after["graph_id"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--assume-reentry",action="store_true")
    p.add_argument("--dmin",type=int,default=0)
    p.add_argument("--dmax",type=int)
    a=p.parse_args()
    data=chain(json.loads(a.before.read_text(encoding="utf-8")),
               json.loads(a.after.read_text(encoding="utf-8")),
               reentry=a.assume_reentry,dmin=a.dmin,dmax=a.dmax)
    with a.out.open("x",encoding="utf-8") as out:
        json.dump(data,out,separators=(",",":"))
    print(data["status"],data.get("distinct_A"))
