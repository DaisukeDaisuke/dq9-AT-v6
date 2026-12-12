"""Find conditional positive observations that distinguish surviving histories.
No absence, visibility or access to hidden game state is assumed.
"""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path

from at_relation import advance, graph_id, set_bits
from node_y_view import rows


def candidates(result, minimum, limit):
    unique=set()
    for c in result["cases"]:
        if c["matches"]<minimum:
            continue
        for p in set_bits(c["path_mask"]):
            for i in set_bits(int(c["Z_mask_hex"],16)):
                z=result["lo"]+i
                unique.add((p,z,z+c["Y"],c["terminal"]))
                if len(unique)>limit:
                    raise ValueError("history limit exceeded, no subset was selected")
    return sorted(unique)


def probe(prefix, result, minimum=None, limit=4096):
    if result["graph_id"]!=graph_id(prefix) or not result["seeded"]:
        raise ValueError("graph/result mismatch")
    if minimum is None:
        minimum=len(result["observations"])-len(result.get("ignored_tracks",[]))
    histories=candidates(result,minimum,limit)
    if not histories:
        raise ValueError("no qualifying history")
    guards={}
    for row in rows(prefix,".classes.tsv"):
        bits=bytearray(32768)
        for span in filter(None,row["raw_intervals"].split(",")):
            l,h=map(int,span.split("-"))
            bits[l:h+1]=bytes([1])*(h-l+1)
        guards[row["shape"],row["class"]]=bits
    groups={}
    for r in rows(prefix,".groups.tsv"):
        pairs=[tuple(map(int,e.split(":"))) for e in
               r["entries(species:weight)"].strip(",").split(",")]
        groups[int(r["group"])]=[(i,sp) for i,(sp,w) in enumerate(pairs) for _ in range(w)]
    raw={}
    for _,z,at,_ in histories:
        state=advance(result["seed"],z)
        for k in range(1,at-z+1):
            state=(state*0x41c64e6d+0x3039)&0xffffffff
            raw[z,k]=(state>>16)&32767

    layer={0:list(range(len(histories)))}
    selected={}
    for f,edges in groupby(rows(prefix,".edges.tsv"),lambda e:int(e["end_frame"])):
        nxt=defaultdict(list)
        visited=set()
        for e in edges:
            u=int(e["parent"])
            if u not in layer:
                continue
            ps=int(e.get("paths",1))
            predicates=[]
            for token in filter(None,e["requests(y:shape:class:consumes:site)"].split(",")):
                k,s,c,_,_=token.split(":")
                predicates.append((int(k),guards[s,c]))
            for i in layer[u]:
                p,z,at,_=histories[i]
                if not ps&(1<<p) or int(e["end_Y"])>at-z:
                    continue
                if all(mask[raw[z,k]] for k,mask in predicates):
                    if i in visited:
                        raise ValueError("ambiguous forward path")
                    visited.add(i)
                    nxt[int(e["child"])].append(i)
        if len(visited)!=len(histories):
            raise ValueError(f"missing histories at {f}")
        selected.update(nxt)
        layer=nxt
    for v,indices in layer.items():
        if any(histories[i][3]!=v for i in indices):
            raise ValueError("terminal mismatch")

    # Exact support for a positive (frame, held node, species) predicate.
    # A history contributes once even if two actors satisfy that predicate.
    by_mask={}
    for f,nodes in groupby(rows(prefix,".nodes.tsv"),lambda r:int(r["frame"])):
        masks=defaultdict(int)
        for row in nodes:
            ids=selected.get(int(row["vertex"]))
            if not ids:
                continue
            for actor in filter(None,row["actors"].split(";")):
                _,node,_,_,_,sp,g,k,domain=actor.split(",")
                if int(sp)>=0:
                    raise ValueError("expected deferred species")
                wt=groups[int(g)]
                for i in ids:
                    r=raw[histories[i][1],int(k)]
                    entry,species=wt[int(len(wt)*((r-1)/32767.0))]
                    if not int(domain)&(1<<entry):
                        raise ValueError("invalid deferred domain")
                    masks[int(node),species]|=1<<i
        for (node,species),mask in masks.items():
            by_mask.setdefault(mask,dict(frame=f,node=node,species=species))

    all_bits=(1<<len(histories))-1
    def ats(mask):
        return sorted({histories[i][2] for i in set_bits(mask)})
    # Retain correlation until the final projection. Intersection of AT
    # sets would incorrectly combine different supports of the same AT.
    singles=[dict(**q,current_AT=ats(m),history_mask=hex(m)) for m,q in by_mask.items()
             if m!=all_bits]
    singles.sort(key=lambda r:(len(r["current_AT"]),r["frame"],r["node"]))
    return dict(certified=False,visibility_assumed=False,minimum_matches=minimum,
                histories=histories,current_AT=ats(all_bits),positive_tests=singles)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("graph","result","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--minimum",type=int)
    a=p.parse_args()
    data=probe(a.graph,json.loads(a.result.read_text(encoding="utf-8")),a.minimum)
    with a.out.open("x",encoding="utf-8") as out:
        json.dump(data,out,separators=(",",":"))
