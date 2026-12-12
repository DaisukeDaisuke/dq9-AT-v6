"""Evaluate a finite correlated pose/Y domain; preserve path, draw and track context.

Seedless guards intersect repeated raw indices along each history. Distinct
indices are independent until a seed is supplied (an upper approximation).
No input is a guest trace. Observations are hypotheses, not visibility truth.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from node_y_view import read_graph, rows

RAW_FULL = (1 << 32768) - 1


def evaluate(prefix, observations, seed=None, lo=0, hi=5000, budget=200000):
    end, vertices, groups, snapshots = read_graph(prefix)
    meta, = rows(prefix, ".meta.tsv")
    count = int(meta.get("path_count", 1))
    if not 1 <= count <= 64 or not 0 <= lo <= hi:
        raise ValueError("invalid domain")
    obs = defaultdict(list)
    for oi,o in enumerate(observations):
        if not 1 <= int(o["frame"]) <= end:
            raise ValueError("observation outside epoch")
        if not o.get("species") and not o.get("nodes") and "xz" not in o and not o.get("alternatives"):
            raise ValueError("empty observation")
        obs[int(o["frame"])].append(dict(o,observation_id=oi))
    if any(v not in snapshots for v, (f, _, _) in enumerate(vertices) if f in obs):
        raise ValueError("missing observation checkpoint")
    n = hi-lo+1 if seed is not None else 1
    full = (1 << n)-1
    classes = {}
    for r in rows(prefix, ".classes.tsv"):
        mask = 0
        for interval in filter(None, r["raw_intervals"].split(",")):
            a, b = map(int, interval.split("-"))
            mask |= ((1 << (b-a+1))-1) << a
        classes[int(r["shape"]), int(r["class"])] = mask
    raw = []
    if seed is not None:
        s = seed
        for i in range(hi+max(v[1] for v in vertices)+1):
            if i >= lo:
                raw.append((s >> 16) & 32767)
            s = (s*0x41c64e6d+0x3039)&0xffffffff

    @lru_cache(None)
    def zmask(k, bits):
        if bits == RAW_FULL:
            return full
        return int.from_bytes(bytes(sum(((bits >> raw[i+k])&1) << (i-j)
                       for i in range(j, min(n,j+8)))
                       for j in range(0,n,8)), "little")

    def constrain(domain, support, requirements):
        if seed is not None:
            for k, bits in requirements:
                support &= zmask(k,bits)
                if not support:
                    break
            return (), support
        d = dict(domain)
        for k,bits in requirements:
            val = d.get(k,RAW_FULL)&bits
            if not val:
                return (), 0
            if val != RAW_FULL:
                d[k] = val
        return tuple(sorted(d.items())), support

    @lru_cache(None)
    def species_bits(group, domain, wanted):
        allowed = [bool(domain&(1<<i)) and (not wanted or sp in wanted)
                   for i,(sp,wt) in enumerate(groups[group])]
        weighted = [ok for ok,(_,wt) in zip(allowed,groups[group]) for _ in range(wt)]
        b = bytearray(4096)
        for r in range(32768):
            idx = int(len(weighted)*((r-1)/32767.0))
            if 0 <= idx < len(weighted) and weighted[idx]:
                b[r//8] |= 1<<(r%8)
        return int.from_bytes(b,"little")

    def assign(actors, observations, bindings, domain, mask, score):
        # A repeated trusted track must refer to the same birth identity.
        # Untrusted detections may be omitted; no negative visibility guard.
        def walk(i, used, b, d, m, points, matches):
            if not m:
                return
            if i == len(observations):
                yield tuple(sorted(b.items())),d,m,points,tuple(matches)
                return
            o = observations[i]
            if o.get("optional", False):
                yield from walk(i+1,used,b,d,m,points,matches)
            name = o.get("track")
            for j,a in enumerate(actors):
                ident,node,birth,x,z,sp,g,k,dom = a
                if used&(1<<j) or name in b and b[name]!=ident:
                    continue
                if name is not None and any(t!=name and v==ident for t,v in b.items()):
                    continue
                for ai,alt in enumerate(o.get("alternatives",[{}])):
                    if not set(alt).issubset({"species","nodes","xz","radius","weight"}):
                        raise ValueError("invalid observation alternative")
                    w=dict(o,**alt)
                    wanted=tuple(sorted(set(w.get("species",[]))))
                    if w.get("nodes") and node not in w["nodes"]:continue
                    if "xz" in w and math.hypot(x-w["xz"][0],z-w["xz"][1])>w["radius"]:continue
                    if sp>=0 and wanted and sp not in wanted:continue
                    weight=float(w.get("weight",0))
                    if not math.isfinite(weight) or weight<0:raise ValueError("invalid weight")
                    nd,nm=constrain(d,m,[(k,species_bits(g,dom,wanted))] if sp<0 else [])
                    nb=dict(b)
                    if name is not None:nb[name]=ident
                    match=(o["observation_id"],ai,ident,node,birth,g,k)
                    yield from walk(i+1,used|(1<<j),nb,nd,nm,points+round(weight*1000000),matches+[match])
        yield from walk(0,0,dict(bindings),domain,mask,score,[])

    # Key: complete finite trajectory ID, raw conditions (if seedless),
    # trusted-track assignments. Edges always intersect the path mask.
    reach = [dict() for _ in vertices]
    reach[0] = {(p,(),(),0):full for p in range(count)}
    support_edges = []
    contexts = count
    for i,r in enumerate(rows(prefix,".edges.tsv")):
        u,v=int(r["parent"]),int(r["child"])
        if v<=u or vertices[u][0]>=vertices[v][0]:
            raise ValueError("invalid topology")
        paths=int(r.get("paths", (1<<count)-1))
        req=[]
        for token in filter(None,r["requests(y:shape:class:consumes:site)"].split(",")):
            k,s,c,_,_=token.split(":")
            req.append((int(k),classes[int(s),int(c)]))
        for key,m in reach[u].items():
            p,d,b,score=key
            if not paths&(1<<p):
                continue
            d,m=constrain(d,m,req)
            if not m:
                continue
            for nb,nd,nm,points,matches in assign(snapshots.get(v,[]),obs[vertices[v][0]],b,d,m,score):
                nk=(p,nd,nb,points)
                if nk not in reach[v]:
                    contexts+=1
                reach[v][nk]=reach[v].get(nk,0)|nm
                support_edges.append((i,u,key,v,nk,nm,matches))
        if contexts>budget or len(support_edges)>budget*8:
            return dict(certified=False,status="UNRESOLVED_LIMIT",unexpanded_edge=i,
                        unresolved_initial_AT=[lo,hi] if seed is not None else None)
    back=[dict() for _ in vertices]
    final=defaultdict(int)
    terminal=[]
    for v,(f,y,unsupported) in enumerate(vertices):
        if f!=end:
            continue
        for key,m in reach[v].items():
            back[v][key]=m
            final[y]|=m
            terminal.append((v,key,m))
    supported=[]
    for i,u,k,v,nk,m,matches in reversed(support_edges):
        m &= back[v].get(nk,0)
        if m:
            back[u][k]=back[u].get(k,0)|m
            supported.append((i,u,k[0],v,k,nk,m,matches))
    frames={}
    for f in sorted(set(obs)|{end,166,192,300,312}):
        if f>end:
            continue
        vs=[v for v in snapshots if vertices[v][0]==f and back[v]]
        frames[f]=dict(Y=sorted({vertices[v][1] for v in vs}),
                       nodes=sorted({tuple(sorted(a[1] for a in snapshots[v])) for v in vs}),
                       paths=sorted({k[0] for v in vs for k in back[v]}))
    joint=[]
    if seed is not None:
        for y,m in sorted(final.items()):
            while m:
                bit=m&-m;z=lo+bit.bit_length()-1
                joint.append([z,y,z+y]);m^=bit
    # Persist exact context relation with raw masks and per-Z support. Do not
    # use only unioned Z/Y projections to reconstruct a historical witness.
    def encode(k):
        return [k[0],[[i,hex(bits)] for i,bits in k[1]],list(k[2]),k[3]]
    ranks={}
    for v,key,m in terminal:
        y=vertices[v][1]
        if seed is None:
            ranks[None,y]=max(ranks.get((None,y),0),key[3])
        else:
            while m:
                bit=m&-m;z=lo+bit.bit_length()-1;m^=bit
                ranks[z,y]=max(ranks.get((z,y),0),key[3])
    order=sorted(((z,y,None if z is None else z+y,score/1000000) for (z,y),score in ranks.items()),
                 key=lambda a:(-a[3],-1 if a[0] is None else a[0],a[1]))
    return dict(certified=False,status="FINITE_DOMAIN",seeded=seed is not None,
                raw_consistency="LCG checked" if seed is not None else "same-index exact, independent-index upper approximation",
                unresolved_continuous_remainder=True,final_Y=sorted(final),
                model_joint=joint if seed is not None else None,
                distinct_Z=len({r[0] for r in joint}),distinct_A=len({r[2] for r in joint}),
                frames=frames,contexts=contexts,
                supported_edges=[[i,u,v,encode(k),encode(nk),hex(m)]
                                 for i,u,p,v,k,nk,m,_ in reversed(supported)],
                edge_matches=[matches for *_,matches in reversed(supported)],
                terminals=[[v,encode(k),hex(m)] for v,k,m in terminal],
                rank=order,score_units="sum of hypothesis weights within one history",
                lo=lo,hi=hi,
                unresolved_initial_AT=[lo,hi] if seed is not None else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph",type=Path);p.add_argument("obs",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int);p.add_argument("--lo",type=int,default=0);p.add_argument("--hi",type=int,default=5000)
    a=p.parse_args()
    r=evaluate(a.graph,json.loads(a.obs.read_text(encoding="utf-8")),a.seed,a.lo,a.hi)
    a.out.write_text(json.dumps(r,separators=(",",":")),encoding="utf-8")
    print(json.dumps({k:v for k,v in r.items() if k not in ("supported_edges","terminals","model_joint")}))