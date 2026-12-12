"""Contract a position-derived symbolic graph and replay it with bitsets.

This is not a graph of brute-force AT runs. Inputs are the seed-independent
local transition compiler's vertices, arcs and raw-value equivalence classes.
Different field contexts with the same (frame,Y) share a Y vertex, but
their incoming/outgoing relations stay distinct (no spurious cross-joins).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(16*1024*1024)


def read_tsv(path):
    with path.open(encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter="\t")


def compile_graph(prefix):
    meta=list(read_tsv(Path(str(prefix)+".meta.tsv")))
    if len(meta)!=1 or meta[0]["complete"]!="1" or meta[0]["last_frame"]!=meta[0]["target_frame"]:
        raise ValueError("UNRESOLVED_LIMIT: graph did not reach requested end")
    path_count=int(meta[0].get("path_count",1))
    if not 1<=path_count<=64:raise ValueError("invalid path domain")
    path_full=(1<<path_count)-1
    vertices = [(int(r["frame"]), int(r["Y"]), int(r["unsupported"]))
                for r in read_tsv(Path(str(prefix)+".vertices.tsv"))]
    edges, outgoing, incoming = [], defaultdict(list), defaultdict(list)
    for r in read_tsv(Path(str(prefix)+".edges.tsv")):
        u, v, f, y = (int(r[k]) for k in ("parent","child","end_frame","end_Y"))
        draws = []
        for token in r["requests(y:shape:class:consumes:site)"].rstrip(",").split(","):
            if token:
                a,b,c,d,site = token.split(":")
                draws.append([f,int(a),int(b),int(c),int(d),site])
        i = len(edges)
        paths=int(r.get("paths",path_full))
        if paths<=0 or paths&~path_full:raise ValueError("invalid edge path mask")
        edges.append([u,v,f,y,draws,paths])
        outgoing[u].append(i)
        if v >= 0:
            incoming[v].append(i)
    keep = {i for i in range(len(vertices))
            if i == 0 or len(incoming[i]) != 1 or len(outgoing[i]) != 1
            or edges[outgoing[i][0]][1] < 0}
    nodefile=Path(str(prefix)+".nodes.tsv")
    saved={}
    if nodefile.exists():
        saved={int(r["vertex"]):r["actors"] for r in read_tsv(nodefile)}
        keep.update(saved)
    # Distinct state contexts are retained even when (frame,Y) is shared.
    contexts = sorted(keep)
    ctx_id = {u:i for i,u in enumerate(contexts)}
    y_keys = sorted({tuple(vertices[u][:2]) for u in contexts})
    y_id = {k:i for i,k in enumerate(y_keys)}
    compact = []
    for u in contexts:
        for i in outgoing[u]:
            _,v,f,y,draws,paths = edges[i]
            events = draws.copy()
            while v >= 0 and v not in keep:
                _,v,f,y,draws,p = edges[outgoing[v][0]]
                events.extend(draws)
                paths &= p
            if paths:compact.append([ctx_id[u],ctx_id[v] if v>=0 else -1,f,y,events,paths])
    # Order by source time: each real edge increases frame strictly.
    compact.sort(key=lambda a: (vertices[contexts[a[0]]][0],a[0],a[2],a[1]))
    classes = []
    for r in read_tsv(Path(str(prefix)+".classes.tsv")):
        ranges = [[int(x) for x in s.split("-")]
                  for s in r["raw_intervals"].rstrip(",").split(",") if s]
        classes.append([int(r["shape"]),int(r["class"]),ranges])
    return dict(y_vertices=y_keys,source_complete=True,seed_filtered=meta[0]["seed_filtered"]=="1",
                path_count=path_count,observation_contexts={ctx_id[u]:a for u,a in saved.items()},
                contexts=[[y_id[tuple(vertices[u][:2])],vertices[u][2]]
                          for u in contexts],
                edges=compact,classes=classes,
                terminals=[ctx_id[u] for u in contexts if not outgoing[u]],
                original_vertices=len(vertices),original_edges=len(edges))


def replay(g, seed, lo, hi):
    if not g.get("source_complete"):
        raise ValueError("incomplete or unsupported graph schema")
    if not 0 <= lo <= hi:
        raise ValueError("invalid AT range")
    n=hi-lo+1
    full=(1<<n)-1
    raw=[]
    s=seed
    maxy=max([0]+[e[3] for e in g["edges"]])
    for i in range(hi+maxy+1):
        if i>=lo: raw.append((s>>16)&32767)
        s=(0x41c64e6d*s+0x3039)&0xffffffff
    classes={}
    for shape,cls,ranges in g["classes"]:
        table=bytearray(32768)
        for a,b in ranges: table[a:b+1]=b"\1"*(b-a+1)
        classes[shape,cls]=table
    mask_cache={}
    def mask(y,shape,cls):
        k=(y,shape,cls)
        if k not in mask_cache:
            tab=classes[shape,cls]
            if all(tab):
                mask_cache[k]=full
            else:
                b=bytearray((n+7)//8)
                for i in range(n):
                    if tab[raw[i+y]]: b[i//8]|=1<<(i%8)
                mask_cache[k]=int.from_bytes(b,"little")
        return mask_cache[k]
    ctx=g["contexts"]; verts=g["y_vertices"]
    count=int(g.get("path_count",1))
    if not 1<=count<=64:raise ValueError("invalid path count")
    reach=[{} for _ in ctx];reach[0]={p:full for p in range(count)}
    end=max(f for f,y in verts)
    by_frame=[defaultdict(int) for _ in range(end+1)]
    dormant=0
    for edge in g["edges"]:
        u,v,f,y,events=edge[:5]
        paths=edge[5] if len(edge)>5 else (1<<count)-1
        for p,m in reach[u].items():
            if not paths&(1<<p):continue
            for _,dy,sh,cl,_,_ in events:
                m &= mask(dy,sh,cl)
                if not m: break
            if not m: continue
            if v<0:
                dormant |= m
                continue
            if reach[v].get(p,0)&m:raise ValueError("nonexclusive within fixed pose path")
            reach[v][p]=reach[v].get(p,0)|m
            start,current=verts[ctx[u][0]]
            event_frames=defaultdict(list)
            for t,dy,sh,cl,consumes,site in events:event_frames[t].append((dy,consumes))
            for t in range(start+1,f+1):
                for dy,c in event_frames.get(t,[]):
                    if c:
                        if dy!=current+1:raise ValueError("noncontiguous consumption")
                        current=dy
                    elif dy>current:raise ValueError("read of future draw")
                by_frame[t][current]|=m
            if current!=y:raise ValueError("bad edge Y")
    covered=[0]*count; final={}
    for u in g["terminals"]:
        for p,m in reach[u].items():
            if covered[p]&m:raise ValueError("nonexclusive terminal within fixed pose path")
            covered[p]|=m
            y=verts[ctx[u][0]][1]
            final[y]=final.get(y,0)|m
    complete=(all(m==full for m in covered) and not dormant)
    union=0
    for m in covered:union|=m
    return dict(complete=complete,terminal_covered=union.bit_count(),
                path_covered=[m.bit_count() for m in covered],joint_ZY=sum(m.bit_count() for m in final.values()),
                dormant_supported=dormant.bit_count(),
                final_Y={y:m.bit_count() for y,m in sorted(final.items())},
                contexts=len(ctx),Y_vertices=len(verts),edges=len(g["edges"])), by_frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("compile");c.add_argument("prefix",type=Path);c.add_argument("out",type=Path)
    r=sub.add_parser("slide");r.add_argument("graph",type=Path);r.add_argument("--seed",type=int,required=True);r.add_argument("--lo",type=int,default=0);r.add_argument("--hi",type=int,default=5000);r.add_argument("--verify",type=Path)
    a=p.parse_args()
    if a.mode=="compile":
        g=compile_graph(a.prefix)
        a.out.write_text(json.dumps(g,separators=(",",":")),encoding="utf-8")
        print(json.dumps({k:(len(v) if isinstance(v,list) else v) for k,v in g.items()}))
    else:
        g=json.loads(a.graph.read_text(encoding="utf-8"))
        result,frames=replay(g,a.seed,a.lo,a.hi)
        if a.verify:
            if g.get("path_count",1)!=1:raise ValueError("fixed-path TSV is not a multi-path reference")
            if not result["complete"]: raise ValueError("incomplete support")
            for r in read_tsv(a.verify):
                f=int(r["frame"]); d=frames[f]
                if set(d)==set(): raise ValueError("missing frame")
                assert min(d)==int(r["minY"]) and max(d)==int(r["maxY"]) and len(d)==int(r["Y_values"]), f
                assert sum(x.bit_count() for x in d.values())==a.hi-a.lo+1, f
                prev=frames[f-1] if f>1 else {0:(1<<(a.hi-a.lo+1))-1}
                deltas={y-x for y,m in d.items() for x,b in prev.items() if m&b}
                assert (str(next(iter(deltas))) if len(deltas)==1 else "split")==r["common_delta"], f
            result["all_frame_histograms_and_deltas_verified"]=len(frames)-1
        print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()