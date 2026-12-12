"""Replay one supported AT relation through a saved graph, including unseen actors."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from node_y_view import rows
from at_relation import advance, graph_id


def replay(prefix, seed, z, path):
    meta, = rows(prefix,".meta.tsv")
    if (meta["complete"]!="1" or meta["seed_filtered"]!="0" or
        not 0<=path<int(meta.get("path_count",1)) or z<0 or
        Path(str(prefix)+".diagnostic.txt").exists()):
        raise ValueError("invalid graph or origin")
    guards={}
    for row in rows(prefix,".classes.tsv"):
        guards[int(row["shape"]),int(row["class"])]=[
            tuple(map(int,v.split("-"))) for v in row["raw_intervals"].split(",") if v]
    state=advance(seed,z)
    groups={}
    for row in rows(prefix,".groups.tsv"):
        entries=[tuple(map(int,e.split(":"))) for e in
                 row["entries(species:weight)"].split(",") if e]
        groups[int(row["group"])]=[(i,sp) for i,(sp,w) in enumerate(entries) for _ in range(w)]
    raw=[(state>>16)&32767]
    def check(edge,y):
        nonlocal state
        events=[]
        for token in filter(None,edge["requests(y:shape:class:consumes:site)"].split(",")):
            k,s,c,consume,site=token.split(":")
            k=int(k)
            y+=int(consume)
            if not 1<=k<=y or (int(consume) and k!=y):
                raise ValueError("invalid draw")
            while len(raw)<=k:
                state=(state*0x41c64e6d+0x3039)&0xffffffff
                raw.append((state>>16)&32767)
            if not any(l<=raw[k]<=r for l,r in guards[int(s),int(c)]):
                return None
            events.append(dict(k=k,site=site,consumes=bool(int(consume)),raw=raw[k]))
        if int(edge["end_Y"])!=y:
            raise ValueError("inconsistent consumption")
        return events

    v=y=0
    frames=[]
    for f,edges in groupby(rows(prefix,".edges.tsv"),lambda e:int(e["end_frame"])):
        candidates=[]
        for edge in edges:
            if int(edge["parent"])==v and int(edge.get("paths",1))&(1<<path):
                events=check(edge,y)
                if events is not None:
                    candidates.append((int(edge["child"]),int(edge["end_Y"]),events))
        if f!=len(frames)+1 or len(candidates)!=1:
            raise ValueError(f"ambiguous or missing transition at {f}")
        v,y,events=candidates[0]
        frames.append(dict(frame=f,vertex=v,Y=y,AT=z+y,requests=events))
    if len(frames)!=int(meta["target_frame"]):
        raise ValueError("incomplete replay")
    selected={a["vertex"]:a for a in frames}
    for row in rows(prefix,".contexts.tsv"):
        a=selected.get(int(row["vertex"]))
        if a is not None:
            a.update(hero_node=int(row["here"]),timer=int(row["timer"]),status=row["status"])
    for row in rows(prefix,".nodes.tsv"):
        a=selected.get(int(row["vertex"]))
        if a is None:
            continue
        actors=[]
        for token in filter(None,row["actors"].split(";")):
            born,node,origin,x,zpos,sp,g,k,domain=token.split(",")
            wt=groups[int(g)]
            index,species=wt[int(len(wt)*((raw[int(k)]-1)/32767.0))]
            if int(sp)>=0 or not int(domain)&(1<<index):
                raise ValueError("unexpected species expression")
            actors.append(dict(birth=int(born),node=int(node),origin=int(origin),
                               x=float(x),z=float(zpos),group=int(g),k=int(k),
                               species=species,domain=int(domain)))
        a["actors"]=actors
    held=set()
    for a in frames:
        now={x["k"] for x in a["actors"]}
        a.update(appeared=sorted(now-held),removed=sorted(held-now))
        held=now
    return frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("out",type=Path)
    for name in ("seed","z","path"):
        p.add_argument("--"+name,type=int,required=True)
    a=p.parse_args()
    data=json.loads(a.result.read_text(encoding="utf-8"))
    if data.get("graph_id")!=graph_id(a.graph) or data.get("seed")!=a.seed:
        p.error("different graph or seed")
    if not data["seeded"] or not data["lo"]<=a.z<=data["hi"]:
        p.error("outside seeded query")
    frames=replay(a.graph,a.seed,a.z,a.path)
    eligible=[c for c in data["cases"] if c["Y"]==frames[-1]["Y"]
              and c["terminal"]==frames[-1]["vertex"]
              and c["path_mask"]&(1<<a.path)
              and int(c["Z_mask_hex"],16)>>(a.z-data["lo"])&1]
    if not eligible:
        p.error("path/Z not supported by this query")
    best=max(c["matches"] for c in eligible)
    with a.out.open("x",encoding="utf-8") as out:
        json.dump(dict(certified=False,path=a.path,Z=a.z,matches=best,
                       bindings=[c["births"] for c in eligible if c["matches"]==best],
                       frames=frames),out,separators=(",",":"))


if __name__=="__main__":
    main()
