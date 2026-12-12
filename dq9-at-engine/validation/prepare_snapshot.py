"""Convert a guest reference capture into disjoint initial/exogenous/observation files.

The recorded frame phase is an explicit diagnostic hypothesis, not a
production input or a claim of exact instruction-level timing. No future
enemy state or Y goes into the snapshot/trace. Track labels identify observed
individuals, not candidate slot numbers.
"""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("truth",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--end",type=int,required=True)
    p.add_argument("--tod",type=int,choices=[0,1],required=True)
    p.add_argument("--radius",type=float,default=2)
    p.add_argument("--species-only",action="store_true")
    a=p.parse_args()
    rows=json.loads(a.truth.read_text(encoding="utf-8"))
    rows=rows[:a.end+1]
    if len(rows)!=a.end+1: raise ValueError("bad interval")
    a.out.mkdir(parents=True,exist_ok=True)
    start=rows[0];pl=start["player"]
    snapshot=[[pl["zone"],pl["node"],start["timer"],a.tod,len(start["enemies"])]]
    for m in start["enemies"]:
        snapshot.append([m["slot"],m["node"],m["species"],m["group"],*m["xyz"],m["yaw"],
            m["state"],m["previous"],m["mode"],m["clock"],m["detect"],
            m["flag17d"],m["flag17b"],m["flag17c"],m["target"]])
    trace=[];tracks=[];ids={};last=start
    for i,r in enumerate(rows):
        f=i+1;p=r["player"]
        if p["zone"]!=pl["zone"]:raise ValueError("multiple zones")
        # This 98800 fixture has actor updates one frame before the main-loop
        # counter increments. On any other schedule, do not silently reuse it.
        spawn=move=0
        if i:
            if r["loop"]==last["loop"]+1:spawn=r["times"][1]
            elif r["loop"]==last["loop"] and r["times"][5]==1 and last["times"][5]==0:move=r["times"][0]
            else:raise ValueError("unsupported loop phase")
        party=[v[2:5] for v in r["party"] if v is not None and v[1]==p["zone"] and v[0]&0x20]
        trace.append([f,p["zone"],0,p["yaw"],*p["xyz"],"oracle",spawn,move,p["node"],len(party),*[x for v in party for x in v]])
        tracks.append(f"@complete {f} {len(r['enemies'])}")
        for m in r["enemies"]:
            k=(m["slot"],m["instance"]);label=ids.setdefault(k,len(ids)+1)
            x,_,z=m["xyz"];x=round(x/8192)*2;z=round(z/8192)*2
            line=f"R_{label} {f} {m['species']}"
            if not a.species_only:line+=f" world_xz {x} {z} {a.radius}"
            tracks.append(line)
        last=r
    for name,data in (("snapshot.tsv",snapshot),("trace.tsv",trace)):
        (a.out/name).write_text("".join("\t".join(map(str,r))+"\n" for r in data),encoding="utf-8")
    (a.out/"tracks.tsv").write_text("\n".join(tracks)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()