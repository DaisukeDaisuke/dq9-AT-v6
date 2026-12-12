"""Recover one coherent supported explanation; never reads guest truth."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from node_y_view import read_graph, rows

def freeze(value):
    if isinstance(value,(tuple,list)):return tuple(freeze(x) for x in value)
    return value

def explain(prefix,result,z,y=None):
    if not result.get("seeded"):raise ValueError("select Z after sliding")
    if not result["lo"]<=z<=result["hi"]:raise ValueError("Z outside evaluated domain")
    bit=1<<(z-result["lo"])
    end,vertices,groups,snapshots=read_graph(prefix)
    graph_edges=list(rows(prefix,".edges.tsv"))
    parents=defaultdict(list)
    for i,(edge,u,v,k,nk,mask) in enumerate(result["supported_edges"]):
        if int(mask,16)&bit:parents[v,freeze(nk)].append((edge,u,k,result["edge_matches"][i]))
    terminals=[(v,k) for v,k,m in result["terminals"] if int(m,16)&bit and (y is None or vertices[v][1]==y)]
    if not terminals:return None
    v,key=max(terminals,key=lambda a:a[1][3]);final=v;chain=[]
    while v:
        options=parents[v,freeze(key)]
        if not options:raise ValueError("broken support relation")
        edge,u,prev,matches=options[0]
        if not int(graph_edges[edge].get("paths",1))&(1<<key[0]):raise ValueError("pose provenance mismatch")
        req=[]
        for token in filter(None,graph_edges[edge]["requests(y:shape:class:consumes:site)"].split(",")):
            k,s,c,consumes,site=token.split(":")
            req.append(dict(k=int(k),shape=int(s),cls=int(c),consumes=bool(int(consumes)),site=site))
        chain.append(dict(vertex=v,edge=edge,frame=vertices[v][0],Y=vertices[v][1],parent=u,path=key[0],
                          matches=[dict(observation=o,alternative=a,identity=ident,node=node,birth_node=birth,group=g,species_k=k)
                                   for o,a,ident,node,birth,g,k in matches],requests=req))
        v,key=u,prev
    chain.reverse()
    k=0
    for e in chain:
        for req in e["requests"]:
            if req["consumes"]:
                k+=1
                if req["k"]!=k:raise ValueError("inconsistent consumption")
            elif req["k"]>k:raise ValueError("future draw read")
        if e["Y"]!=k:raise ValueError("Y mismatch")
    return dict(certified=False,Z=z,Y=vertices[final][1],A=z+vertices[final][1],path=chain[-1]["path"],
                alternative_terminal_contexts=len(terminals),chain=chain)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph",type=Path);p.add_argument("view",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--Z",type=int,required=True);p.add_argument("--Y",type=int)
    a=p.parse_args()
    e=explain(a.graph,json.loads(a.view.read_text(encoding="utf-8")),a.Z,a.Y)
    a.out.write_text(json.dumps(e,indent=2),encoding="utf-8")