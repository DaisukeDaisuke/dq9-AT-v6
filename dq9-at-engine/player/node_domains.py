"""3zip marker intervals -> ROM node-cell DAG, without seed or guest data.

The node assignment within each Q12 integer-world cell is exact for
func_02028524. The across-frame edges are a necessary free-motion envelope,
not a proof of full physical reachability. Height, marker association, lag,
entry and maximum displacement remain explicit hypotheses. A node cell is
not a point pose and must not be substituted for one in field.cpp.
"""
import argparse
import json
import math
import struct
from pathlib import Path

Q = 4096


def read_nodes(path):
    """Read the same ROM path.gp2 member as field.cpp, in ROM order."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    def u32(p):
        return struct.unpack_from("<I", data, p)[0]
    p = next((p for p in range(0, len(data)-7, 4)
              if u32(p) == 0x01010068), None)
    if p is None:
        raise ValueError("no ROM node tag")
    n = u32(p+4)
    p += 8
    nodes, ids = [], {}
    for i in range(n):
        if u32(p) != 0xa5050064:
            raise ValueError("bad node record")
        ident = u32(p+8)
        if ident in ids:
            raise ValueError("duplicate node id")
        ids[ident] = i
        attr_flags = u32(p+12)
        nodes.append({"id": ident,
                      "attr": attr_flags & 255,
                      "flags": (attr_flags >> 8) & 255,
                      "xyz": tuple(math.trunc(x) for x in struct.unpack_from("<3f", data, p+16)),
                      "adj": []})
        p += 28
    if u32(p) != 0xff000069 or u32(p+4) != 0x0101006a:
        raise ValueError("bad edge header")
    n_edges = u32(p+8)
    p += 12
    for _ in range(n_edges):
        if u32(p) != 0x15030065:
            raise ValueError("bad edge record")
        a,b = ids[u32(p+4)], ids[u32(p+8)]
        nodes[a]["adj"].append(b)
        nodes[b]["adj"].append(a)
        p += 16
    if not nodes:
        raise ValueError("empty ROM graph")
    return nodes


def node_at(nodes, raw):
    # Arithmetic right shift and first-index tie rule from func_02028524.
    xyz = tuple(v//Q for v in raw)
    return min(range(len(nodes)),
               key=lambda i: sum(abs(a-b) for a,b in zip(xyz,nodes[i]["xyz"])))


def marker_boxes(player, end, lag, height, max_step, entry_frame=1, *, marker_margin=0):
    """Intersect Q12 marker rectangles and movement envelopes.

    Optional XZ uncertainty is applied to each marker before propagation,
    never to the ROM entry anchor or the displacement bound.
    """
    if not isinstance(marker_margin, int) or marker_margin < 0:
        raise ValueError('invalid Q12 marker margin')
    if max_step < 0 or not 1 <= entry_frame <= end <= len(player["positions"]):
        raise ValueError("bad horizon or displacement bound")
    entry = player.get("entry")
    if entry is None or not player.get("chosen_track"):
        raise ValueError("UNRESOLVED_HISTORY: no entry/marker association")
    track = player["chosen_track"]
    source = len(player["positions"])
    rects = [None]*end
    for i in range(end):
        j = i+lag
        if 0 <= j < source and str(j) in track:
            x,z = track[str(j)]
            rects[i] = ((math.ceil(x[0])-marker_margin, math.floor(x[1])+marker_margin),
                        (height,height),
                        (math.ceil(z[0])-marker_margin, math.floor(z[1])+marker_margin))
    anchor = tuple((int(v),int(v)) for v in entry["raw"])
    if anchor[1] != (height,height):
        raise ValueError("entry and height hypothesis differ")
    def expand(r):
        return ((r[0][0]-max_step,r[0][1]+max_step),(height,height),
                (r[2][0]-max_step,r[2][1]+max_step))
    def intersect(a,b):
        if a is None:
            return b
        r = tuple((max(x[0],y[0]),min(x[1],y[1])) for x,y in zip(a,b))
        if any(x>y for x,y in r):
            raise ValueError("UNRESOLVED_POSITION: marker/speed hypothesis contradiction")
        return r
    k=entry_frame-1
    rects[k]=intersect(rects[k],anchor)
    for i in range(k+1,end):rects[i]=intersect(rects[i],expand(rects[i-1]))
    for i in range(k-1,-1,-1):rects[i]=intersect(rects[i],expand(rects[i+1]))
    for i in range(1,end):
        rects[i] = intersect(rects[i],expand(rects[i-1]))
    for i in range(end-2,-1,-1):
        rects[i] = intersect(rects[i],expand(rects[i+1]))
    return rects


def distance_bounds(box, xyz):
    """Bounds for the exact rounded Q12 distance to a fixed point.

    func_020c3030: (isqrt(sum(delta^2)<<2)+1)>>1.
    """
    lo,hi = 0,0
    for (a,b),v in zip(box,xyz):
        d = max(a-v,v-b,0)
        lo += d*d
        hi += max(abs(a-v),abs(b-v))**2
    return (math.isqrt(lo<<2)+1)>>1, (math.isqrt(hi<<2)+1)>>1


def greater(bounds, threshold):
    lo,hi = bounds
    return [False] if hi<=threshold else [True] if lo>threshold else [False,True]


def less(bounds, threshold):
    lo,hi = bounds
    return [True] if hi<threshold else [False] if lo>=threshold else [False,True]


def cells(nodes, box):
    """Split only where the integer-world node predicate can change."""
    for x in range(box[0][0]//Q,box[0][1]//Q+1):
        for y in range(box[1][0]//Q,box[1][1]//Q+1):
            for z in range(box[2][0]//Q,box[2][1]//Q+1):
                b = tuple((max(lo,v*Q),min(hi,(v+1)*Q-1))
                          for (lo,hi),v in zip(box,(x,y,z)))
                node = node_at(nodes,tuple(t[0] for t in b))
                d = distance_bounds(b,tuple(v*Q for v in nodes[node]["xyz"]))
                yield {"node":node,"box":b,
                       "self_candidate":greater(d,0x5000)}


def gap(a,b):
    return max(max(x[0]-y[1],y[0]-x[1],0) for x,y in zip(a,b))


def build(nodes, boxes, max_step, budget=1000000):
    """Exact sub-box reachability for the relaxed L-infinity step bound.
    Not a certificate of physical motion. Equal reachable boxes can merge;
    merely intersecting boxes cannot replace each other.
    """
    if max_step<0:raise ValueError("negative step")
    layers, total = [],0
    for i,box in enumerate(boxes):
        layer=[];index={}
        def add(c,parents):
            nonlocal total
            key=(c["node"],c["box"])
            if key in index:
                layer[index[key]]["parents"].extend(parents)
                return
            index[key]=len(layer);c["parents"]=parents;layer.append(c)
            total+=1
            if total>budget:raise ValueError("UNRESOLVED_LIMIT: reachable pose-cell budget")
        if i:
            for j,p in enumerate(layers[-1]):
                b=tuple((max(a,c-max_step),min(z,d+max_step)) for (a,z),(c,d) in zip(box,p["box"]))
                if any(a>z for a,z in b):continue
                for c in cells(nodes,b):add(c,[j])
        else:
            for c in cells(nodes,box):add(c,[])
        if not layer:
            raise ValueError(f"UNRESOLVED_POSITION at frame {i+1}")
        layers.append(layer)
    # Backward viability in this necessary-motion relation. Preserve original
    # indices, since later predicate branches depend on cell context.
    support=set(range(len(layers[-1])))
    for layer in reversed(layers):
        parents=set()
        for j,c in enumerate(layer):
            c["supported"]=j in support
            if j in support:
                parents.update(c["parents"])
        support=parents
    return layers


def path_boxes(boxes,max_step):
    """Exact feasibility of a specified cell sequence under L-inf bound."""
    if max_step<0:raise ValueError("negative step")
    out=[]
    for b in boxes:
        b=tuple(tuple(a) for a in b)
        if out:
            b=tuple((max(x,a-max_step),min(y,z+max_step)) for (x,y),(a,z) in zip(b,out[-1]))
        if any(x>y for x,y in b):return None
        out.append(b)
    return out


def translated_origin(boxes,displacements):
    """For p_t=p_0+d_t, intersect all B_t-d_t without independent offsets."""
    if len(boxes)!=len(displacements):raise ValueError("different horizons")
    origin=None
    for b,d in zip(boxes,displacements):
        if b is None:continue
        b=tuple((x-v,y-v) for (x,y),v in zip(b,d))
        origin=b if origin is None else tuple((max(x,a),min(y,z)) for (x,y),(a,z) in zip(origin,b))
        if any(x>y for x,y in origin):return None
    return origin


def direct_spawn_guards(nodes, cell, target):
    """ROM thresholds for a *fixed* candidate node, before occupancy/ranking.

    When projection is required, the actual birth point is not the node;
    its party-distance predicate must be evaluated after Q12 projection.
    Never label it blocked just by distance to the unprojected node.
    """
    b = cell["box"]
    d=distance_bounds(b,tuple(v*Q for v in nodes[target]["xyz"]))
    projection = [False] if target==cell["node"] else greater(d,0xa000)
    return dict(distance_q12=d, projection=projection,
                direct_party_block=less(d,0x3800) if False in projection else None,
                projected_party_block="requires_projection" if True in projection else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom_path_member",type=Path)
    p.add_argument("player",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--lag",type=int,required=True)
    p.add_argument("--height",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    p.add_argument("--max-step",type=int,required=True,
                   help="explicit raw-Q12 ordinary-motion envelope per captured frame")
    a=p.parse_args()
    nodes=read_nodes(a.rom_path_member)
    player=json.loads(a.player.read_text(encoding="utf-8"))
    boxes=marker_boxes(player,a.end,a.lag,a.height,a.max_step)
    layers=build(nodes,boxes,a.max_step)
    counts=[len({c["node"] for c in l if c["supported"]}) for l in layers]
    result=dict(certified=False,source="3zip chosen_track Q12 rectangles + ROM path nodes",
                assumptions=dict(lag=a.lag,height=a.height,max_step=a.max_step,
                                 marker_association="chosen_track",motion="ordinary free-motion necessary bound"),
                layers=layers, node_count=len(nodes), node_domain_sizes=counts)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,separators=(",",":"))
    print(json.dumps(dict(frames=len(layers),cells=sum(len(l) for l in layers),
                          edges=sum(len(c["parents"]) for l in layers for c in l),
                          ambiguous_node_frames=sum(n>1 for n in counts),
                          max_nodes=max(counts),certified=False)))


if __name__=="__main__":
    main()