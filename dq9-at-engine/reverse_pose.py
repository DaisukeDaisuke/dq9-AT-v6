"""Observation-rooted inverse for complete full-frame pose_region DAGs.

A track is a list of trusted positive observations. An actor's in-epoch
species draw uniquely identifies that birth within one history. Distinct
fragments may refer to the same birth unless they overlap at a sample.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
from node_y_view import read_graph, rows

FULL = (1 << 32768) - 1


def observations_by_frame(tracks, end):
    frames = defaultdict(list)
    if not isinstance(tracks, list):
        raise ValueError("expected an array of tracks")
    for i, track in enumerate(tracks):
        if not isinstance(track, list) or not track:
            raise ValueError("each track needs one or more observations")
        seen = set()
        for q in track:
            if not isinstance(q, dict) or set(q) - {"frame", "species", "node", "side", "slack", "dx", "dz"}:
                raise ValueError("unknown hard observation field")
            for axis in ("dx","dz"):
                if axis not in q:
                    continue
                span = q[axis]
                if (not isinstance(span,list) or len(span)!=2 or
                    not all(type(x) in (int,float) and math.isfinite(x) for x in span)
                    or span[0]>span[1]):
                    raise ValueError(f"{axis} must be a finite ordered world interval")
            f = q.get("frame")
            if type(f) is not int or not 1 <= f <= end or f in seen:
                raise ValueError("invalid or repeated frame within track")
            seen.add(f)
            ids = q.get("species")
            ids = ids if isinstance(ids,list) else [ids]
            if not ids or any(type(x) is not int or x<0 for x in ids):
                raise ValueError("nonnegative species ID or nonempty alternatives required")
            q = dict(q,species=tuple(sorted(set(ids))))
            if "node" in q and (type(q["node"]) is not int or q["node"] < 0):
                raise ValueError("invalid held node index")
            side, slack = q.get("side", 0), q.get("slack", 0)
            if (type(side) is not int or side not in (-1,0,1) or
                type(slack) not in (int,float) or not math.isfinite(slack) or slack<0):
                raise ValueError("side must be -1/0/1 with nonnegative finite slack")
            frames[f].append((i, q))
    return frames


def reverse(prefix, tracks, seed=None, lo=0, hi=5000, budget=200000, explain=False, *,
            optional=False, retain=False):
    if retain and seed is not None:
        raise ValueError("compile guards before applying seed")
    if not 0 <= lo <= hi or budget < 1:
        raise ValueError("bad Z interval or budget")
    end, vertices, groups, actors = read_graph(prefix)
    meta, = rows(prefix, ".meta.tsv")
    count = int(meta.get("path_count", 1))
    if not 1 <= count <= 64 or end<1 or not vertices or vertices[0][:2] != (0, 0):
        raise ValueError("invalid graph root or pose domain")
    paths = (1 << count) - 1
    observations = observations_by_frame(tracks, end)
    side_frames = {f for f, obs in observations.items() if any(q.get("side") or "dx" in q or "dz" in q for _,q in obs)}
    positions = {}
    depths = {}
    if side_frames:
        for row in rows(prefix, ".poses.tsv"):
            f = int(row["frame"])
            if f in side_frames:
                positions[f, int(row["path"])] = int(row["X"]) / 4096
                if "Zpos" in row:
                    depths[f,int(row["path"])] = int(row["Zpos"])/4096

    @lru_cache(None)
    def species_mask(group, domain, wanted):
        allow = [sp in wanted and bool(domain & (1 << i))
                 for i, (sp, weight) in enumerate(groups[group]) for _ in range(weight)]
        if not allow:
            raise ValueError("empty encounter group")
        bits = bytearray(4096)
        for r in range(32768):
            if allow[int(len(allow) * ((r-1)/32767.0))]:
                bits[r//8] |= 1 << (r%8)
        return int.from_bytes(bits, "little")

    labels = {}
    for row in rows(prefix, ".classes.tsv"):
        bits = 0
        for interval in filter(None, row["raw_intervals"].split(",")):
            a,b = map(int,interval.split("-"))
            if not 0 <= a <= b <= 32767:
                raise ValueError("invalid raw domain")
            bits |= ((1 << (b-a+1))-1) << a
        labels[int(row["shape"]), int(row["class"])] = bits
    incoming = defaultdict(list)
    arrivals=[0]*len(vertices)
    departures=[0]*len(vertices)
    arrivals[0]=paths
    for edge in rows(prefix, ".edges.tsv"):
        u,v = int(edge["parent"]),int(edge["child"])
        ps = int(edge.get("paths",1))
        if not 0 <= u < v < len(vertices) or not 0 < ps <= paths:
            raise ValueError("invalid edge")
        f, y, _ = vertices[v]
        if int(edge["end_frame"])!=f or int(edge["end_Y"])!=y:
            raise ValueError("edge disagrees with child")
        arrivals[v] |= ps
        departures[u] |= ps
        if vertices[u][0]+1 != f:
            raise ValueError("full-frame graph required")
        draws = []
        cursor = vertices[u][1]
        for token in filter(None,edge["requests(y:shape:class:consumes:site)"].split(",")):
            k,s,c,consume,site = token.split(":")
            k = int(k)
            cursor += int(consume)
            if consume not in ("0","1") or not 1 <= k <= cursor or (consume=="1" and k!=cursor):
                raise ValueError("invalid consumption or future read")
            draws.append((k,labels[int(s),int(c)],consume=="1",site))
        if cursor != y:
            raise ValueError("inconsistent Y")
        incoming[f].append((u,v,ps,draws))
    for v,(f,y,bad) in enumerate(vertices):
        if not 0<=f<=end or not arrivals[v] or (f<end and arrivals[v]!=departures[v]):
            raise ValueError("incomplete path support")
    del arrivals,departures

    raw = []
    full = 1
    if seed is not None:
        full = (1 << (hi-lo+1))-1
        state = seed
        for i in range(hi+1+max(v[1] for v in vertices)):
            if i >= lo:
                raw.append((state >> 16) & 32767)
            state = (state*0x41c64e6d + 0x3039) & 0xffffffff

    @lru_cache(4096)
    def slide(k, bits):
        if bits == FULL:
            return full
        data = bits.to_bytes(4096, "little")
        out = bytearray((hi-lo+8)//8)
        for i in range(hi-lo+1):
            r = raw[i+k]
            out[i//8] |= ((data[r//8] >> (r%8)) & 1) << (i%8)
        return int.from_bytes(out, "little")

    # A lossy prefix union is safe only as a necessary condition. Reverse
    # still checks every path bit and every draw, including repeated reads.
    reachable = None
    if optional and seed is not None:
        reachable = [0]*len(vertices)
        reachable[0] = full
        for f in range(1,end+1):
            for u,v,_,draws in incoming[f]:
                zs = reachable[u]
                for k,bits,_,_ in draws:
                    if not zs:
                        break
                    zs &= slide(k,bits)
                reachable[v] |= zs

    @lru_cache(4096)
    def eligible(f,v,index):
        # Geometry and encounter predicates depend on the vertex, never
        # on a particular suffix. Intersect its path mask only at use.
        _,q = observations[f][index]
        options=[]
        for ident,node,birth,x,z,sp,g,k,domain in actors[v]:
            if sp >= 0 or not 1 <= k <= vertices[v][1] or ident <= 0:
                raise ValueError("requires deferred in-epoch actors")
            if "node" in q and q["node"] != node:
                continue
            label = (k,ident,birth)
            side = q.get("side", 0)
            pp = paths
            if side or "dx" in q:
                low, high = q.get("dx", (-math.inf, math.inf))
                pp &= sum(1 << p for p in range(count)
                          if low <= x-positions[f,p] <= high
                          and side*(x-positions[f,p]) >= -q.get("slack",0))
            if "dz" in q:
                low,high = q["dz"]
                pp &= sum(1<<p for p in range(count)
                          if low <= z-depths[f,p] <= high)
            if pp:
                options.append((k,label,pp,species_mask(g,domain,q["species"])))
        return options

    def assign(f, v, obs, index, bound, masks, ps, used):
        if index == len(obs):
            yield bound, masks, ps
            return
        track, _ = obs[index]
        # None = not visited, () = skipped for this entire history.
        if optional and not bound[track]:
            skipped = bound[:track]+((),)+bound[track+1:]
            yield from assign(f,v,obs,index+1,skipped,masks,ps,used)
            if bound[track] == ():
                return
        for k,label,ok,bits in eligible(f,v,index):
            pp = ps & ok
            if not pp or k in used or (bound[track] is not None and bound[track]!=label):
                continue
            allowed = masks.get(k,FULL) & bits
            if allowed:
                b = bound[:track]+(label,)+bound[track+1:]
                yield from assign(f,v,obs,index+1,b,{**masks,k:allowed},pp,used | {k})

    # A key describes one correlated suffix. Share paths only when every
    # other component (including Z support) agrees. No Cartesian product.
    # Negative pointers encode terminal vertices. Positive pointers index
    # shared suffixes of raw constraints, independent of seed and Z.
    domains = {}
    suffixes = {}
    layer = {v:{(y,(None,)*len(tracks),(),(),-v if retain else full):paths}
             for v,(f,y,_) in enumerate(vertices) if f==end}
    status = dict(certified=False, seeded=seed is not None, lo=lo, hi=hi,
                  unresolved_continuous_remainder=True,
                  raw_model="LCG" if seed is not None else "independent indices, consistent rereads")
    def limit(frame):
        return dict(status,status="UNRESOLVED_LIMIT",frame=frame,
                    unresolved_initial_AT=[lo,hi] if seed is not None else None)

    peak = len(layer)
    outgoing = defaultdict(int)
    for edges in incoming.values():
        for u,_,_,_ in edges:
            outgoing[u] += 1
    if peak > budget:
        return limit(end)
    for f in range(end,0,-1):
        previous = defaultdict(dict)
        size = 0
        obs = observations.get(f,())
        for u,v,edge_paths,draws in incoming[f]:
            if v not in layer or (reachable is not None and not reachable[u]):
                continue
            if obs and v not in actors:
                raise ValueError("missing actor checkpoint")
            if not obs and not draws and reachable is None and outgoing[u]==1:
                # No predicates to change. Carry the complete correlated
                # suffix through silent frames without rebuilding its tuples.
                if edge_paths==paths:
                    previous[u]=layer[v]
                else:
                    previous[u]={key:mask & edge_paths for key,mask in layer[v].items()
                                 if mask & edge_paths}
                size += len(previous[u])
                if size>budget:
                    return limit(f)
                continue
            for (final,binding,live,events,zmask),support in layer[v].items():
                if reachable is not None:
                    zmask &= reachable[u]
                    if not zmask:
                        continue
                ps = edge_paths & support
                if not ps:
                    continue
                for b,req,pp in assign(f,v,obs,0,binding,dict(live),ps,set()):
                    d = req.copy()
                    zs = zmask
                    trace = events
                    for k,bits,consumes,site in reversed(draws):
                        value = d.get(k,FULL) & bits
                        if not value:
                            break
                        if consumes:
                            # Crossing the producer: no earlier read of k
                            # is legal. Intersect once before forgetting it.
                            if seed is not None:
                                zs &= slide(k,value)
                                if not zs:
                                    break
                            if retain and value != FULL:
                                domain = domains.setdefault(value,len(domains))
                                zs = suffixes.setdefault((k,domain,zs),len(suffixes)+1)
                                if len(suffixes)>budget*8:
                                    return limit(f)
                            d.pop(k,None)
                            if explain and any(b):
                                birth = next((a[2] for a in actors[v] if a[0]==f and a[7]==k),None)
                                trace = ((k,f,site,birth),)+trace
                        elif value != FULL:
                            d[k] = value
                    else:
                        if explain and (draws or obs) and any(b) and None not in b:
                            first = min(a[0] for a in b if a)
                            last = max(a[0] for a in b if a)
                            trace = tuple(e for e in trace if first <= e[0] <= last)
                        key = (final,b,tuple(sorted(d.items())),trace,zs)
                        bucket = previous[u]
                        if key not in bucket:
                            size += 1
                            if size > budget:
                                return limit(f)
                        bucket[key] = bucket.get(key,0) | pp
        peak = max(peak,size)
        layer = previous

    cases = []
    per_path = defaultdict(int)
    per_y = defaultdict(int)
    for (y,b,live,trace,zs),ps in layer.get(0,{}).items():
        if live or None in b or (not optional and not all(b)):
            raise ValueError("unresolved producer or missing observation")
        case = dict(Y=y, path_mask=ps, births=b)
        if retain:
            case["guard"] = zs
        if explain:
            case["draws"] = trace
        if seed is not None:
            case["Z_mask_hex"] = hex(zs)
            per_y[y] |= zs
            for p in range(count):
                if ps & (1<<p):
                    per_path[p,y] |= zs
        cases.append(case)
    result = dict(status,status="FINITE_DOMAIN",cases=cases,peak=peak,
                  final_Y=sorted({c["Y"] for c in cases}))
    if retain:
        result.update(format="pose-guards-v1",domains=[hex(x) for x in domains],
                      suffixes=list(suffixes),end=end,path_count=count,
                      terminals={str(v):[y,bool(bad)] for v,(f,y,bad) in enumerate(vertices) if f==end},
                      optional=optional,tracks=tracks)
    if seed is not None:
        z_bits = a_bits = 0
        for y,zs in per_y.items():
            z_bits |= zs
            a_bits |= zs << y
        result.update(distinct_Z=z_bits.bit_count(), distinct_A=a_bits.bit_count(),
                      distinct_ZY=sum(v.bit_count() for v in per_y.values()),
                      histories=sum(v.bit_count() for v in per_path.values()),
                      current_AT=[lo+i for i in range(a_bits.bit_length()) if (a_bits>>i)&1])
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph","tracks","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--lo",type=int,default=0)
    p.add_argument("--hi",type=int,default=5000)
    p.add_argument("--budget",type=int,default=200000)
    p.add_argument("--explain",action="store_true")
    a = p.parse_args(argv)
    if Path(str(a.graph)+".diagnostic.txt").exists():
        p.error("validation-only snapshot graph")
    result = reverse(a.graph,json.loads(a.tracks.read_text(encoding="utf-8")),
                     a.seed,a.lo,a.hi,a.budget,a.explain)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in result.items() if k not in ("cases","current_AT")}))


if __name__ == "__main__":
    main()
