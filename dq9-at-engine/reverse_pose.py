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
            if not isinstance(q, dict) or set(q) - {"frame", "species", "node", "side", "slack"}:
                raise ValueError("unknown hard observation field")
            f = q.get("frame")
            if type(f) is not int or not 1 <= f <= end or f in seen:
                raise ValueError("invalid or repeated frame within track")
            seen.add(f)
            if type(q.get("species")) is not int or q["species"] < 0:
                raise ValueError("one nonnegative integer species ID required")
            if "node" in q and (type(q["node"]) is not int or q["node"] < 0):
                raise ValueError("invalid held node index")
            side, slack = q.get("side", 0), q.get("slack", 0)
            if side not in (-1, 0, 1) or not math.isfinite(slack) or slack < 0:
                raise ValueError("side must be -1/0/1 with nonnegative finite slack")
            frames[f].append((i, q))
    return frames


def reverse(prefix, tracks, seed=None, lo=0, hi=5000, budget=200000, explain=False):
    if not 0 <= lo <= hi or budget < 1:
        raise ValueError("bad Z interval or budget")
    end, vertices, groups, actors = read_graph(prefix)
    meta, = rows(prefix, ".meta.tsv")
    count = int(meta.get("path_count", 1))
    if not 1 <= count <= 64 or not end or vertices[0][:2] != (0, 0):
        raise ValueError("invalid graph root or pose domain")
    paths = (1 << count) - 1
    observations = observations_by_frame(tracks, end)
    side_frames = {f for f, obs in observations.items() if any(q.get("side") for _,q in obs)}
    positions = {}
    if side_frames:
        for row in rows(prefix, ".poses.tsv"):
            f = int(row["frame"])
            if f in side_frames:
                positions[f, int(row["path"])] = int(row["X"]) / 4096

    @lru_cache(None)
    def species_mask(group, domain, wanted):
        allow = [sp == wanted and bool(domain & (1 << i))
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
    for edge in rows(prefix, ".edges.tsv"):
        u,v = int(edge["parent"]),int(edge["child"])
        ps = int(edge.get("paths",1))
        if not 0 <= u < v < len(vertices) or not 0 < ps <= paths:
            raise ValueError("invalid edge")
        f, y, _ = vertices[v]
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

    def assign(f, v, obs, index, bound, masks, ps, used):
        if index == len(obs):
            yield bound, masks, ps
            return
        track, q = obs[index]
        for ident,node,birth,x,_,sp,g,k,domain in actors[v]:
            if sp >= 0 or not 1 <= k <= vertices[v][1] or ident <= 0:
                raise ValueError("requires deferred in-epoch actors")
            if k in used or ("node" in q and q["node"] != node):
                continue
            label = (k,ident,birth)
            if bound[track] is not None and bound[track] != label:
                continue
            side = q.get("side", 0)
            pp = ps
            if side:
                pp &= sum(1 << p for p in range(count)
                          if side*(x-positions[f,p]) >= -q.get("slack",0))
            if not pp:
                continue
            allowed = masks.get(k,FULL) & species_mask(g,domain,q["species"])
            if allowed:
                b = bound[:track]+(label,)+bound[track+1:]
                yield from assign(f,v,obs,index+1,b,{**masks,k:allowed},pp,used | {k})

    # A key describes one correlated suffix. Share paths only when every
    # other component (including Z support) agrees. No Cartesian product.
    layer = {v:{(y,(None,)*len(tracks),(),(),full):paths}
             for v,(f,y,_) in enumerate(vertices) if f==end}
    status = dict(certified=False, seeded=seed is not None, lo=lo, hi=hi,
                  unresolved_continuous_remainder=True,
                  raw_model="LCG" if seed is not None else "independent indices, consistent rereads")
    def limit(frame):
        return dict(status,status="UNRESOLVED_LIMIT",frame=frame,
                    unresolved_initial_AT=[lo,hi] if seed is not None else None)

    peak = len(layer)
    if peak > budget:
        return limit(end)
    for f in range(end,0,-1):
        previous = defaultdict(dict)
        size = 0
        obs = observations.get(f,())
        for u,v,edge_paths,draws in incoming[f]:
            if v not in layer:
                continue
            if obs and v not in actors:
                raise ValueError("missing actor checkpoint")
            for (final,binding,live,events,zmask),support in layer[v].items():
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
                            d.pop(k,None)
                            if explain and any(b):
                                birth = next((a[2] for a in actors[v] if a[0]==f and a[7]==k),None)
                                trace = ((k,f,site,birth),)+trace
                        elif value != FULL:
                            d[k] = value
                    else:
                        if explain and b and all(b):
                            first = min(a[0] for a in b)
                            last = max(a[0] for a in b)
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
        if live or not all(b):
            raise ValueError("unresolved producer or missing observation")
        case = dict(Y=y, path_mask=ps, births=b)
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
