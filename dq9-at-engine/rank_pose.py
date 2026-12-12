"""Score untracked optional image groups on complete full-frame pose graphs.

Replays every deterministic (path,Z) using the original edge guards. Matching
is injective per frame. This is a ranking, never a visibility certificate.
"""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
import numpy as np

csv.field_size_limit(16 << 20)

def rows(prefix, part):
    with open(f"{prefix}.{part}.tsv", encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter="\t")

def detector(path, end):
    result = defaultdict(list)
    if path:
        for row in json.loads(Path(path).read_text(encoding="utf-8")):
            f = int(row["frame"])
            if not 1 <= f <= end:
                continue
            if len(row["groups"]) + len(result[f]) > 12:
                raise ValueError("maximum 12 optional groups per frame")
            for g in row["groups"]:
                weights = {}
                for alt in [g] + g.get("alternatives", []):
                    sp = int(alt["species"])
                    weights[sp] = max(weights.get(sp, 0), round(float(alt["score"]) * 1_000_000))
                result[f].append(weights)
    return result

def best_score(actors, groups):
    # Each untracked optional detection can be skipped or assigned once.
    # Iterate actors. A bit in the mask means that group already has an actor.
    dp = {0: 0}
    for sp in actors:
        nxt = dp.copy()
        for mask, score in dp.items():
            for j, weights in enumerate(groups):
                if sp not in weights or mask & (1 << j):
                    continue
                m = mask | (1 << j)
                nxt[m] = max(nxt.get(m, 0), score + weights[sp])
        dp = nxt
    return max(dp.values())

def rank(prefix, detections, seed, hi=5000, compare=None):
    meta, = rows(prefix, "meta")
    end = int(meta["target_frame"])
    if meta["complete"] != "1" or meta["seed_filtered"] != "0" or int(meta["last_frame"]) != end:
        raise ValueError("a complete unfiltered pose_region graph is required")
    paths = int(meta.get("path_count", 1))
    if not 1 <= paths <= 64 or hi < 0:
        raise ValueError("bad path or Z domain")
    det = detector(detections, end)
    frames = set(det) | {end}
    vertices = [(int(v["frame"]), int(v["Y"]), int(v["unsupported"])) for v in rows(prefix, "vertices")]
    n = hi + 1
    reference = np.memmap(compare, dtype="<u4", mode="r", shape=(paths, end, n)) if compare else None
    mismatches = 0
    full = (1 << n) - 1
    raw = []
    for _ in range(n + max(y for _, y, _ in vertices)):
        raw.append((seed >> 16) & 32767)
        seed = (seed * 0x41c64e6d + 0x3039) & 0xffffffff
    raw = np.array(raw, dtype=np.int32)
    guards = {}
    for r in rows(prefix, "classes"):
        ok = np.zeros(32768, dtype=np.uint8)
        for token in filter(None, r["raw_intervals"].split(",")):
            a, b = map(int, token.split("-"))
            ok[a:b+1] = 1
        guards[int(r["shape"]), int(r["class"])] = ok

    @lru_cache(None)
    def mask(k, s, c):
        return int.from_bytes(np.packbits(guards[s,c][raw[k:k+n]], bitorder="little").tobytes(), "little")

    # Partition by the ACTUAL vertex, path and Z. Every edge must read
    # the same LCG value at a repeated k, even for a non-consuming read.
    layer = {0: {p: full for p in range(paths)}}
    saved = {}
    last = 0
    for f, edges in groupby(rows(prefix, "edges"), lambda r: int(r["end_frame"])):
        if f != last + 1:
            raise ValueError("full-frame DAG required")
        nxt = defaultdict(dict)
        seen = [0] * paths
        for r in edges:
            u, v = int(r["parent"]), int(r["child"])
            if u not in layer:
                continue
            if v <= u or vertices[v][0] != f or vertices[u][0] != f - 1:
                raise ValueError("invalid edge")
            bits = full
            y = vertices[u][1]
            for token in filter(None, r["requests(y:shape:class:consumes:site)"].split(",")):
                k, s, c, consume, site = token.split(":")
                y += int(consume)
                if not 1 <= int(k) <= y or (int(consume) and int(k) != y):
                    raise ValueError("bad draw index")
                bits &= mask(int(k), int(s), int(c))
            if y != vertices[v][1]:
                raise ValueError("bad draw count")
            ps = int(r.get("paths", 1))
            for p, base in layer[u].items():
                if not ps & (1 << p):
                    continue
                m = base & bits
                if m:
                    if seen[p] & m:
                        raise ValueError("nondeterministic path/Z needs a relational evaluator")
                    seen[p] |= m
                    nxt[v][p] = nxt[v].get(p, 0) | m
        if any(m != full for m in seen):
            raise ValueError(f"incomplete support at {f}")
        if reference is not None:
            for v, by_path in nxt.items():
                for p, m in by_path.items():
                    select = np.unpackbits(np.frombuffer(m.to_bytes((n+7)//8, "little"), dtype=np.uint8), bitorder="little")[:n].astype(bool)
                    mismatches += int(np.count_nonzero(reference[p,f-1][select] != vertices[v][1]))
        layer, last = nxt, f
        if f in frames:
            saved[f] = layer
    if last != end:
        raise ValueError("missing suffix")
    tables = {}
    for r in rows(prefix, "groups"):
        entries = [tuple(map(int, pair.split(":"))) for pair in r["entries(species:weight)"].strip(",").split(",")]
        tables[int(r["group"])] = np.array([i for i, (_, w) in enumerate(entries) for _ in range(w)]), np.array([sp for sp, _ in entries])

    @lru_cache(None)
    def species(g, k):
        wt, ids = tables[g]
        idx = (len(wt) * ((raw[k:k+n] - 1) / 32767.0)).astype(int)
        return wt[idx], ids[wt[idx]]

    total = paths * n
    z = np.tile(np.arange(n), paths)
    y = np.full(total, -1)
    unsupported = np.zeros(total, dtype=bool)
    scores = np.zeros(total, dtype=np.int64)
    covered = {f: 0 for f in frames}
    for r in rows(prefix, "nodes"):
        f, v = int(r["frame"]), int(r["vertex"])
        if f not in saved or v not in saved[f]:
            continue
        by_path = saved[f].pop(v)
        ids = np.concatenate([p*n + np.flatnonzero(np.unpackbits(np.frombuffer(m.to_bytes((n+7)//8, "little"), dtype=np.uint8), bitorder="little")) for p,m in by_path.items()])
        covered[f] += len(ids)
        if f == end:
            y[ids] = vertices[v][1]
            unsupported[ids] = vertices[v][2]
        actors = []
        for a in filter(None, r["actors"].split(";")):
            ident, node, origin, _, _, sp, g, k, dom = a.split(",")
            if int(sp) < 0:
                idx, values = species(int(g), int(k))
                zz = z[ids]
                if not all(int(dom) & (1 << int(i)) for i in np.unique(idx[zz])):
                    raise ValueError("deferred species inconsistent with edge masks")
                values = values[zz]
            else:
                values = np.full(len(ids), int(sp))
            actors.append(values)
        if f in det and actors:
            sig, inv = np.unique(np.sort(np.stack(actors, axis=1), axis=1), axis=0, return_inverse=True)
            values = np.array([best_score(row, det[f]) for row in sig])
            scores[ids] += values[inv.reshape(-1)]
    if any(v != total for v in covered.values()) or any(saved.values()):
        raise ValueError("checkpoint coverage")
    current = z + y
    def summary(ok):
        return dict(histories=int(ok.sum()), Z=len(np.unique(z[ok])),
                    ZY=len(set(zip(z[ok], y[ok]))), A=len(np.unique(current[ok])))
    report = dict(certified=False, paths=paths, end=end, unsupported=int(unsupported.sum()),
                  unrestricted=summary(y >= 0), detector_groups=sum(map(len, det.values())))
    if reference is not None:
        report["concrete_comparison"] = dict(checks=total*end, missing=0, mismatches=mismatches)
    if any(det.values()):
        best = np.full(int(current.max()) + 1, -1, dtype=np.int64)
        np.maximum.at(best, current, scores)
        report["top_score"] = int(best.max()) / 1e6
        report["top_A"] = np.flatnonzero(best == best.max()).tolist()
        report["scores_by_A_millionths"] = {int(i): int(best[i]) for i in np.flatnonzero(best >= 0)}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "detections", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--hi", type=int, default=5000)
    a = p.parse_args(argv)
    if Path(str(a.graph)+".diagnostic.txt").exists():
        p.error("validation-only snapshot graph")
    result = rank(a.graph, a.detections, a.seed, a.hi)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, separators=(",",":"))
    print(json.dumps({k:v for k,v in result.items() if k != "scores_by_A_millionths"}))


if __name__ == "__main__":
    main()
