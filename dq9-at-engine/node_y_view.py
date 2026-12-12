"""Observation-rooted view of a seed-independent node/Y graph.

Input observations are positive, simultaneous hypotheses at each sampled
frame, not a claim that all actors are visible. No guest trace is read.
Without a seed, the view overapproximates raw-guard consistency; with a
seed, every surviving Z is checked against the exact saved raw classes.
The approximate field model is never a safe exclusion certificate.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def rows(prefix, suffix):
    with Path(str(prefix) + suffix).open(encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter="\t")


def read_graph(prefix):
    meta, = rows(prefix, ".meta.tsv")
    if meta["complete"] != "1" or meta["seed_filtered"] != "0":
        raise ValueError("complete seed-independent graph required")
    end = int(meta["target_frame"])
    if int(meta["last_frame"]) != end:
        raise ValueError("partial epoch")
    vertices = []
    for r in rows(prefix, ".vertices.tsv"):
        if int(r["id"]) != len(vertices):
            raise ValueError("noncontiguous vertex IDs")
        vertices.append(tuple(int(r[k]) for k in ("frame", "Y", "unsupported")))
    groups = {}
    for r in rows(prefix, ".groups.tsv"):
        g = int(r["group"])
        if g in groups:
            raise ValueError("ambiguous group")
        groups[g] = tuple(tuple(map(int, x.split(":")))
                          for x in r["entries(species:weight)"].strip(",").split(","))
    snapshots = {}
    for r in rows(prefix, ".nodes.tsv"):
        v = int(r["vertex"])
        if v in snapshots or vertices[v] != tuple(int(r[k]) for k in ("frame", "Y", "unsupported")):
            raise ValueError("invalid checkpoint")
        actors = []
        for a in filter(None, r["actors"].split(";")):
            ident, node, birth, x, z, sp, group, sy, domain = a.split(",")
            actors.append((int(ident), int(node), int(birth), float(x), float(z),
                           int(sp), int(group), int(sy), int(domain)))
        snapshots[v] = actors
    return end, vertices, groups, snapshots


def evaluate(prefix, observations, seed=None, lo=0, hi=5000):
    end, vertices, groups, snapshots = read_graph(prefix)
    by_frame = defaultdict(list)
    for obs in observations:
        f = int(obs["frame"])
        if not 1 <= f <= end:
            raise ValueError("observation outside epoch")
        if not obs.get("species") and not obs.get("nodes") and "xz" not in obs:
            raise ValueError("empty positive observation")
        if "xz" in obs and (len(obs["xz"]) != 2 or not math.isfinite(obs["radius"]) or obs["radius"] < 0):
            raise ValueError("invalid position interval")
        by_frame[f].append(obs)
    checkpoint_counts = defaultdict(int)
    vertex_counts = defaultdict(int)
    for v in snapshots:
        checkpoint_counts[vertices[v][0]] += 1
    for f, _, _ in vertices:
        vertex_counts[f] += 1
    for f in by_frame:
        if not checkpoint_counts[f] or checkpoint_counts[f] != vertex_counts[f]:
            raise ValueError(f"observation frame {f} was not fully saved")
    if not 0 <= lo <= hi:
        raise ValueError("invalid AT range")
    n = hi - lo + 1 if seed is not None else 1
    full = (1 << n) - 1
    raw = []
    tables = {}
    if seed is not None:
        s = seed
        for i in range(hi + max(y for _, y, _ in vertices) + 1):
            if i >= lo:
                raw.append((s >> 16) & 32767)
            s = (s * 0x41c64e6d + 0x3039) & 0xffffffff
        for r in rows(prefix, ".classes.tsv"):
            table = bytearray(32768)
            for interval in filter(None, r["raw_intervals"].split(",")):
                a, b = map(int, interval.split("-"))
                table[a:b+1] = b"\1" * (b-a+1)
            tables[int(r["shape"]), int(r["class"])] = table

    def mask_for(y, table):
        if all(table):
            return full
        b = bytearray((n+7)//8)
        for i in range(n):
            if table[raw[i+y]]:
                b[i//8] |= 1 << (i%8)
        return int.from_bytes(b, "little")

    @lru_cache(None)
    def guard(y, shape, cls):
        return full if seed is None else mask_for(y, tables[shape, cls])

    @lru_cache(None)
    def species_mask(group, sy, domain, wanted):
        entries = groups[group]
        allowed = [bool(domain & (1 << i)) and (not wanted or sp in wanted)
                   for i, (sp, wt) in enumerate(entries)]
        if not any(a and wt > 0 for a, (_, wt) in zip(allowed, entries)):
            return 0
        if seed is None:
            return full
        weighted = [a for a, (_, wt) in zip(allowed, entries) for _ in range(wt)]
        table = bytearray(32768)
        for r in range(32768):
            i = int(len(weighted)*((r-1)/32767.0))
            if 0 <= i < len(weighted):
                table[r] = weighted[i]
        return mask_for(sy, table)

    def actor_mask(a, o):
        _, node, _, x, z, sp, group, sy, domain = a
        if o.get("nodes") and node not in o["nodes"]:
            return 0
        if "xz" in o and math.hypot(x-o["xz"][0], z-o["xz"][1]) > o["radius"]:
            return 0
        wanted = tuple(sorted(set(o.get("species", []))))
        return species_mask(group, sy, domain, wanted) if sp < 0 else full if not wanted or sp in wanted else 0

    def observation_mask(actors, obs):
        masks = [[actor_mask(a, o) for a in actors] for o in obs]
        masks.sort(key=lambda m: sum(bool(x) for x in m))
        def assign(i, used, mask):
            if not mask or i == len(masks):
                return mask
            result = 0
            for j, m in enumerate(masks[i]):
                if not used & (1 << j):
                    result |= assign(i+1, used | (1 << j), mask & m)
            return result
        return assign(0, 0, full)

    allowed = {v: observation_mask(a, by_frame[vertices[v][0]])
               for v, a in snapshots.items() if vertices[v][0] in by_frame}
    # Exact context IDs carry both incoming and outgoing relations. Equal Y
    # alone is not permission to exchange occupations or species expressions.
    reach = [0]*len(vertices)
    reach[0] = full
    supported_edges = []
    for r in rows(prefix, ".edges.tsv"):
        u, v = int(r["parent"]), int(r["child"])
        if v <= u or vertices[u][0] >= vertices[v][0]:
            raise ValueError("non-topological or dormant edge")
        m = reach[u] & allowed.get(v, full)
        if not m:
            continue
        if seed is not None:
            for t in filter(None, r["requests(y:shape:class:consumes:site)"].split(",")):
                y, shape, cls, _, _ = t.split(":")
                m &= guard(int(y), int(shape), int(cls))
                if not m:
                    break
        if m:
            reach[v] |= m
            supported_edges.append((u, v, m))
    back = [0]*len(vertices)
    final = defaultdict(int)
    for v, (f, y, _) in enumerate(vertices):
        if f == end and reach[v]:
            back[v] = reach[v]
            final[y] |= reach[v]
    edges = 0
    for u, v, m in reversed(supported_edges):
        m &= back[v]
        if m:
            back[u] |= m
            edges += 1
    frames = {}
    for f in sorted(checkpoint_counts):
        matches = [v for v in snapshots if vertices[v][0] == f and back[v]]
        patterns = {tuple(sorted(a[1] for a in snapshots[v])) for v in matches}
        frames[f] = dict(contexts=len(matches), node_patterns=len(patterns),
                         examples=sorted(patterns)[:12],
                         Y=sorted({vertices[v][1] for v in matches}))
    joint = []
    if seed is not None:
        for y, mask in sorted(final.items()):
            while mask:
                low = mask & -mask
                z = lo + low.bit_length()-1
                joint.append([z, y, z+y])
                mask ^= low
    return dict(certified=False, mode="structural" if seed is None else "seeded_model",
                raw_consistency="overapproximation" if seed is None else "checked",
                end=end, supported_contexts=sum(bool(b) for b in back),
                supported_edges=edges, final_Y=sorted(final),
                checkpoints=frames, model_joint=joint if seed is not None else None,
                unresolved_initial_AT=[lo,hi] if seed is not None else None,
                note="positive within-frame hypotheses only; no cross-frame identity or safe exclusion")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=5000)
    a = p.parse_args()
    result = evaluate(a.graph, json.loads(a.observations.read_text(encoding="utf-8")),
                      a.seed, a.lo, a.hi)
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "model_joint"}))
