"""Validation only: measure geometry stability across v9 AT counterfactuals.

No Lua visibility, truth coordinates or RAM are passed to the production model.
All guest queries and AT modifications are confined to this diagnostic.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess

from capture import check_checkpoint
from guest_identification import jump


def run(a, z):
    root = a.out / str(z)
    root.mkdir(parents=True, exist_ok=True)
    meta = Path(str(a.dst) + ".meta").read_text(encoding="utf-8").split()
    cmd = [str(a.exe), str(a.rom), str(a.movie), "--restore", str(a.dst)]
    if meta[4] == "1":
        cmd += ["--seed", meta[5]]
    if a.allow_crc_mismatch:
        cmd += ["--allow-crc-mismatch"]
    with subprocess.Popen(cmd, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, encoding="utf-8") as p:
        def recv():
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("guest exited")
                if line.startswith("{"):
                    obj = json.loads(line)
                    if obj.get("ok") is False:
                        raise RuntimeError(obj)
                    return obj
        def send(s):
            p.stdin.write(s + "\n")
            p.stdin.flush()
            return recv()
        def mem(ptr, count):
            return bytes.fromhex(send(f"memory {ptr} {count}")["hex"])
        try:
            start = recv()
            origin = send(f"step {a.offset}") if a.offset else start
            assert origin["at"] == jump(a.seed, origin["atDraws"])
            shift = send(f"at-shift {(z-origin['atDraws']) & 0xffffffff}")
            assert shift["written"] == jump(a.seed, z)
            rows = []
            for i in range(0, a.frames + 1, a.stride):
                s = send(f"step {a.stride}") if i else send("status")
                y = s["atDraws"] - origin["atDraws"]
                if s["atResets"] != origin["atResets"] or s["at"] != jump(a.seed, z+y):
                    raise RuntimeError("seed epoch changed")
                assert s["frame"] == origin["frame"] + i
                actors = send("actors")
                leader = mem(actors["leaderPtr"], 0xbc)
                party = []
                for ptr in struct.unpack("<4I", mem(0x020f33e0, 16)):
                    if 0x02000000 <= ptr <= 0x023ffe00:
                        b = mem(ptr, 0x60)
                        party.append([struct.unpack_from("<H", b, 6)[0],
                                      *struct.unpack_from("<3i", b, 0x44),
                                      struct.unpack_from("<i", b, 0x54)[0]])
                    else:
                        party.append(None)
                times = list(struct.unpack("<6I", mem(0x020f378c, 24)))
                loop = struct.unpack("<I", mem(0x02114af0, 4))[0]
                nodes, species = [], []
                for m in actors["monsters"]:
                    b = mem(m["ptr"], 0xba)
                    node = struct.unpack_from("<H", b, 0xb8)[0]
                    zone = struct.unpack_from("<H", b, 6)[0]
                    nodes.append((zone, node))
                    species.append((zone, node, m["species"]))
                rows.append(dict(frame=s["frame"], Y=y,
                                 player=[*struct.unpack_from("<3i", leader, 0x44),
                                         struct.unpack_from("<i", leader, 0x54)[0]],
                                 zone=struct.unpack_from("<H", leader, 6)[0],
                                 party=party, times=times, loop=loop,
                                 nodes=sorted(nodes), species=sorted(species)))
            return origin["atDraws"], rows
        finally:
            if p.poll() is None:
                try:
                    send("quit")
                except Exception:
                    p.kill()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "rom", "movie", "dst", "out"):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--allow-crc-mismatch", action="store_true")
    a = p.parse_args()
    if a.stride <= 0 or a.frames <= 0 or a.frames % a.stride:
        p.error("positive frames must be divisible by stride")
    if len(set(a.indices)) != len(a.indices) or min(a.indices) < 0:
        p.error("indices must be distinct and nonnegative")
    check_checkpoint(a.dst)
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        results = dict(zip(a.indices, pool.map(lambda z: run(a, z), a.indices)))
    base = next(iter(results.values()))[0]
    if base not in results:
        raise RuntimeError("include the unmodified origin index for comparison")
    ref = results[base][1]
    def exogenous(r):
        return (r["player"], r["zone"], r["party"], r["times"], r["loop"])
    first_difference = {
        z: next((r["frame"] for r,t in zip(results[z][1], ref)
                 if exogenous(r) != exogenous(t)), None)
        for z in a.indices
    }
    fixed = [z for z in a.indices if first_difference[z] is None]
    cohorts = {}
    for z in a.indices:
        key = json.dumps([exogenous(r) for r in results[z][1]], separators=(",", ":"))
        cohorts.setdefault(key, []).append(z)
    comparisons = []
    for indices in cohorts.values():
        if len(indices) < 2:
            continue
        counts = {}
        for field in ("nodes", "species", "Y"):
            hist = [Counter(json.dumps(results[z][1][i][field]) for z in indices)
                    for i in range(len(ref))]
            counts[field] = dict(all_equal=sum(len(h)==1 for h in hist),
                                 modal_total=sum(max(h.values()) for h in hist),
                                 max_patterns=max(map(len,h)))
        comparisons.append(dict(indices=indices, samples=len(ref), counts=counts,
                                final=[dict(Z=z,Y=results[z][1][-1]["Y"],
                                            A=z+results[z][1][-1]["Y"])
                                       for z in indices]))
    summary = []
    # A candidate whose protagonist differs must not be silently counted
    # as a counterexample under the same protagonist trajectory.
    shared = set(a.indices)
    for i, r in enumerate(ref):
        shared = {z for z in shared if exogenous(results[z][1][i]) == exogenous(r)}
        c = [results[z][1][i] for z in shared]
        node_hist = Counter(tuple(map(tuple, x["nodes"])) for x in c)
        summary.append(dict(frame=r["frame"], shared=len(c),
                            node_patterns=len(node_hist),
                            modal_nodes=max(node_hist.values(), default=0),
                            reference_nodes=node_hist[tuple(map(tuple, r["nodes"]))],
                            species_patterns=len({tuple(map(tuple,x["species"])) for x in c}),
                            Y_values=len({x["Y"] for x in c}),
                            Y_min=min(x["Y"] for x in c), Y_max=max(x["Y"] for x in c)))
    report = dict(origin=ref[0]["frame"], base=base, indices=a.indices,
                  stride=a.stride, exact_every_frame=a.stride==1,
                  first_exogenous_difference=first_difference,
                  full_interval_cohort=fixed, comparisons=comparisons, samples=summary)
    (a.out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for z, (_, rows) in results.items():
        (a.out/str(z)/"trace.json").write_text(json.dumps(rows), encoding="utf-8")
    print(json.dumps(summary[-1]))


if __name__ == "__main__":
    main()
