from predict import *
from micro_slide import Observation
from validation.prism.micro import FREE
from dataclasses import replace
from time import monotonic
from field import sub
from collections import Counter

NW = (FREE[0], -1, FREE[2], -1)
SW = (FREE[0], -1, 1, FREE[3])
west = (10, 51, 88, 147, 145, 256)


def test(start):
    key, stop, target, _ = scenes[start]
    (video,) = [p for p in root.glob("*.mp4") if p.stem.endswith("[" + RUNS[key] + "]")]
    tape = Tape(SEEDS[RUNS[key]], 80000)
    frames = decode(video, start, stop)
    tr, fields = survey.read(key, frames, read_player=False)
    w = dict(tr)["F06"]
    fields.pop("F05")
    data = field_inputs(survey, frames, fields, w + 540)
    del frames
    name = target
    cues, spots = data[name]
    model = Slide(tape, *maps[20006], rules, motion=Motion(survey.assets), budget=16384)
    (entry,) = (e for e in survey.assets.entries[name] if e["source"] == "F05")
    box = atlas.walk_edges["F06>D04"]["exit_box_q12"]
    scale = survey.assets.configs[name]["scale"]
    paths, _ = infer(
        cues, entry, scale, survey.assets, biases=range(-128, 129, 32), beam=48, width=8, exit_box=None
    )
    lanes = {i: ticks(model, path, entry, box) for i, path in enumerate(paths)}
    names = {}
    obs = {k: observations(dict(f=k, spots=spots[k]), names, 48, "all") for k in sorted(spots)}
    origin = Support((1 << 60000) - 1)
    rows = {
        i: {Field(clock=c): origin for c, _ in clock_cells(model.groups, [33] * len(seq))}
        for i, seq in lanes.items()
    }
    prev = -1

    def follow(rows, prev, k, dem, first=None):
        children = {}
        opts = interpretations([dem], k, model.budget)
        if first:
            opts = [tuple(replace(a, first=first) if a.track == 4 else a for a in o) for o in opts]
        for i, ss in rows.items():
            ts = [t for j, t in lanes[i].items() if prev < j <= k]
            new = update(model, ss, ts, opts)
            if new:
                children[i] = new
        return children

    def summary(rows, k, tr=4):
        nodes = defaultdict(int)
        born = defaultdict(set)
        m = bits_of(rows)
        for i, ss in rows.items():
            for st, node in ss.items():
                for a in st.actors:
                    if tr in a.tracks:
                        b = model.nodes[a.birth]["id"]
                        nodes[b] |= node.bits
                        born[b].add(a.born)
        return (m.bit_count(), {b: (v.bit_count(), min(born[b]), max(born[b])) for b, v in nodes.items()})

    def forecast(rows, prev, k, b):
        t0 = monotonic()
        r = follow(rows, prev, k, ())
        t1 = monotonic()
        g = defaultdict(int)
        seen = Counter()
        poses = []
        memo = {}
        wt = set()
        spots0 = defaultdict(int)
        tot = 0
        for i, ss in r.items():
            for st, node in ss.items():
                possible = [a for a in st.actors if model.nodes[a.birth]["id"] == b]
                seen[len(possible)] += 1
                for a in possible:
                    wt.add((a.born, a.group, a.state))
                    spots0[a.born] |= node.bits
                    poses.append(sub(a.pos, lanes[i][k].xyz))
                    for (age,), bits in read_offsets(node, (a.born,), memo=memo).items():
                        for sp in (10, 51, 88, 147):
                            g[sp, age] |= bits & (model.species.get((a.group, sp), 0) << age)
                tot += 1
        print(
            "forecast",
            prev,
            k,
            b,
            bits_of(r).bit_count(),
            "states",
            tot,
            seen,
            sorted(wt),
            {i: v.bit_count() for i, v in g.items()},
            [(round(min(l) / 4096, 2), round(max(l) / 4096, 2)) for l in zip(*poses)],
            "timing ms",
            round((t1 - t0) * 1e3, 2),
            round((monotonic() - t1) * 1e3, 2),
            flush=True,
        )
        return g

    snapshots = {}
    tar = 1110 if start == 10701 else (1074 if start == 6817 else 1272)
    for k in obs:
        if k > tar:
            break
        rows = follow(rows, prev, k, obs[k])
        prev = k
    print("base", start, prev, bits_of(rows).bit_count(), flush=True)
    if start == 10701:
        g1 = forecast(rows, prev, 1111, 20)
        g2 = forecast(rows, prev, 1134, 20)
        print("equal", g1 == g2, flush=True)
        for k in (1111, 1122, 1134):
            for sp in (10, 51, 88, 147):
                v = follow(rows, prev, k, [Observation(5, (sp,), NW)])
                print("NW", k, sp, summary(v, k, 5), bits_of(v) == g1[sp, 0])
        for k in range(1113, 1153, 3):
            if k == 1134:
                rec = forecast(rows, prev, k, 20)
                for name1, req in [
                    ("omit", []),
                    ("only old", [obs[k][0]]),
                    ("only new spec", [Observation(5, (51,), FREE)]),
                    ("only NW", [Observation(5, west, NW)]),
                    ("NW51", [Observation(5, (51,), NW)]),
                    ("NW51+old", [obs[k][0], Observation(5, (51,), NW)]),
                ]:
                    v = follow(rows, prev, k, req)
                    print(name1, summary(v, k, 5), bits_of(v) == rec[51, 0])
            if k == 1152:
                for label, area in [("raw", None), ("SW", SW), ("any", FREE)]:
                    req = [replace(o, relative=area, span=()) if area and o.track == 4 else o for o in obs[k]]
                    v = follow(rows, prev, k, req)
                    print(label, k, summary(v, k), flush=True)
            rows = follow(rows, prev, k, obs[k])
            prev = k
            if k == 1134:
                print("actual", summary(rows, k, 5), bits_of(rows) == rec[51, 0], flush=True)
    elif start == 6817:
        for k in [1110, 1119, 1122, 1137]:
            forecast(rows, prev, k, 18)
        forecast(rows, prev, 1122, 20)
        for mode in ["base", "deadline", "delay", "early", "identity"]:
            r, p = rows, prev
            if mode == "early":
                r = follow(r, p, 1110, [Observation(4, (10,), NW)])
                p = 1110
                print(mode, 1110, summary(r, p), flush=True)
            for k in sorted(obs):
                if k <= prev or k > 1224:
                    continue
                if mode in ("delay", "early", "identity"):
                    dem = [replace(v, relative=FREE, span=()) if v.track == 4 else v for v in obs[k]]
                else:
                    dem = obs[k]
                if k == 1188:
                    forecast(r, p, k, 20)
                r = follow(r, p, k, dem, 1110 if k == 1137 and mode in ("delay", "deadline") else None)
                p = k
                if k <= 1158 or k in [1176, 1188, 1191, 1200, 1224] or not r:
                    print(mode, k, summary(r, p), summary(r, p, 5)[1], flush=True)
                if not r:
                    break
    elif start == 6515:
        for k in [1273, 1274, 1290, 1302]:
            forecast(rows, prev, k, 20)
        for k in sorted(obs):
            if not prev < k <= 1302:
                continue
            if k == 1302:
                g = forecast(rows, prev, k, 20)
            rows = follow(rows, prev, k, obs[k])
            prev = k
        print("actual", summary(rows, k, 6), bits_of(rows) == g[88, 0], flush=True)


for start in list(map(int, sys.argv[1:])):
    test(start)
