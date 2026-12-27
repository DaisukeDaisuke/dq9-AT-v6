from predict import *
from player.pin_motion import advance, pixel
from dataclasses import replace
from field import sub
from micro_slide import Observation
from validation.prism.micro import FREE
from collections import Counter

NW = (FREE[0], -1, FREE[2], -1)
SW = (FREE[0], -1, 1, FREE[3])
west = (10, 51, 88, 147, 145, 256)
for start in map(int, sys.argv[1:]):
    key, stop, target, _ = scenes[start]
    (video,) = [p for p in root.glob("*.mp4") if p.stem.endswith("[" + RUNS[key] + "]")]
    tape = Tape(SEEDS[RUNS[key]], 80000)
    cutoff, end, expected = {10701: (1110, 1134, 51), 6515: (1272, 1302, 88)}[start]
    frames = decode(video, start, stop)
    prefix = frames[: cutoff + 1]
    tr, fields = survey.read(key, prefix, read_player=False, selected=("F06",))
    assert ["F05", "F06"] == [t[0] for t in tr][-2:]
    data = field_inputs(survey, prefix, fields, cutoff)
    del prefix
    name = target
    cues, spots = data[name]
    model = Slide(tape, *maps[20006], rules, motion=Motion(survey.assets), budget=16384)
    (entry,) = (e for e in survey.assets.entries[name] if e["source"] == "F05")
    box = atlas.walk_edges["F06>D04"]["exit_box_q12"]
    scale = survey.assets.configs[name]["scale"]
    paths, _ = infer(
        cues, entry, scale, survey.assets, biases=range(-128, 129, 32), beam=48, width=16, exit_box=None
    )

    def extend(p):
        for k in range(cutoff + 1, end + 1):
            cmd = p.commands[-1]
            p = replace(
                p,
                poses=p.poses + (advance(p.poses[-1], cmd, survey.assets.sincos),),
                commands=p.commands + (cmd,),
            )
        return p

    lanes = {i: ticks(model, extend(path), entry, box) for i, path in enumerate(paths)}
    names = {}
    obs = {k: observations(dict(f=k, spots=spots[k]), names, 48, "all") for k in sorted(spots)}
    print("start", start, "cutoff", cutoff, "cmd", [p.commands[-1] for p in paths])
    assert max(obs) == cutoff
    origin = Support((1 << 60000) - 1)
    rows = {
        i: {
            Field(clock=c): origin for c, _ in clock_cells(model.groups, [33] * sum(k <= cutoff for k in seq))
        }
        for i, seq in lanes.items()
    }
    prev = -1

    def follow(rows, prev, k, dem):
        children = {}
        opts = interpretations([dem], k, model.budget)
        for i, ss in rows.items():
            ts = [t for j, t in lanes[i].items() if prev < j <= k]
            new = update(model, ss, ts, opts)
            if new:
                children[i] = new
        return children

    for k in obs:
        rows = follow(rows, prev, k, obs[k])
        prev = k
    assert prev == cutoff

    def stats(rows, k):
        result = []
        for width in [8, 16]:
            r = {i: ss for i, ss in rows.items() if i < width}
            ages = Counter()
            m = bits_of(r)
            t = defaultdict(int)
            memo = {}
            deltas = []
            assign = Counter()
            newborns = Counter()
            seen = Counter()
            G = defaultdict(int)
            total = 0
            ng = 0
            cnt = 0
            for i, ss in r.items():
                for st, node in ss.items():
                    candidates = [a for a in st.actors if model.nodes[a.birth]["id"] == 20]
                    total += 1
                    seen[len(candidates)] += 1
                    NW0 = [
                        a
                        for a in st.actors
                        if a.pos[0] < lanes[i][k].xyz[0] and a.pos[2] < lanes[i][k].xyz[2]
                    ]
                    assign[len(NW0)] += 1
                    for a in candidates:
                        b = model.nodes[a.birth]["id"]
                        newborns[(a.born, b, a.group)] += 1
                        deltas.append(sub(a.pos, lanes[i][k].xyz))
                        cnt += 1
                        for (age,), bits in read_offsets(node, (a.born,), memo=memo).items():
                            ages[age] += 1
                            for sp, wt in model.by_id[a.group]["entries"]:
                                if wt:
                                    t[sp] |= bits & (model.species[a.group, sp] << age)
            print(
                width,
                k,
                len(r),
                m.bit_count(),
                total,
                "new",
                seen,
                "born",
                newborns,
                "age",
                set(ages),
                "NW",
                assign,
                {sp: v.bit_count() for sp, v in t.items()},
                union(t.values()) == m,
                [(round(min(l) / 4096, 2), round(max(l) / 4096, 2)) for l in zip(*deltas)],
                flush=True,
            )
            result.append(t)
        return result

    stats(rows, cutoff)
    keep = None
    for k in [cutoff + 1, cutoff + 2, end]:
        r = follow(rows, cutoff, k, ())
        now = stats(r, k)
        if k == cutoff + 2:
            keep = now
    print("forecast equality", now == keep)
    # Only now inspect the subsequent frames. No fresh pin inference used for updating the fields.
    _, actual = survey.read(key, frames[: end + 1], read_player=False, selected=("F06",))
    cc, sp = field_inputs(survey, frames[: end + 1], actual, end)[name]
    print("end actual", [(s["id"], s["segment"], s["x"], s["y"], s["bound"]) for s in sp[end]])
    for width in (8, 16):
        err = []
        for i in rows:
            if i >= width:
                continue
            err.append(
                max(
                    max(abs(u - pixel(v, scale)) for u, v in zip(c.pin, lanes[i][c.f].xyz[::2]))
                    for c in cc
                    if c.f > cutoff and c.pin
                )
            )
        print("pin max", width, err)
    modes = ["region", "sector", "species", "new_at_end"]

    def tail(mode):
        par = rows
        pr = prev
        labels = dict(names)
        for k in sorted(sp):
            if k <= cutoff:
                continue
            o = observations(dict(f=k, spots=sp[k]), labels, 48, "all")
            if mode == "new_at_end":
                if k != end:
                    continue
                dem = [o[-1]]
            elif mode == "region":
                if k != end:
                    continue
                dem = [Observation(100, (expected,), NW)]
            elif mode == "old":
                dem = [v for v in o if k != end or v.track in names.values()]
            elif mode == "pixel":
                dem = [v if v.track in names.values() else replace(v, relative=NW, span=()) for v in o]
            elif mode == "sector":
                if k != end:
                    continue
                dem = [Observation(100, west, NW)]
            elif mode == "species":
                if k != end:
                    continue
                dem = [Observation(100, (expected,), FREE)]
            else:
                dem = o
            par = follow(par, pr, k, dem)
            pr = k
            if not par:
                break
        for j, width in enumerate([8, 16]):
            b = bits_of({i: ss for i, ss in par.items() if i < width})
            expect = keep[j][expected]
            print(mode, pr, width, b.bit_count(), b == expect, (b & ~expect).bit_count(), flush=True)

    for mode in modes:
        tail(mode)
