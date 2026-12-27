from validation.prism.auto_passage import (
    decode,
    RUNS,
    SEEDS,
    Survey,
    MapLoads,
    Tape,
    resources,
    load_behaviours,
    Motion,
    Slide,
    Support,
    leg,
    field_inputs,
    bits_of,
    handoff,
)
from validation.prism.pin_passage import infer, ticks, describe
from validation.prism.micro import observations
from validation.prism.seeded_passage import update
from micro_slide import interpretations
from field_slide import read_offsets
from field import Field, Unresolved
from relative_field import clock_cells
from collections import defaultdict
from run import union
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import cv2 as cv, sys
from inputs import root, dev, rom, passage

cv.setNumThreads(1)
args = SimpleNamespace(width=8, beam=48, anchor=48)
survey = Survey(rom, dev / "enc.json", dev)
atlas = MapLoads(rom)
maps = resources(rom, [20005, 20006])
rules = load_behaviours(rom)
scenes = {
    10701: ("SaCQ", 10751, "F06", [1005, 1101, 1110, 1116, 1122, 1125, 1128, 1131, 1134, 1140, 1152]),
    6817: ("xFM", 6867, "F06", [1107, 1110, 1119, 1122, 1128, 1137, 1158]),
    5138: ("xFM", 5194, "F05", [720, 729, 756, 759, 765, 768]),
    5856: ("Qi6", 5912, "F06", [1239, 1254, 1272, 1278, 1284, 1287]),
    6515: ("SaCQ", 6571, "F06", [1119, 1254, 1269, 1290, 1296, 1302, 1314]),
    11769: ("SaCQ", 11825, "F06", [1173, 1188, 1254]),
    11921: ("xFM", 11977, "F06", [1248, 1263, 1305]),
    10828: ("Qi6", 10884, "F06", [1044, 1053, 1068]),
}


def stats(model, lanes, rows, k, previous):
    rec = defaultdict(int)
    memo = {}
    detail = defaultdict(int)
    then = monotonic()
    a0 = bits_of(rows)
    for i, ss in rows.items():
        x, y, z = lanes[i][k].xyz
        for st, node in ss.items():
            ident = tuple(
                (
                    a.born,
                    model.nodes[a.birth]["id"],
                    a.group,
                    model.nodes[a.held]["id"],
                    a.pos[0] - x,
                    a.pos[1] - y,
                    a.pos[2] - z,
                    a.seen,
                    a.tracks,
                    a.state,
                )
                for a in st.actors
            )
            if len(memo) > 12000:
                memo.clear()
            offs = read_offsets(node, tuple(a.born for a in st.actors), memo=memo)
            assert union(offs.values()) == node.bits
            for ages, mask in offs.items():
                detail[i, ident, ages] |= mask
                for r, age in zip(ident, ages):
                    born, b, g, h, dx, dy, dz, seen, tracks, state = r
                    entry = {(sp) for sp, w in model.by_id[g]["entries"] if w}
                    allbits = 0
                    for sp in entry:
                        m = mask & (model.species[g, sp] << age)
                        if m:
                            assert seen == 0 or sp == seen
                            rec[b, sp, tracks, dx < 0, dz < 0, born > previous] |= m
                            allbits |= m
                    assert allbits == mask
    print(
        k,
        "prior cut",
        previous,
        "no obs",
        a0.bit_count(),
        "states",
        sum(map(len, rows.values())),
        "joint",
        len(detail),
        "sec",
        round(monotonic() - then, 2),
        flush=True,
    )
    for site, mask in sorted(rec.items()):
        print("site", site, mask.bit_count())


def run(start):
    key, stop, target, targets = scenes[start]
    (video,) = [p for p in root.glob("*.mp4") if p.stem.endswith("[" + RUNS[key] + "]")]
    tape = Tape(SEEDS[RUNS[key]], 80000)
    frames = decode(video, start, stop)
    tr, fields = survey.read(key, frames, read_player=False)
    west = dict(tr)["F06"]
    if start not in [5138, 5856]:
        fields.pop("F05", None)
    data = field_inputs(survey, frames, fields, west + 540)
    del frames
    origin = Support((1 << 60000) - 1)
    for name, (cues, spots) in data.items():
        model = Slide(tape, *maps[20000 + int(name[1:])], rules, motion=Motion(survey.assets), budget=16384)
        src, dest = ("M03", "F06") if name == "F05" else ("F05", "D04")
        (entry,) = (e for e in survey.assets.entries[name] if e["source"] == src)
        box = atlas.walk_edges[name + ">" + dest]["exit_box_q12"]
        if name == target:
            break
        rows, report, parents = leg(args, model, cues, spots, survey.assets, name, entry, origin, box)
        origin = handoff(model, rows, atlas.load("F06").draws)
    scale = survey.assets.configs[name]["scale"]
    paths, _ = infer(
        cues,
        entry,
        scale,
        survey.assets,
        biases=range(-128, 129, 32),
        beam=48,
        width=8,
        exit_box=box if name == "F05" else None,
    )
    lanes = {i: ticks(model, path, entry, box) for i, path in enumerate(paths)}
    names = {}
    rows = {
        i: {Field(clock=c): origin for c, _ in clock_cells(model.groups, [33] * len(seq))}
        for i, seq in lanes.items()
    }
    prev = -1

    def follow(k, opts):
        children = {}
        for i, ss in rows.items():
            ts = [t for j, t in lanes[i].items() if prev < j <= k]
            new = update(model, ss, ts, opts)
            if new:
                children[i] = new
        return children

    refs = dict(next(p for p in passage(key) if p["window"][0] == start)[target]["cuts"])
    for k in sorted(set(spots) | set(targets)):
        if k in targets:
            try:
                stats(model, lanes, follow(k, [()]), k, prev)
            except Unresolved as e:
                print("unresolved", k, str(e), flush=True)
        if k not in spots:
            continue
        demand = observations(dict(f=k, spots=spots[k]), names, 48, "all")
        rows = follow(k, interpretations([demand], k, model.budget))
        a = bits_of(rows).bit_count()
        assert a == refs[k], (a, k, refs[k])
        prev = k
        if k in targets:
            print("after", k, a, [(o.track, o.species) for o in demand], flush=True)
        if k >= max(targets) or not rows:
            break


if __name__ == "__main__":
    for start in map(int, sys.argv[1:]):
        run(start)
