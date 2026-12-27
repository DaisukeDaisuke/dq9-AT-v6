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
from validation.prism.micro import FREE, observations
from validation.prism.seeded_passage import update
from micro_slide import interpretations
import cv2 as cv, sys
from dataclasses import replace
from types import SimpleNamespace
from inputs import root, dev, rom, passage

cv.setNumThreads(1)
survey = Survey(rom, dev / "enc.json", dev)
atlas = MapLoads(rom)
maps = resources(rom, [20005, 20006])
rules = load_behaviours(rom)
args = SimpleNamespace(width=8, beam=48, anchor=48)
key = sys.argv[1]
tape = Tape(SEEDS[RUNS[key]], 80000)
(video,) = [p for p in root.glob("*.mp4") if p.stem.endswith("[" + RUNS[key] + "]")]
for p in passage(key):
    if "failed" not in p:
        continue
    fail = p["failed"]
    start, stop, _ = p["window"]
    f = p[fail]["cuts"][-1][0]
    d = p["probe"]["residual"]
    (ob,) = [o for o in d["observations"] if not o["only_this_position"]]
    ff = ob["segment"]
    target = ob["track"]
    frames = decode(video, start, stop)
    tr, fields = survey.read(key, frames, read_player=False)
    west = dict(tr)["F06"]
    if p["origin"] == "F06":
        fields.pop("F05", None)
    data = field_inputs(survey, frames, fields, west + 540)
    del frames
    origin = Support((1 << 60000) - 1)
    for name, (cues, spots) in data.items():
        model = Slide(tape, *maps[20000 + int(name[1:])], rules, motion=Motion(survey.assets), budget=16384)
        src, dest = ("M03", "F06") if name == "F05" else ("F05", "D04")
        (entry,) = (e for e in survey.assets.entries[name] if e["source"] == src)
        box = atlas.walk_edges[name + ">" + dest]["exit_box_q12"]
        rows, report, parents = leg(args, model, cues, spots, survey.assets, name, entry, origin, box)
        assert [[c["f"], c["count"]] for c in report["cuts"]] == p[name]["cuts"]
        if name == fail:
            break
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
    assert [describe(path, cues, scale) for path in paths] == report["paths"]
    lanes = {i: ticks(model, path, entry, box) for i, path in enumerate(paths)}
    names = {}
    frames = {}
    for k in sorted(spots):
        frames[k] = observations(dict(f=k, spots=spots[k]), names, 48, "all")
    assert next(o for o in frames[f] if o.track == target).span == tuple(ob["span"])
    print(start, f, "target", target, "pre", bits_of(parents).bit_count(), flush=True)

    def test(tag, follow=False):
        rows = parents
        prev = f - 3
        end = max(map(max, lanes.values()))
        cuts = []
        born = {}
        deltas = {}
        for k in sorted({i for i in spots if i >= f} | {end}):
            sight = []
            for o in frames.get(k, ()):
                if o.track == target:
                    a, b, c, dz = o.relative
                    l, r = o.span
                    if tag in ["right", "left"]:
                        wide = next(
                            x
                            for x in observations(dict(f=k, spots=spots[k]), names, 57, "all")
                            if x.track == target
                        )
                        if tag == "right":
                            b = wide.relative[1]
                            r += 9
                        else:
                            a = wide.relative[0]
                            l -= 9
                        o = replace(o, relative=(a, b, c, dz), span=(l, r))
                    if tag == "noZ":
                        o = replace(o, relative=(a, b) + FREE[2:])
                    if tag == "noX":
                        o = replace(o, relative=FREE[:2] + (c, dz), span=())
                    if tag == "coarse":
                        o = replace(o, relative=(FREE[0], -1, c, dz), span=())
                    if tag == "omit":
                        o = replace(o, relative=FREE, span=())
                sight.append(o)
            options = interpretations([sight], k, model.budget)
            following = {}
            for i, states in rows.items():
                ts = [t for j, t in lanes[i].items() if prev < j <= k]
                ch = update(model, states, ts, options)
                if ch:
                    following[i] = ch
                if k == f and tag == "omit":
                    for st in ch:
                        for o in sight:
                            actor = next(a for a in st.actors if o.track in a.tracks)
                            born.setdefault(o.track, set()).add(actor.born)
                            deltas.setdefault(o.track, set()).add(
                                (actor.pos[0] - ts[-1].xyz[0], actor.pos[2] - ts[-1].xyz[2])
                            )
            rows = following
            prev = k
            cuts.append((k, bits_of(rows).bit_count()))
            if not rows or not follow:
                break
        print(
            tag,
            cuts[:1],
            cuts[-1:],
            {k: (sorted(v), tuple((min(q), max(q)) for q in zip(*deltas[k]))) for k, v in born.items()},
            flush=True,
        )

    for tag in ["base", "left", "right", "noZ", "noX", "omit", "coarse"]:
        test(tag, tag == "coarse" and start != 5138)
