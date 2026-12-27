from predict import *
from validation.prism.micro import FREE
from dataclasses import replace
from micro_slide import Observation
from field import sub

NW = (FREE[0], -1, FREE[2], -1)
SW = (FREE[0], -1, 1, FREE[3])
allsp = (10, 51, 88, 147, 145, 256)
start = 6817
key, stop, target, _ = scenes[start]
(video,) = [p for p in root.glob("*.mp4") if p.stem.endswith("[" + RUNS[key] + "]")]
tape = Tape(SEEDS[RUNS[key]], 80000)
frames = decode(video, start, stop)
tr, fields = survey.read(key, frames, read_player=False, selected=("F06",))
w = dict(tr)["F06"]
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


def follow(rows, prev, k, dem):
    children = {}
    opts = interpretations([dem], k, model.budget)
    for i, ss in rows.items():
        ts = [t for j, t in lanes[i].items() if prev < j <= k]
        new = update(model, ss, ts, opts)
        if new:
            children[i] = new
    return children


def summary(rows):
    nodes = defaultdict(int)
    m = bits_of(rows)
    for i, ss in rows.items():
        for st, node in ss.items():
            q = tuple(
                sorted((t, model.nodes[a.birth]["id"]) for a in st.actors for t in a.tracks if t in [4, 5])
            )
            nodes[q] |= node.bits
    return (m.bit_count(), {b: v.bit_count() for b, v in nodes.items()})


for k in obs:
    if k > 1143:
        break
    rows = follow(rows, prev, k, obs[k])
    prev = k
print(prev, summary(rows), flush=True)
ends = {}
for mode in ["old", "loose", "order", "x", "z", "span"]:
    r, p = rows, prev
    for k in sorted((set(obs) | {w + 540})):
        if k <= prev:
            continue
        dem = list(obs.get(k, ()))
        if mode in ("loose", "order", "old", "paired", "pairlater", "lateonly") and 1155 <= k <= 1176:
            dem = [
                replace(a, relative=FREE if mode in ("loose", "old", "lateonly") else SW, span=())
                if a.track == 4
                else a
                for a in dem
            ]
        if mode in ("old", "x", "z", "span") and k == 1146:
            dem.append(Observation(5, allsp, NW))
        if k >= 1155 and mode in ("x", "z", "span"):
            dem = [
                replace(
                    o,
                    relative=(FREE[:2] if mode == "x" else o.relative[:2])
                    + (FREE[2:] if mode == "z" else o.relative[2:]),
                    span=() if mode == "span" else o.span,
                )
                if o.track == 4
                else o
                for o in dem
            ]
        if mode == "lateonly" and k == 1155:
            dem.append(Observation(5, allsp, NW))
        r = follow(r, p, k, dem)
        p = k
        if k in (1146, 1152, 1155, 1158, 1176, 1188, 1200, 1224, 1281, w + 540) or not r:
            print(mode, k, summary(r), flush=True)
        if mode == "old" and k in (1146, 1152, 1155, 1158, 1188):
            for tr in (4, 5):
                vals = [
                    (a.born, *sub(a.pos, lanes[i][k].xyz))
                    for i, ss in r.items()
                    for st in ss
                    for a in st.actors
                    if tr in a.tracks
                ]
                print("ranges", k, tr, [(min(s), max(s)) for s in zip(*vals)])
        if not r:
            break
    if r:
        ends[mode] = bits_of(r)
print("equal ends", list(ends), len(set(ends.values())))
