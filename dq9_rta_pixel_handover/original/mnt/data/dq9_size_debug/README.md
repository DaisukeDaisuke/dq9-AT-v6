# DQ9 ROI weight/physical-size diagnostic

No gradients, no RAM/Lua truth, no new screenshot captures in this experiment.
Replayed the already captured v9 pixels from 78000 (30 s), 98800 (30 s),
195000 (60 s), plus previously reserved 160000/190000 intervals. Actual ORT
1.21 CPU runtime, stride 10, state fed back. 714 original evaluation times
and 232 additional times per replay. Original 714/714 detection frames
reproduced (counts, scores within 1e-4, species).

## Weight debugging

`size_probe.py` adds output tensors to the original class-agnostic detector,
without changing its weights. It reconstructs exact RBF activations and all
seven head outputs from pixel patches and ONNX initializers. `weight_trace.json`
records the 28 original output boxes at six user-reviewed frames, largest
score contributions, raw offsets and width/height, biases and reconstruction
errors (max ~3e-6). The first head is a regularized regression score, not a
calibrated probability. Its absolute scale is not encoded: A/B/W shared at
16/32/64 anchors, same normalized 16x16 patch representation. Width/height
biases .495231/.706684 imply ~7.92 x 11.31 pixels even with zero hidden
activation at the smallest 16-pixel anchor. The box regression was fitted
only on positive examples, not required to predict zero extent for background.
The graph clamps dimension ratios to [.15,1.4], checks area>9, and then uses
IoU>.35 suppression; a small part within a larger box can evade this NMS.
Stage two resizes to 24x24 without original absolute size.

## Physical geometry

Uses original JPN ROM, validates actual overlay17 instruction words at
0x021a2d94 and reads 0x10a from 0x021a2e3c; ordinary natural creator scale
266/4096. Cross-check source: dqix-decomp v4 `func_020a27cc.cpp`,
`func_0202e5d8.cpp`, `func_0202e9a4.cpp`, `Object3D.cpp` (scale setter and
GX draw); maplist9 F01/F03 preset 0. Scale argument 0 defaults to unity in
creator, tested species all scale argument 0/1. Existing source-derived
scale reader `dq9-AT/web/monster-source-scale.mjs` gives matching instruction
words. ROM meshes from existing CPU decoder, unnormalized native coordinates.
21 species, including ID3 metal slime; each sampled bind/stand/run pose,
8 yaws, 100 horizontal depth samples (2..65), 4 assumed eye heights
5.6..11.6, ordinary camera tilt and focal ~358.98px. This is a sampled
flat-ground projection envelope, NOT a mathematically guaranteed lower
bound; not native bit-exact raster, does not determine camera pose or world
position. Includes triangle extents, not exact alpha-visible bounds.
Model bounds can be inaccurate; unsupported billboard IDs 7 and 26 fail
open, spawn/occlusion/terrain not solved. Screen-edge boxes fail open.
Runtime interpolates by ROI center y, applies `.85 * min_height - 1.5`
clamped at zero. Margin chosen by author before replay, not fitted to
held-out labels. A separate exploratory width comparison in
`width_sensitivity.json` uses same margin on the fixed original detections.
No metal slime visible in the evaluation; model projection only.

## Weight change and evaluation

`evaluate_sizes.py`: score-head residual direct solve, no other weights
modified. 78000 grid only: 98 IoU>=.5 positive anchors, 800 IoU<.1 negative
anchors (ignore areas excluded, ambiguous skipped). Use ridge .01 with
balanced positive/negative weights; residual target 0 for positives, cap
negative scores toward .45. All 1024 old/new coefficients and bias in
`head_delta.json`; `corrected_head.onnx` is the fused cached teacher graph
with score head only patched. It remains an experimental candidate; do not
adopt blindly. No held-out labels in weight generation. Size gate on winning
species does not force a fallback class. Containment suppression: smaller
area <.5 of larger and >=.9 contained, stronger larger score. Different
actual objects can overlap; not guaranteed identity resolution.

`metrics.json`: fixed stream ablations and actual state-feedback replays.
Dev 78000 18 observations, held-out (relative to this correction) 98800 13,
195000 8, 160000 25, 190000 11. Previous visual labels only, repeated
observations not distinct individuals; reused story movie/validation data,
not a pristine independent test. ROI match IoU>=.3, same label policy as
prior test. 75 annotated observations; no label violates the proposed
height threshold on its ground-truth species/box. This does not guarantee
actual detector boxes or unknown/occluded objects will pass. At fixed
same threshold, original ROI TP/FP 34/204, geometry state-feedback 34/104,
head-only 31/67, combined 31/45. Strict species+location TP=23 in all four.
Held-out excluding 78000: original 16/152, geometry 16/78, head-only
13/54, combined 13/35. Correctly classified/located count is still only
23/75, no claim of practical accuracy. 197360 night 15->13->4 outputs,
remaining NPC and foliage; bubble slime billboard fail-open contributes.
99390 momon and player-sized / near-overlapping boxes remain. 98800
tracking still 0/18 transitions for geometry and combined. `review.jpg`
is the actual six selected frames from all three replays, not illustration.

## Reproduce

The scripts intentionally depend on the prior project runtime directories
`/mnt/data/dq9_dynamic_scale`, `/mnt/data/dq9_dynamic_teacher`,
`/mnt/data/dq9_capacity`, `/mnt/data/dq9_weight_diagnosis`,
`/mnt/data/dq9_silhouette_probe`, `/mnt/data/dq9_position_poc`, their
dependencies and teacher atlas files under /tmp. No ROM is distributed.
Adapt paths outside original research workspace. Run `python size_probe.py`,
`python evaluate_sizes.py`, `python review.py`. Existing ONNX native ABI
binding may emit duplicate schema-registration warnings when torch has also
loaded its ONNX libraries; inference completed, exact tensor comparison
passed. Final print-loop KeyError in initial replay occurred after all
results saved, fixed in included code. No GPU timing, no production/browser
integration, no GitHub changes.