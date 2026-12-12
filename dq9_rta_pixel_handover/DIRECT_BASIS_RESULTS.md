# Direct internal ONNX basis repair — 2026-12-12

## Scope
No gradients, backpropagation, learned optimizer, new candidate generation,
tracking changes or host-side protagonist filters. Existing ONNX and the
original builders remain unchanged. All experiments operate on the internal
local ROI features and presence rows. Do not use the new models as default yet.

Base archive SHA256:
`480796ba95a5d36560f22d5e8e9cbf87e3797b4f9585c8a3a0e1b12fe4162be8`.
The base archive's 900 manifest payloads and the manifest itself were compared
byte-for-byte with the working copy: no changes. The original 20 models
reconstructed with exact saved SHA256. ROM SHA256:
`b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d`.
The two video volumes currently provide the full declared 681711241-byte MKV.
Only selected clips were decoded and evaluated; no whole-video identity or
accuracy claim. The original video/ROM/derived atlas/decoded clips are not
included.

## Direct edits
1. `direct_basis_repair.py`: existing 128-D local activations, 88 matched
   foreground/background ROM pairs per scale, real positive/nearby
   competitor pairs. Expand the original k16/k32/k64 RBF B,b and presence W.
   All original ONNX nodes are byte identical, position rows and original
   coefficients preserved. Closed-form ridge coefficient solve.
2. `direct_projection_repair.py`: preprojection 864-D receptive fields
   (54 channels x 4 x 4). Derive 48-D whitened foreground-change filters
   by SVD, either from full feature space or orthogonal complement of the
   old 128-D projection. Add internal Conv/RBF features to the existing
   presence head, not a second detector. Original regression coefficients
   and original tensors except expanded W are unchanged.
3. `direct_constrained_repair.py`: non-gradient linear program with hard
   preservation inequalities for 34343 non-positive sampled features.
4. `direct_scale_ablation.py`: only k64 contributed the new correct box and
   all three additional unmatched detections in secondary evaluation.
5. `direct_k64_diverse.py`: expand ROM to 22 species, 1056 clips, 176 matched
   synthetic pairs, 24 real pairs, 76 real label frames in 25 intervals.
   Exclude dark/cutscene-like backgrounds from composition, diversify scene
   and species. All 16737 non-positive sampled k64 features constrained.
   Direct linear program, paired RBF coefficient L1 budget 0.5 or 1.
   The selected full-subspace 0.5 model changes only k64 internal weights
   and its feature branch. The extra presence contribution is bounded in
   magnitude by 0.5 for any input, since each RBF difference is in [-1,1].
   This is a mathematical bound, not a guarantee of correct recognition.

## Results
Counts are one-to-one ROI matches at IoU >= .3 using the same old NMS and
threshold .625. Unmatched boxes are not automatically true false positives
because labels are incomplete. Frame counts are not independent actors.
Validation (26 labeled frames) and secondary (9 labeled frames) are from
the same RTA recording and were reused for selection/diagnosis. Historical
late (5 labeled frames) is excluded from coefficient construction/selection
for the diverse model, but not a new independent recording.

| variant | validation TP / unmatched / FN | secondary TP / unmatched / FN |
|---|---|---|
| base | 5 / 1 / 7 | 0 / 6 / 6 |
| ROM RBF ridge .005 x1 | 5 / 1 / 7 | 0 / 4 / 6 |
| null projection ridge .005 x.5 | 5 / 1 / 7 | 1 / 9 / 5 |
| constrained null x.5 | 5 / 1 / 7 | 0 / 8 / 6 |
| diverse k64 full budget .5 | 5 / 1 / 7 | 1 / 6 / 5 |

At 657.8s (segment 655 frame 14), new box [29.9955,112.6906,39.6889,54.3583],
score .633025, covers the actual monster, visually inspected. At 705.8s
the earlier k64 projection added three grass/flower boxes; the selected
diverse model adds none at that labeled frame. At 249s no improvement in
final detection, Top96 best IoU .338021 unchanged for the selected diverse
model. Historical late: base and selected 0 / 1 / 4; mean best Top96 IoU
.485640 -> .507542. No claims of new independent monster births.

Fused path (unchanged router, bank, physical policy and tracking) on six
4-second clips, 120 frames: known detections 9 -> 9, unknown ROI count
40 -> 43. At 657.8s correct new ROI has species null, missing teachers.
At 705s clip unknown count 31 -> 32 (two additional grass-side candidates at
frame 7, one fewer candidate at frame 8); at 325s clip 4 -> 5. Thus the labeled
frame improvement alone is not enough for default deployment or AT evidence.
No new confirmed species or AT observation. No full-video precision claim.

## Restore (no ROM/video)
Use the original BUILD.md dependency setup. From repository's
dq9_rta_pixel_handover or the original ZIP root, place these new files
there and run:
```
python rebuild_models.py
python restore_direct_experiment.py
```
`DIRECT_WEIGHT_PAYLOAD.npz` contains 86 distinct tensors, and the
`DIRECT_WEIGHT_INDEX.json` reconstructs all 14 original parameter files.
The unchanged old RBF prefixes are read from the rebuilt base detector.
`DIRECT_MODEL_SHA256SUMS` checks all 41 experimental ONNX files. A clean
extraction of the original archive plus the saved payload was used to
rebuild original 20 and new 41 models; all hashes matched. No ROM or video
required for this path. The new builder sources are included unchanged
from the final working versions.

## Numeric recomputation (separate copy)
Restore ROM and MKV according to original BUILD.md. Extract 4-second clips
at fps=5, 512x192, BGR24 to clips/<start>.raw using FFmpeg; include FIT, VAL,
TEST, 248.6, EXTRA and LATE constants in the provided scripts. E.g.
```
ffmpeg -v error -ss 655 -i DQ9RTA_merged.mkv -t 4 -vf fps=5,scale=512:192:flags=area -pix_fmt bgr24 -f rawvideo clips/655.raw
python render_basis_atlas.py game.nds basis_atlas
python render_basis_atlas.py game.nds diverse_atlas 1,4,7,20,23,30,32,43,56,57,63,12,144,29,80,142,78,22,51,88,10,147
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python direct_basis_repair.py --fit --evaluate
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python direct_projection_repair.py --gather --fit --evaluate
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python direct_constrained_repair.py --fit --evaluate
python direct_scale_ablation.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python direct_k64_diverse.py --fit --evaluate
python direct_k64_fused_verify.py --evaluate
```
Rerunning linear solves/renderer may differ numerically on other library
versions; use saved tensor payload for byte-exact ONNX restoration.
The fit activations, atlas, decoded video and ROM are regenerable and omitted.
Keep full audits, provenance, and failed model weights. The previous
DIRECT_HEAD_RESULTS.md describes a separate prior experiment whose exact
builder and parameter files were not present in this runtime; this package
does not claim to reconstruct those missing prior files.

## Decision
The selected diverse k64 model is a diagnostic improvement on one labeled
observation without added unmatched boxes in that labeled comparison. It
is not safe to replace the default yet: no independent recording, teacher
coverage incomplete, and full-segment unknown detections increase. Preserve
all models and use direct ONNX weight changes for further investigations.