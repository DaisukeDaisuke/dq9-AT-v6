# DQ9 stage 2: ROM lighting and teacher diversity

Stage-1 ROI/track model unchanged. Stage-2 input and output unchanged: RGB float32 [B,9,24,24], three same-object ROI frames concatenated, output species_scores [B,257] and species_id [B]. No gradient optimizer or GPU training. All models executed through ONNX Runtime 1.21 CPU. No Lua, RAM, node or world coordinate ground truth.

## Source evidence and rendering

Primary game source: supplied v4 `src/Graphics/LightingInfo.cpp` (opcodes 0x68/0x69/0x6a), `src/Graphics/LightingManager.cpp` (two lights, time interpolation, fog configuration). ROM `data/map/ats_*.ambl` contains LZ10-compressed `.bats` scripts. Parsed 504 scripts, 1392 explicit entries (691 advanced, 701 basic). `profiles.json` contains extracted entries. Missing/inherited entries and interpolated time states are not enumerated. 200 advanced profiles eligible for construction, four F02 entries reserved for the synthetic test; not all 1392 used to render. New renderer interprets GX NORMAL and COLOR and implements an approximate RGB555 diffuse/ambient/emission calculation using actual two-light profiles and material flags, informed by DeSmuME gfx3d.cpp SetNormal. Fog density is selected from an actual LUT, not a reconstructed depth. Fixed orthographic projection, specular/shininess, edge marking, translucent blending, proper billboard transformations, exact GX state/normal matrices, per-model material overrides and field animation blending are not fully reproduced. The images are not native-render-equivalent. `render-preview.jpg` shows original, lit A, lit B; severe fog and prior geometry artifacts visible. Apicula README, animation.rs and vert_lit.glsl were retrieved through GitHub. No Apicula execution: no installed cargo/apicula/blender, external download attempt returned DNS resolution failure. Apicula is a promising independent decoder/exporter, not a DQ9 lighting engine.

257/258 IDs, 12128 clip records (3 frames each) times two lighting variants = 24256 records; repeated pose keys are retained from prior atlas, not all unique. 13 appear motions have the same unsupported curve issue as before. ID44 (おどるほうせき) dictionary name can now be read but billboard-containing geometry has outlier coordinates (up to ~57000) and no usable rendered clip; exact geometry failure not resolved. Two new held-out angle/phase/F02 profile clips per class, 514 total; same underlying model and decoder, not independent renderer or real imagery. Stage 2 only.

## Measurements

`metrics.json`: prior 768 model plus three equal-size 24256-sample reconstructions (ordinary render with randomized lighting, ROM-lit, mixed). Common clip keys, same background selection and geometric random seeds, but lit compositor uses premultiplied alpha and no additional random tint, so not a strict lighting-only ablation. `expanded_metrics.json`: 48512-sample same-capacity expanded control and expanded visible-lighting. Original samples retained; extra samples are either ordinary or lit. For visible-lighting 19508 additional lit records and 4748 ordinary fallback, using fog<=0.5 and mean channel standard deviation >=8 in foreground. Dense-fog positives could be visually unidentifiable: 4748 above 0.5, 1718 >=0.9, 2269 with foreground mean RGB std<8. These visibility criteria are exploratory, not tuned on real species labels. New evaluation uses 23 previously visually labelled known-species observations (98800:13, 160000/200000:10); no labels from them enter weights. Correct ROI supplied, not end-to-end detection. Additional 16 genuine temporal observations overlap prior recordings. Prior evaluation sequences reused, not fully independent new footage. Exact internal ID is scored; identical-looking IDs may not be separable from pixels.

| model | real exact /23 | real top5 /23 | novel synthetic exact /514 | novel top5 /514 | temporal /16 |
|---|---:|---:|---:|---:|---:|
| previous 768 | 10 | 18 | 180 | 288 | 2 |
| unlit | 10 | 18 | 184 | 280 | 5 |
| lit | 6 | 14 | 173 | 273 | 4 |
| mixed | 6 | 16 | 161 | 263 | 4 |
| expanded control | 7 | 19 | 203 | 301 | 6 |
| expanded visible lighting | 11 | 19 | 225 | 324 | 4 |

Expanded visible model: 84,058,235 bytes, 48,512 samples, 5.96 s direct solve, 33.70 s preparation, rendering atlas ~58.1 s. No training-time GPU. Other models in individual files; archive includes selected visible-lighting model, code and measurements. Model selection is exploratory; real gain over previous model is only one observation. Temporal benefit not established (4/16 vs 4/16 repeated-last). No WebGPU/TensorRT benchmark or repository modification.

## Reproduce

Reuse prior original atlas `/tmp/dq9clipatlas`, original capture paths `/tmp/dq9long` and `/tmp/dq9newclips`, prior `dq9_capacity/species_768.onnx`. Same dependencies as earlier PoC (numpy, scipy, cv2, numba, torch checker, libonnxruntime.so.1.21, Node for GP2). `OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`. Run `python lighting.py game.nds /tmp/dq9lightingatlas`, `python compare_lighting.py`, `python expanded.py`. Original atlas must be the original unmodified version for exact comparison. No raw ROM or screenshots packaged. `meta.json` lists rendered clip records and failures. `profiles.json` documents settings; original source copyright remains with respective owners.