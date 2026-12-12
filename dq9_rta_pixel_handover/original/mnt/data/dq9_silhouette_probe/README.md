# DQ9 screen-only silhouette feasibility probe

This is a standalone CPU experiment, not a production detector. No node, edge,
camera state, player world position, RAM, DSM input or 3D world renderer enters
the detection score. The V3 repository is not modified.

## Reproduce

Python 3, numpy, opencv-python and Node.js are required. `gp2.js` and
`gp2_bridge.cjs` are the supplied ROM archive decoder from the earlier project
PoC. `rom_assets.py` supplies NitroFS/NARC/LZ10/script format helpers. Only the
helpers are used by this probe. `extract.py` is a new bounded Python geometric
silhouette sampler; its format references include the source readers in
`DaisukeDaisuke/dq9-AT` at `6d9ad00ee1be5cd669bc3b32621deff2b4a53038`
(`web/monster-geometry.mjs`, `web/monster-animation.mjs`). It does not use the
V3 classifier. Source reference: v4 `src/Graphics/LightingInfo.cpp:111–132`,
`src/World/Object3D.cpp:1776–1829`, `src/Graphics/LightingManager.cpp`.

```
python extract.py game.nds teachers --map-id 20001
python extract.py game.nds teachers-anim --map-id 20001 --animated
python detect.py capture-root teachers labels.json predictions.json
python detect.py capture-root teachers-anim labels.json predictions_animated.json --animated
python evaluate.py labels.json predictions.json predictions_animated.json
```

Capture root has `monster-<DST frame>/screenshots/<frame offset>.ppm` from the
prior headless v8 runs: 185000 (180 frames), 78000 and 98800 (600 each). Full
screenshots are 256x384, lower half used as game view. No RAM file is read by
these scripts. The manifest contains image-space annotations only; the
detector reads its sequence/frame fields, never the `objects` field. For an
unlabelled run use a manifest with just sequence/frame fields. `evaluate.py`
is the separate evaluator. The recorded benchmark uses a common six-species
bank even for town negative controls; it deliberately does not use the town
map to suppress detections. It does not yet automate map classification.

`enc.json` was retrieved via GitHub; source version 1.0.1, content identifier
`d9548cb86385aa7b31b9735d0eeb042d470b9181873ae71de239762aba017c20` as returned
by the connector. Its Wollo entries 12, 14, 15 match ROM `encfld.bin`, map
20001. ROM `mons_data2.nat` links species to model names; `enemy.gp2` supplies
the _f MON/CCHR/NSBMD and NSBCA resources. Map selection in the extraction CLI
is explicit for the probe; production should consume the screenshot-derived
map-name result, take a union over unresolved maps/day-night/terrain modes,
and not infer a monster from its spawn probability.

## Method and limitations

60 geometry poses (six species, bind and three stored even frames for each
stand/run/appear animation) ×16 yaw ×3 pitch = 2880 masks. These are approximate
opaque triangle silhouettes, not native-rendered textures or alpha cutouts.
No lighting, shadows, fog, animation blending or native bit-exact projection
is reproduced. The experimental matcher uses the 35-degree pitch subset,
eight yaws and six pixel sizes; baseline 288 and animated 1728 combinations
(stand/run only). Both scans use local RGB gradient and inside-versus-ring
color residual; the animated run also replaces intersection-over-smaller-box
grouping by IoU grouping. Thus the comparison is not a controlled single-factor
ablation. No color-vector class-conflict matcher is implemented yet.

18 manually selected images / 11 visible monster observations (repeated
individuals possible) and 9 visually empty controls. Labels are approximate
image-only boxes; class+box match uses IoU >=0.30. Static: 767 proposals,
0/11 raw class+location, 6 false accepts, 0 true accepts. Animated: 3529
proposals, 11/11 raw class+location, 0 false accepts, 0 true accepts. No
precision is defined in the latter run because all candidates abstain. The
same images are used for exploratory comparison, not independent validation.
See metrics.json for exact frame breakdown and scores.

## Next recognition architecture

1. Generate alpha-correct posed field-model teachers and retain anchor, shape,
   contour normals, texture-region statistics, and pose provenance.
2. Generate image-space proposals from multiple local background contrast
   hypotheses (and optional motion-compensated temporal evidence); do not
   require a node or predicted world position. Keep stationary hypotheses.
3. Evaluate coverage of the *entire* contour, inner and outer signed distance
   and background-vs-object explanation, not a maximum on a small fragment.
4. Use relative RGB vectors, with common offset and positive gain removed,
   for ambiguous shapes. Keep weak-contrast/occluded regions as unknown.
5. Use explicit background/UI/player/party/NPC negatives and temporal tracks.
   Confirm only when background and other species are rejected; keep unknown
   instead of forcing classification. Validate on held-out sequences, count
   false accepts per minute and precision/recall independently.

No world-coordinate inversion was executed in this iteration by design.