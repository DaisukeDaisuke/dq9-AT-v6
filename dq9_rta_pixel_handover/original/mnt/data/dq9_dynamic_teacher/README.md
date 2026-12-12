# DQ9 runtime teacher conditioned embedding / matching

No fixed species or teacher images are embedded in either ONNX. Both graphs
reuse only the spatial and temporal projection and bias calculated by the prior
48,512-clip paired-background generalized eigendecomposition, not new training.
This is an analytic embedding matcher, not an actual JEPA predictive model.

## Runtime contract

`encoder.onnx`: `roi_frames` float32 [B,9,24,24], RGB normalized 0..1, three
frames in chronological order, each planar RGB. Output `embedding` [B,768],
L2-normalized. Software supplies the ROI crop and track correspondence. This
graph is not a full-screen detector; ROI/coordinate detection is NOT solved.

`match.onnx`: `query_embedding` float32 [B,768], `teacher_frames` float32
[K,V,9,24,24], `teacher_valid` bool [K,V], `candidate_ids` int64 [K]. K and V
are dynamic; input teachers are rendered/composited RGB clips, not precomputed
weights. Padded views are masked. The graph encodes teacher images with exactly
the same projection, calculates cosine similarities and max over valid views.
Outputs `candidate_scores` [B,K], `species_id` [B], `best_score` [B]. Scores
are similarities, not probabilities. Host must reject empty/missing teachers,
select map/table union and apply uncertainty / temporal tracking policies.
The graph forces a best ID even for a background input; not presence detection.
Use consistent ROI padding/aspect ratio and preprocessing for both branches.
For efficiency, the host may cache encoder output for unchanged teachers and
use cosine matching in software; this is optional, not required by either graph.

`runtime.mjs` is a host adapter for already prepared clips and real enc.json.
No browser runtime test in this environment; native ORT 1.21 tested instead.
enc.json fetched via GitHub: version 1.0.1, blob
d9548cb86385aa7b31b9735d0eeb042d470b9181873ae71de239762aba017c20.
Normal encounter tables: 223, 206 unique IDs. Eval uses union of 12,14,15,
[1,23,32,56,57,63], not a truth-dependent candidate selection.

## Renderers and reproducibility

`renderer/` copies the earlier CPU renderer, plus optional comma-separated IDs
for the selected candidate set. `python renderer/atlas.py game.nds output 1,23,32,56,57,63`
and `python renderer/lighting.py game.nds output_lit 1,23,32,56,57,63` generate
3-frame BGRA numpy archives. Resize/composite and pack RGB on the software side
or use the existing Astra renderer. Production renderer has not been ported
to a browser here. Earlier rendering approximations persist: no exact DS
lighting, ID44 missing, some appear animations unsupported. The renderer needs
numpy, cv2, numba, Node GP2 bridge. No ROM or rendered ROM images distributed.
`build.py` extracts the projection initializers from prior
expanded_visible_lighting.onnx, removes the prototypes and exports both graphs.
`verify.py` uses the existing lighting experiment folder, ROM atlas caches and
previous visual-label screenshot sets. `DQ9_PRIOR` can point to that folder.
The actual evaluated teacher batches use earlier compositing functions
with random seed 482, real background crops from 78000 and visible ROM-lit
and unlit clips. The 1046 input clips are generated at runtime, not part of
ONNX. Raw transparent BGRA is not passed directly; RGB preparation is required.

## Test results

Native ONNX Runtime CPU executed both graphs. The Torch/ORT shared process
emits duplicate schema-registration warnings, but all inference and assertions
completed. Candidate order changed and K=V=1 checked; direct teacher path
matches independently encoded teacher features within absolute 2e-5.
98800 held-out oracle ROIs 11/13; genuine temporal oracle ROIs 15/16;
last-frame repeated 15/16. Samples overlap earlier experiments; no evidence
of temporal benefit. 1,046 teachers, 30.2 ms median for one query including
teacher encoding (CPU only, excluding rendering and host packing).
Not measured with TensorRT or WebGPU; no real-time capture benchmark.
No Lua/RAM ground truth, no GitHub writes, no end-to-end ROI or tracking claim.