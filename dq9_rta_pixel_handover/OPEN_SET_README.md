# DQ9 RTA: open-set + expanded normalized ROI, gradients 0

This is an overlay for the supplied `dq9_rta_debug_candidate` and
`dq9_encounter_router` kits. The existing original/release layout, ROM,
teacher bank and encoder are reused. No ROM or video is included.

## Models
- `open_rta_refined.onnx` / `open_rta_refined_raw_teacher.onnx`: previous
  ROI weights preserved; reject uncertain species inside ONNX.
- `cosine_rta_refined_detector.onnx`: experimental expanded ROI.
- `cosine_open_rta_refined.onnx` / `cosine_open_rta_refined_raw_teacher.onnx`:
  experimental expanded ROI plus open-set classifier.
- `rta_refined_detector.onnx`: previous ROI model, unchanged (fallback).
- `build_open.py`, `new_basis.npz`, `expanded_basis.npz`: direct construction
  of the new initializers from stored prototypes. No gradient calculation.

All prior tensors are byte-value unchanged; normalized positive/negative
radial branches were added only to k32/k64 presence channels. Position
regression and k16 are unchanged. No timestamp, map ID, or manual label
is used at inference time.

## Open-set contract
The classifier compares the best known similarity with the strongest
alternative: `max(min_species_similarity, second_best+min_species_margin,
background_similarity-background_discount)`. Default parameters 0.20,
0.025, 0.35 are overridable scalar float32 graph inputs. The background
bank is seven verified visual negative proposals from the supplied video.
These are similarity scores, not calibrated probabilities. `species_known`
must be true; `species_id=-1` is the abstention sentinel. JSON output uses
null for unknown; rejected ROIs never become AT observations.
`candidate_scores`, `best_score`, `unknown_score`, `background_similarity`,
`species_margin` are diagnostics. Never interpret them as a probability.
The graph handles a singleton candidate; all invalid teacher rows reject.
Missing species teachers must not be silently removed from candidate lists.

## Integration
Replace the previous kit's `run_rta.py` and `rta_adapter.py` with the files
in `integration/`, and place `open_decode.py` alongside them. Keep the
router's `enc_route.py` and `map_ocr.py`, and previous dependency layout.
Copy the ONNX files to the kit root. Existing CLI options remain, except
`--experimental-wollo` is replaced by `--experimental-roi` (all maps).
By default use conservative `open_rta_refined.onnx`; the expanded ROI
is opt-in. `--debug-unknown` exports rejected boxes with species null;
otherwise only `unknown_count` is reported, and they are ignored for AT.
Missing teachers: detector-only fallback, no species or AT observations.
Multiple-frame association uses accepted detections only. A temporal
aggregate cannot force a species when current evidence disagrees.
The integration changes have syntax and graph/decoder smoke validation;
the full routed CLI has not been rerun on the whole recording.

## Evidence
See `open_audit.json` and `open_labels.json`. Manual visual ROI labels,
not emulator ground truth. Source video prefix and second volume were
byte-verified against the previous complete extraction. The presently
mounted split files do not cover all bytes; uncovered gaps were not used.
The expanded ROI development evaluation leaves out each 4-second clip
from its prototype bank: TP/FP/FN 25/16/31 -> 28/20/28. The final
independent five-frame second-volume evaluation (actual ONNX) is
0/1/4 -> 1/1/3. One skeleton-shaped ROI recovered; no claim of species
identification without corresponding ROM teacher. The final holdout
is small and is not a held-out map/species test.
Wollo combined ROI+open-set development regression, 32 frames:
13 correct species, 4 false positives, 1 miss -> 14, 1, 0. These frames
are part of expanded ROI development, so this is not independent evidence.
Open-set only on the same 32 frames, before using them for ROI development:
13 correct species, 4 false positives, 1 miss unchanged.
The seven hand-picked background ROIs are rejected by construction, not
an independent result. Lowering ROI threshold without feature correction
increased false positives; do not use as the final remedy.

## Rebuild
Use `build_open.py` with previous kit's baseline.py, original/, release/
and rta_refined*.onnx. The saved bases are sufficient to reconstruct
the additional weights without the recording or gradient training.
The script also emits a failed/narrow local-RBF experimental candidate
for reproducibility; do not deploy it. The final candidate is cosine_*.