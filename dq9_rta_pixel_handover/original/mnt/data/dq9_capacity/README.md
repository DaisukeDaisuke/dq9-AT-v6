# DQ9 two-model capacity and real-screen domain experiment

## Purpose

Compare larger directly constructed ONNX weights and removal of synthetic positives from class-agnostic ROI detection. No gradient optimization. No old silhouette candidate generator. No Lua/RAM ground truth. Existing ONNX state/ID assignment is retained, not re-learned. Models are not ready for production.

## Data and capture

Native headless v8 `runner.cpp` executes `frame(i==n-1||currFrameCounter==totalFrames-1)` for `step n`. `capture_screen.py` therefore defaults to `step 1`, verifies `frame` and `renderedFrame`, and saves every screen. Captured 78000 (3600), 98800 (1800), 160000 (600), 200000 (600), and six additional 600-frame sequences (130000,135000,145000,165000,175000,180000). Common 60-frame samples against prior step-2 recordings: 110/110 identical game screens. Replay retains checkpoint seed and explicit ROM CRC mismatch override. Earlier step-2 recordings are used for the negative held-out sequences 185000,125000,140000; stage-2 validation uses the previous capture set for a comparable result.

ROI training uses 133 visually labelled frames, 60 visible monster observations, 636 positive patches including horizontal mirror augmentation and 55,860 negative patches. `step1_labels.json` contains manually estimated rectangles for 160000. The 160000 sequence has moved from the old test split to development; 98800 and 200000 remain held out from direct construction. Calibration (40 images, 10 positives) has a deliberately held-out Doro-zara trajectory and later event/negative scenes from 78000, so the positive calibration subset is small and class-biased. Held-out evaluation has 17 visible observations in 38 field images, plus 27 negative images. The same recordings were used in previous research: not an independent new gameplay recording. The labels are sparse, repeated observations of individual monsters, not distinct individuals. No hidden state used as ground truth.

## ROI models

`real_capacity.py`: actual full-frame inference, training examples aligned to the same native multiscale convolution grid (16,32,64 pixel windows, 16x16 pooled local receptive field). No synthetic ROI examples. Direct covariance eigendecomposition, RBF hidden units and regularized linear systems for class-agnostic objectness, box and reverse-displacement regression. The global image is input, but this remains a local receptive-field detector, not a global-context learned network. Nonmaximum suppression and mutual-nearest ID assignment remain fixed graph operations inherited from the previous two-model PoC. No claim of learned tracking or stable ID recovery.

- `real_96_1024.onnx`: 96-dimensional projection, 1024 hidden centres, 1,382,862 bytes, ~19.9 ms CPU median.
- `real_256_2048.onnx`: 256-dimensional projection, **1660** actual centres (636 positive available, 1024 negative sampled), 4,185,044 bytes, ~38.5 ms CPU median.
- At calibration-selected thresholds: 11/17 true ROI, 951 field FP (small); 2/17, 58 field FP (large). On 18 visually annotated 98800 transitions both retain zero stable IDs. The larger model memorizes the training domain more readily; the experimental results do not establish a causal overfitting mechanism, nor rule out other higher-capacity structures.
- Descriptive threshold sweep at most 30 field FP: baseline 3/17 (25 FP), real small 5/17 (9 FP), real large 2/17 (0 FP). These are test-set diagnostic envelopes, not deployment thresholds. See `curve_metrics.json`.
- The raw top96 proposal diagnostic before suppression gives 13/17 baseline, 15/17 real small, 11/17 real large. This diagnostic is not a usable output, and raw proposal FP are dominated by duplicates.

## Species model

`species_capacity.py`: use 12,128 previously rendered three-frame ROM clips (257/258 field IDs), two background composites each, now at 24x24 RGB native input instead of 12x12 pooled representation. Shared per-frame PCA (512 dims) and temporal paired-background generalized eigendecomposition (768 dims), cosine prototype output. Prior CPU approximate rendering atlas, not Astra WebGPU renderer execution. No real species labels used for weight construction. The paired-background teacher generation uses a different deterministic random seed from the previous baseline; this is a comparison of the new configuration, not a strict one-variable capacity ablation.

`species_768.onnx`: 46,162,042 bytes, 4.48 s direct weight calculation, 1.25 ms median for one ROI on ORT CPU. All-species strict top1: 5/16 real correct ROIs vs baseline 2/16; new background synthetic: 301/514 vs 268/514 (same ROM pose bank, not novel poses). Wollo-only restriction 10/13 vs 12/13. Genuine 3-frame tracked ROI: 2/16 vs 3/16 when the last frame is repeated; temporal information has not demonstrated benefit. A complete true detection-to-species improvement is not established. Some different IDs have shared/similar visual assets.

## Reproduction

Requires numpy, scipy, OpenCV, PyTorch ONNX schema validation, and libonnxruntime.so.1.21 (the test harness uses the C ABI). Set `OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`. Original project inputs and preceding PoC `dq9_two_onnx` are required. Capture screenshots in `/tmp/dq9capclips`, prior screens in `/tmp/dq9long` and `/tmp/dq9newclips`, and previous rendered clip atlas `/tmp/dq9clipatlas`. Paths are experimental; adapt them to the actual environment. The prior baseline ONNX paths in `compare_curves.py` and `species_capacity.py` point to `/mnt/data/dq9_two_onnx`. Run `python real_capacity.py`, `python compare_curves.py`, `python species_capacity.py`. All exported graphs were executed using actual ORT 1.21 CPU. No TensorRT/WebGPU benchmark here. No repository changes.

## Further data survey

`survey.py` sampled six later story positions 202000–212000 (every 2000 frames). `later-survey.jpg` shows villages/shop/menu rather than wild monsters. The longer survey was stopped after those positions due to replay cost; it was not used as supervision. Skip to a survey target with step chunks, capture the target only; this is not continuous video. Additional *positive* field coverage is needed, rather than simply capturing more menu screens or increasing parameter count.