# High-resolution ROM / one-actor temporal experiment (2026-12-12)

Diagnostic only. Keep run_rta.py, existing detections, router, original weights and builders unchanged. No two-actor dense overlap model, no gradient update, no new AT observations.

## Inputs and scope

GitHub main at 088894926441c226fe5ebed3170e6409b4677ebe5a71d62f6259a5d3464c9227 was inspected through its complete recursive tree (1095 entries, not truncated). Native Git clone was not available through the connector; the execution environment used the preserved pixel handover ZIP with SHA256 480796ba95a5d36560f22d5e8e9cbf87e3797b4f9585c8a3a0e1b12fe4162be8. Thirteen relevant source/renderer/audit blobs match the repository's Git SHA256. The original 900-entry payload manifest passed after experiments. ROM SHA256 b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d. The current split recording is shorter than the original tar header, so only the decodable first-part prefix was used for the two early windows; no whole-video integrity claim. The candidates are the saved automatic 96-box lists, not fresh detector inference. The 55-second window uses 57.4/57.8/58.2 seconds; the 247.6-second window uses 248.8/249.0/249.2 seconds. Labels are used only after inference to measure IoU. Two review cases are not a holdout or a precision estimate.

96-pixel CPU preview rasterization (not native DS renderer parity): 11 species, 528 clips, no renderer errors. The same 264 poses are used in both banks; low detail is resampled to long side 12 px, high detail retains the rasterized colors/alpha. Low detail includes aspect-ratio rounding. All candidate scores within a frame share a full-screen native pixel lattice and weight sum. The score is maximum pose residual improvement, not a posterior or species calibration. DP shares the species and minimizes screen-coordinate acceleration and log-area change; local-screen mode adds a camera-following actor/UI explanation using the existing motion exclusion region. Existing ROM size cutoff and global median flow are compared separately, not used to discard all unknown candidates.

## Results

57.8s: all four compared candidates rank species 57 first. Candidate 68 (IoU 0.5091) moves from second to first when high detail is used; candidate 5 (IoU 0.4487) moves from first to second. Candidate 93 (IoU 0.1065) no longer wins in either new bank. In the common-frame score without local screen, species-57 scores for [68,5,3,93] are low [0.0005200093,0.0005321522,0.0002763032,0.0000621771] and high [0.0004190897,0.0003786069,0.0002320317,0.0000621771]. The best temporal path is species 57, indices [75,5,4] for both banks, with IoU [0.4545,0.4487,0.6395]. This is a possible gap reconnection between existing IDs 2 and 3, NOT a newly recovered independent actor. Motion/size alternatives do not change the selected path.

249.0s: both original temporal paths select [71,65,65] (species 63). Inspection of the decoded actual frame shows candidate 65 is the protagonist, not the yellow actor (IoU 0). Local screen alternative makes its score negative (low -0.0000266232, high -0.0000442073). With local screen, low detail selects [78,95,93] (review IoU at 249.0s 0.4601), high detail [66,79,83] (0.0690). Size-floor alternative moves high detail to [8,19,4] (0.1304), still a fragment. Camera compensation does not change the selected indices in either setting. The true species is not independently labeled. Do NOT promote these paths to confirmed AT observations. No calibration or new independent confirmed actor.

DP was checked against exhaustive enumeration on ten deterministic four-frame/five-candidate random problems (10/10 exact objective agreement). The final CLI completed both settings from the decoded MKV prefix.

## Reproduction

From dq9_rta_pixel_handover, use BUILD.md to restore game.nds and original recording. The existing atlas renderer requires numba, OpenCV, NumPy, and Node. Neither a new ONNX nor an emulator MCP is needed for this diagnostic. Run:

```sh
python pixel_hires_track.py --rom game.nds --video DQ9RTA_merged.mkv --atlas hires_atlas --render --out hires_track_final.json
python pixel_hires_track.py --rom game.nds --video DQ9RTA_merged.mkv --atlas hires_atlas --local-screen --out hires_track_screen_final.json
```

Output hashes in the execution environment: first f773176f5a7c253836054ee46d6e4243a30a91ed541dacbc5e421bd675e1ec82; second 6cc415a9ff12943e93b76d4ad123c2ddfa63c53748878868479a6e3c4c81e8ee. Floating-point, FFmpeg and renderer library differences can alter scores/hashes. Do not commit ROM, original video, prefix, decoded frames or generated atlas.

Next: model the protagonist as a competing observation before temporal aggregation; evaluate full-body pose/scale/placement hypotheses, rather than requiring a rigid choice of candidate box. Use actual diverse independent actors and negatives before any deployment.