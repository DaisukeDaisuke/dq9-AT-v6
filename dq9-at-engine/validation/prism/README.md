# PRISM: field colour probe (JPN, independent experiment)

Goal: generate spatial, time-stamped *sets* of species for chapter 40, not birth IDs. No map, rendering, neural weights, savestate, v6 solver output or absolute AT. The only V3 input is `enc.json` 1.0.1. The caller supplies the field (E or W) here. A separate title observation chose clips. Do not infer their actual entry tick from these cuts.

Run from `dq9-at-engine`, with Python 3.12, NumPy 2.5.5, opencv-python-headless 5.1.0.95 and ffmpeg. `DIR` and `OUT` should be outside git. Input videos are local user files; no download. For each row use the supplied original 1920×1080 MP4, with the lower screen at upper right. `DIR/blind` must exist. No need to decode the test set for calibration.

```
ffmpeg -loglevel error -threads 2 -ss START -i VIDEO -t LENGTH -an -vf 'crop=960:720:960:0,scale=256:192:flags=area,fps=30' -pix_fmt bgr24 -f rawvideo DIR/NAME.bin
```

|key|video id|start `east-KEY` (17s)|start `KEY` (22s)|blind files `blind/KEY-START` (start:length in s)|
|---|---|---:|---:|---|
|SaCQ|SaCQBpX6PDA|5320|5337|5000:38|
|Qi6|Qi6UnPUTap8|5871|5888|5545:36, 6818:58|
|D-uw|D-uw5B9n3_8|9027|9044|8756:42, 9658:24|
|xFM|_xFMGe-sMAA|5152|5169|4797:36|

```
python -B -m validation.prism.run ROM ENC_JSON DIR OUT/dev
python -B -m validation.prism.run ROM ENC_JSON DIR OUT/test --hold --leave-run-out
python -B -m validation.prism.run ROM ENC_JSON DIR OUT/rgb --hold --leave-run-out --no-edges
```

## Connected route (F05 → F06 → D04 → D04M01 → D04M02)

The default `auto_passage` now requires evidence for the eastern entrance: town exit or a Zoom/wing arrival. `--town-only` reproduces the old comparison that starts at west without a preceding town title. `--maps F06` is an explicit west-only query. Neither is an automatic fallback on contradiction.

```sh
python -B -m validation.prism.auto_passage "$ROM" "$ENC_JSON" "$DIR" "$VIDEO" "$OUT/route.json" --hall-bank "$BANK" --index "$INDEX"
# All recordings: regenerate calibration, ROM bank, title indices, controls and comparison
python -B -m validation.prism.rebuild_route "$ROM" "$ENC_JSON" "$VIDEOS" "$OUT"
```

`--index` is optional. `--hall-bank` is the ROM template bank from [chapter 79](../../docs/79-handoff.md). `passages[].current` is still the **west** answer; use **`hall.tracked`** for continued tracking in D04M02. `hall.current` remains the first-per-species control for compatibility. `hall.tracked.cuts[].retrospective.west_cut` is west after conditioning on the corresponding hall evidence. If the hybrid pass fails in the east, `axis_retry` is a separate conditional remeasurement with its own west and hall results. It never replaces the strict answer. `--strict-east` disables it and restores the previous `first_position_control` when a hall bank is supplied. `--east-first` runs the old control directly.

With `--hall-bank`, the first town walk in window 0 uses the [first-visit load](../../docs/80-d04-entry.md) by default if no earlier shrine title was indexed. This is an RTA route assumption, not story recognition. `--shrine-visit first` explicitly applies it to window 0 even after Zoom; use `--shrine-visit unknown` for a cropped revisit or the previous comparison. Later windows use unknown progression. `hall.loads.profile` reports the selection; `hall.loads.load_draws` is `[32]` for the first visit, not a forced single AT. The optional title index should cover the full run and include D04, D04M01 and D04M02 for the prior-title check.

With `--hall-bank`, [continuous hall tracking](../../docs/40-hall-continuous.md) runs to the last sample before the first loss of D04M02 or EOF. `--hall-horizon 450` instead requests exactly 15 seconds (any positive multiple of 3 in 30 Hz samples; a short clip is unresolved). A silent tail is advanced without assuming an empty field. `--hall-first-only` skips tracking and uses the legacy movement ranking and last control sighting unless a horizon is set.

- `hall.tracked` (10 Hz) and `hall.dense` (30 Hz) use the same entrance histories, marker-based paths and endpoint, but build [position-first fragments](../../docs/40-hall-tracks.md) separately. Labels are bound at their original birth reads; node IDs are **outputs**. Inspect `cuts[]` for positions, species confirmations, counts and feedback. `rebuild_route` summarizes `tracked` when available. Do not intersect the two runs or pick the smaller count: even a single conflicting template can withhold a label. All results are offline, including trajectory ranking and backfilled positions.
- A conflicting observation stops that comparison; `failed_at` is the failure frame, not the analysis horizon `images_through`. A track fragment need not denote a distinct birth.
- If positions survive but a single new label contradicts `hall.tracked`, `hall.label_probe` reports a separate conditional replay. It withholds only that label (`track`, `withheld_at`, `observed`, `predicted`), keeping every foot position and all other labels. It never retries a second conflict or replaces `tracked` or `dense`.

After a supported track comparison, `--hall-bank` also reports [hall.pulse](../../docs/40-hall-pulse.md). This **conditional** comparison uses the same cutoff and tracks, fitting `validation.birth_pulse.scores` to local moving colour traces. `evidence` records image-only onset estimates in absolute 30 Hz clip samples. `birth_checks` compares those windows to the bound actors' original birth times before delayed species reads. Only `SUPPORTED` supplies a conditional `current`; `NO_EVIDENCE` leaves `hall.tracked` unchanged. Do not interpret a contradiction as a successful zero-count result. `--hall-first-only` skips both comparisons.

For ordinary linked followers, `--party-size 4` enables a conditional formation and flags ambiguous party-coloured fragments; it is not a mode for local wireless. `--touch-origin X Y` sets the blue input ring centre in lower-screen pixels independently of party size. `--east-display-clock` tests sustained 3-picture gaps on a 60 Hz recording; it is off by default. `--save-support` retains the cut masks for external checks. See [axis and party experiments](../../docs/40-axis-retry.md), [route assumptions](../../docs/40-route-chain.md) and [archived controls](archive/edge/README.md).

## Edge measurements (F05/F06)

For the full-video AT comparison, use `python -B -m validation.prism.auto_passage --help`.
The default (`--hybrid-edge`) selects numeric X/Z constraints independently from the visible
anchor interval and local patch motion. It keeps X and `span` together. Use `--dag-edge` for
the original DAG edge policy or `--legacy` for full position measurements even at the edges.
`--probe` runs legacy diagnostics. `--edge-history` optionally adds a delayed visibility
deadline to the default or `--dag-edge`. See the [hybrid comparison](../../docs/40-hybrid-edge.md).
`python -B -m validation.prism.edge_preview --help` runs a separate F06 forecast with both
screens truncated before pose inference. See [inputs, results and limitations](../../docs/40-dag-edge-run.md).

## Retrospective occupancy and position queries

The default hybrid `auto_passage` now verifies withheld axes before publishing the terminal
west `current` and `count`. `F06.cuts` retains the original per-cut answers. Inspect
`before_requery` and `requery.probes` for the difference, or use `--no-requery` to reproduce
the first pass. See the [occupancy-guided comparison](../../docs/40-occupancy-edge.md).
`python -B -m validation.prism.requery` remains a diagnostic control: it records only the
later-image checks in `passages[].review` without replacing the first-pass `current`.
`python -B -m validation.prism.requery_scale --help` measures a prefix at different
candidate counts. See [controls, budgets and results](../../docs/40-requery-run.md).

## Second pass: protocol before opening the new bottom-screen samples

The `confirm` rule in `confirm.py` was designed after looking at A–H. Use them for development only from here on. No change to the first detector. For each of 10 further passes selected only by title (see `revisit.PASSES`), decode `DIR/revisit/KEY-START.bin` with START as given and LENGTH=54. Run `python -B -m validation.prism.revisit ROM ENC_JSON DIR OUT/revisit`. Frequency calibration still uses the other 3 videos' original dev pairs only. It is a test on new intervals, not on unseen players. Fixed cues are intended for 10/22/51/78/88/147; no independent colour trigger for 145/256. The 3-of-7 rule tests repeated colour **support in addition to** the score ranking, rather than extrapolating from lack of colour. Empty `confirm` means withhold the species, NOT no monster. It does not require V1 `use`.

Compare V1 `use` / `keep` vs nonempty V2 `confirm` at f=15,75,135,... per window (2s step). Same independent manual marking protocol as A–H; record rectangles before looking at the predictions. Also review the union of the triggered fragments (first emission per version per local id), count unsupported fragments, and check whether the visible species is included on initial and later proposals. Compare false positives, recall, and allowed species-draw values over all eligible groups vs abstaining. Counts are not independent births. Keep and report contradictory observations. No use of later frames in a given output.

### Reproduce the second pass and post-hoc checks

See [results and assumptions](../../docs/40-prism-revisit.md). Use the same `DIR`, with dev and revisit clips, and the `OUT/revisit` JSONL files from the command above. `--sheet` is optional, and writes local review images there. Do not commit video crops.

```
python -B -m validation.prism.review OUT/revisit --sheet DIR
python -B -m validation.prism.review OUT/revisit --review ENC_JSON --verbose
python -B -m validation.prism.separation ROM ENC_JSON DIR
python -B -m validation.prism.draw OUT/revisit ENC_JSON
python -B -m unittest validation.prism.test_binding
```

`review` scores V1, V2 and a post-hoc `bound` variant. `revisit.bound_rows` replays only the saved per-frame predictions/counts in order. Key a proposed link by **(window, local id, segment start)**. Empty `bound` is abstention. `separation` is a single-frame counterfactual per table. `draw` uses a real pair of proposals but a synthetic numbered tape and hypothetical histories; it is not a video-to-AT solver.

## Locked comparison before inspecting test lower screens

* Dev: previously viewed 4 pairs (the 56-frame survey is not a test). Extract palettes from the ROM. The pooled colour histogram uses unlabelled frames including terrain, enemies and UI, not negative labels. No image alignment. Parameters and explicit cues for pink, dark and violet chosen after examining dev footage. Holdout: `run.HOLD` A–H, non-overlapping with dev, selected by upper-screen title samples only. For test, omit the entire corresponding recording when computing the reference histogram. Not a completely unseen capture setup. Compare the same rule without the luminance detail gate as a control, no retuning.
* Input samples at local frame f=0,3,6,... of 30 Hz. `use` = ≥4 associated detections within the last 0.7s including now, non-abstaining. `top` = palette vote maximum; `raw` = labels ≥70% of max; `keep` = including confusion rules. Empty means abstain. The instrument is causal for supplied clips. No filling past `use` flags from later detections. A fragment is not necessarily a new monster. Links are proposals only; absence of a link cannot rule out an earlier birth.
* Label the unmarked test images before displaying any detection overlay or outputs, at f=15,45,... (1 Hz) per clip. Point and approximate half-widths on each recognisable visible monster, note ambiguous partials without using the detector as truth. One-to-one image-plane match within the marked rectangle expanded by 4 px, no species in matching. Report raw spot and `use` counts, label inclusion, incorrect labels, unmatched outputs, and evidence on frames with no annotations. This is a sampled test: also review a sheet of each fragment's first `use` and nearby frames, separately from the sampled test. No claims about unseen or instantly missed monsters. `signs` are candidates for a drawn !, not bodies.
* Report per-fragment first usable sets, not one draw per frame. Compare full table, top, raw and keep on the same matched observations. For each eligible table compatible with the visible reference species, compute the allowed fraction of **raw values of the species draw** using the table weights. Do not choose the favourable group using these labels, do not multiply independent marginal fractions or claim an AT reduction. Publication of an overlay candidate is not proof that it should hard-prune the solver.
