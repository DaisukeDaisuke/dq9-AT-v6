# Unfinished work — temporary handoff to the next AT-engine agent

> **次の担当者へ：これは全項目が最優先の指示書ではない。** 最新のユーザー指示と、ふういんのほこらでメタルスライムを最速スポーンさせる判断を優先すること。初回にこのファイルを読んだだけでは削除しない。引継ぎ対象の作業が完了したら、必要な記録を `dq9-at-engine/docs/` に残し、**このファイルだけを `git rm UNFINISHED_WORK.md` してコミット・push** する。未完で交代するときは内容を更新して残す。

**Baseline: `9f55247` on `main`.** This is a snapshot of the investigation, not a permanent specification, a mandatory backlog, or a list of equally urgent tasks. Recheck `git status -sb` and changes since the baseline before relying on it. The latest user instructions take precedence over historical interpretations. Do not reinstate a previous session's time budget as the objective or as a new deadline.

## 1. What the user actually wants

**X: make a Metal Slime spawn as early as possible in ふういんのほこら.** Not just predict the next favorable random value, see a slime, start a battle, or identify an AT. The player needs an actionable input decision before the relevant opportunity. A plan is only meaningful if the input sequence is feasible and the encounter actually spawns.

Read `AGENTS.md`, then [chapter 36](dq9-at-engine/docs/36-metal-slime-window.md) and [chapter 34](dq9-at-engine/docs/34-at-identification-first.md) in full before AT work. Read [50](dq9-at-engine/docs/50-at-handoff.md) for current results and [46](dq9-at-engine/docs/46-rta-timeline.md) for the recording. Chapters 34–44 are technical context; chapters 45–50 record what was implemented or tested, not proof that all requirements are met. Chapters 01–33 are historical evidence, not a work queue.

- Early route: retain a defensible lower bound from the same RNG origin. Do **not** spend time identifying the exact AT in ウォルロ or maintaining exact Y through every battle.
- Final approach: use only ROM and video available up to the decision. Real-time input matters. The user's local goal is identification within one minute of observation starting, during roughly 90 seconds of approach. The recording below is shorter and shows two enemy-bearing outdoor maps in the sampled segment. Do not invent a third or assume every run follows this timeline.
- Destination: compare feasible controls on the state still supported by evidence. An AT unique only in an arbitrary search window is not a globally identified AT. Do not force an answer when the evidence is insufficient.
- The user rejected the old `dq9-at-engine/src/` approach, the ONNX pipeline, and V3 **code**. Do not restore or port them. The supplied V3 `enc.json` is data only. Work on the current AT engine first; neither a replacement vision pipeline nor a generic simulator is the priority.

## 2. What is and is not solved

**The real run is not solved.** The latest test connected nine observations in a finite approximate model. It did not demonstrate retention of the true AT, prove an upper bound, infer the complete field history, or produce a verified fastest input.

User-supplied initial seed **`0x32741`** for the RTA recording, not an AT index. `examples/conditional.json` intentionally uses seed `1` for the chapter 40 counterexample. Do not replace it or transfer its synthetic entry gap of 18 to the recording. The default live scenario searches `[0,19999]`; these are experimental limits, **not** a proven range. The 5,000–20,000 scale refers to shared candidate support, not that many independent gameplay replays.

At `9f55247`, the following were **distinct current AT candidates within that window**, not path counts. Time is source-file seconds, not in-game time or the stream overlay clock.

| Source PTS (s) | Map | Candidates |
|---:|---|---:|
|4704.13|F05 東ベクセリア地方|9,646|
|4707.60|F05|9,896|
|4711.33|F05|3,678|
|4715.27|F05|9,310|
|4720.53|F06 西ベクセリア地方|8,424|
|4721.80|F06|4,974|
|4724.93|F06|4,052|
|4729.07|F06|3,985|
|4733.67|F06|3,240|

A later candidate count can increase when different histories advance by different amounts. A lower count alone is not a success metric. The 2,464 in chapter 49 and 3,697 in an intermediate playback came from timing-boundary differences. Chapter 50 supersedes those figures: full PTS is emitted and comparisons use microsecond precision. Keep a regression for sample selection around 1.5 s and equal-distance pose samples.

At about 4744.20 s the small room **D04M01** triggered the handoff, about 43.01 s after observation started. The correct current result for the supplied live scenario is **`unknown_entry_consumption`**. The last supported observation at 4733.67 s is **not** the encounter-map entry. D04 exterior, D04M01 and D04M02 are distinct. D04M02 (zone 7402, group 30) is the target. The battle seen at 4800 s cannot be used as evidence available before entry. The real-time run used 885 samples at 15 Hz; 535 outdoor samples had median 11.74 ms, p95 13.30 ms and max 59.78 ms processing, excluding input/decode/output. These are not camera latency guarantees.

## 3. Reproduce before changing the inference

Repository: `/home/owner1010/work/dq9-AT-v6`. Run the following from `dq9-at-engine/`. Needs Python 3.11+, NumPy, OpenCV and Node.js. FFmpeg is useful for pipe testing. Do not commit the ROM, footage, extracted templates or large raw traces. The commands regenerate disposable files; no pre-existing `/tmp` artifact is required.

```bash
cd /home/owner1010/work/dq9-AT-v6/dq9-at-engine
ROM=../../tool/baserom_dqix_jpn.nds
VIDEO='../../tool/【世界記録】DQ9RTA 6_17_35 [qJJclQfjXu8].mp4'
OUT=$(mktemp -d)
bash tests/run.sh
python3 run.py "$ROM" examples/conditional.json
python3 monster_match.py "$VIDEO" "$OUT/bank.npz" --build examples/templates.json
python3 live.py "$VIDEO" "$OUT/bank.npz" --rom "$ROM" \
  --start 4701 --seconds 59 --paced --scenario examples/live-hypothesis.json \
  > "$OUT/live.jsonl"
python3 validation/check_templates.py "$OUT/live.jsonl"
python3 - "$OUT/live.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding='utf-8') as rows:
    for line in rows:
        r = json.loads(line)
        if r['at'] or r['shrine']:
            print(r['pts'], r['map'], r['at'] or r['shrine'])
PY
```

`--paced` waits for recorded timestamps. Omit it for offline throughput, not for claims about a live deadline. For live video replace the filename with camera index `0`, a stream URL, or `-` for 512×192 side-by-side BGR24 stdin; omit `--start`, `--seconds` and `--paced`. Supply raw frames in real time. Without `--scenario`, output is observations only. A physical capture card was not available. The raw pipe and paced recording were tested. The other file `DQ9RTA_merged.mkv` is not interchangeable with the MP4 timeline.

For JPN source research, first read `../../tool/AGENTS.md` and `../../tool/dq9-code/root.md`, then use the prebuilt JPN index. clangd 23.1.0 is supplied in the tool directory as a ZIP; set `DQ9_CLANGD` to its extracted executable if needed. Do not assume an earlier process's temporary path still exists. v9 emulator and v1 checkpoints are **independent verification only**. Never feed RAM positions, Y, spawn times, clock values or correct AT back into production inference.

## 4. Where to look and what must remain correlated

| Code | Responsibility and boundary |
|---|---|
|`monster_match.py`, `live.py:Route, Tracks`|Provisional template observations, map registration, marker intervals and short track associations. A box bottom is not a world coordinate or a node. Detection absence does not prove vacancy.|
|`live.py:Online.observe`, `shrine.py:update`|Initial inverse constraints from the observed configuration; later updates join against surviving prior states. Preserve hidden births that change the empty-node list, not merely their draw totals.|
|`live.py:bind_observations, join_offsets`|Share geometry while preserving the joint tuple of hidden species offsets and its supporting AT bits. Re-observation reads the original draw. Chapter 49 compares expanded rows before and after sharing.|
|`reaction.py`, `player/attempt_geometry.py`|ROM reaction predicates, a limited chase reachability envelope, projected birth positions. Possible reach is not proof of actual discovery, route or arrival. Pass `load_behaviours(rom)` when testing `Online` directly; omitting it invalidated an earlier comparison.|
|`consumers.py`, `live.py:ordered_steps`|Evidence ledger, loaded-container count, first ordinary pickup revisit and ordering. Require actual evidence or explicit hypotheses. These functions do not reconstruct the run's exact clock from video.|
|`live.py:arrival`, `run.py:warp_traces`, `shrine.py:first_spawn`|AT handoff and conditional first-birth comparison. No proven fastest real-run plan.|

For a parent AT `p`, a visible draw `B=p+k`, and later consumption `d`, the answer at the observation is `A_T=B+d` on that **same** history. Never add independent projections of `B` and `d`. Bit 0 is not a draw. The actor holding a node may have been born elsewhere. Fallback consumes even for one option. The chapter 40 example must preserve `A=14` when prior `Z=9` because an unseen earlier birth changed the available list; simply adding two draws cannot recover it.

Darkness stops field-spawn tracking, not all AT consumption. Keep earlier evidence and the map-transition relation. Only a confirmed new field or battle return warrants empty occupancy. Do not branch on arbitrary lag at every update. If a contradiction occurs, test only changes that can affect a necessary condition; a budget cutoff or a skipped observation is unresolved, never proof of uniqueness.

## 5. How to choose the next investigation

**Choose one bottleneck that changes the spawn decision. These are alternatives, not a requirement to implement all of them.** A useful starting question is why two surviving histories at the same source time lead to different actionable results. If their visible draw positions differ, inspect birth/occupancy/ordering; if they agree, investigate the suffix. If a proposed refinement cannot change the surviving ATs, their reliability or the input decision, defer it.

1. **Approach ambiguity.** The example uses five sampled horizontal offsets, assumed height and time of day, an approximate projection, at most three recent trial poses, phase retries and `tail=[0,1,2]`. The large increase at 4715.27 s is a useful diagnostic, not proof that chasing was observed. Compare matched histories under identical observations. The current reach envelope does not implement complete movement, state clocks, moving occupancy, despawn, all failed attempts or all generation clock gates. Do not remove uncertainty by choosing favorable timing or a single Q12 pose.
2. **Last observation → D04M02.** Establish what can advance after 4733.67 s through the outdoor remainder, transitions, room dialogue and target-map initialization. Distinguish loaded containers, other map-specific draws, active pickup scans and enemy actions. Do not count a total and its components twice. Unknown gaps are not zero. `to_shrine` is an explicit total domain from the last accepted observation, not a tuning knob. If a gap depends on the parent, extend the correlation rather than using a global union. Recheck the first actionable decision time, not just whether a later replay fits.
3. **Consumption evidence.** The `evidence`, `gaps`, `pickup`, `to_shrine` and `warp_search` fields are described in chapter 50. The supplied live config does not prove their values. Pickup processing requires a shared effective clock, not one minute of wall time. The first normal sweep's 174 draws are conditional and cannot be added again. Special slots 98/99 and later recurrences remain separate. Early route proofs must be non-overlapping, with a common RNG origin. Never promote the minimum surviving approximate AT to a guaranteed bound.
4. **Action feasibility.** The current control comparison is a free-floor, single-leader, zero-clock hypothesis using up/down then release. It stops at the first successful birth, including a non-metal. It does not search all legal controls, subsequent opportunities, walls, party blocking or the entire time-to-spawn objective. `conditional_hit` on the synthetic example is not completion. Compare real elapsed time, not draw index alone.

**Deferred, not urgent:** the user proposed rendering ROM templates at matching pitch and using fog-resistant shape/edge evidence, not training from video crops. See [chapter 48](dq9-at-engine/docs/48-rom-template-review.md). The current four-species cutout detector is provisional and calibrated on this recording. A tiny manual test is not general accuracy. If vision becomes the demonstrated bottleneck, separate calibration from evaluation and keep unknown species unresolved. Do not restart ONNX or V3 development. The user-supplied [enc.json](https://github.com/DaisukeDaisukeForks/dq9-AT-V3/blob/main/enc.json) was cross-checked as **data only** against eight ROM encounter groups; runtime does not require network access.

## 6. Evidence, delivery and deletion

For each meaningful change, record the question, source/time, assumptions, failures and effect on distinct current AT support in `dq9-at-engine/docs/`. Separate live observations from later checks. Report whether the truth was independently verified. When challenged, test the specific objection and correct mistakes instead of defending the implementation by default. If a chosen method fails, try another in scope rather than stopping at the first obstacle.

Run `bash tests/run.sh` from the engine directory. From the repository root run `python3 -B tools/check_portability.py` and `python3 -B -m unittest discover -s tools -p test_check_portability.py`. Inspect the diff, commit and push every work batch as requested. Check `git status -sb` and verify the pushed branch; a failed push is not delivery.

**Delete this temporary file on completion.** Completion means that the handoff objective has been demonstrated and its evidence is in durable docs, or that the user has explicitly closed or superseded it. It does **not** require finishing every optional investigation. Do not delete it because tests pass, a time budget expires, or a synthetic example works. If unfinished, update this file with the latest verified baseline and remaining blocker before handing over. When done, from the repository root run `git rm UNFINISHED_WORK.md`, commit the removal with the final documentation as appropriate, and push. Preserve `AGENTS.md`, the numbered docs, tests and user assets.
