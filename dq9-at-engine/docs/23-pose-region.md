# 23 相関する有限姿勢領域からのnode/Yと逆支持

> **Astra旧資料｜現行の指示・優先順位ではない。** 有限の姿勢標本と付属の23-results.jsonは、全履歴を網羅した結果ではない。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

添付レビュー第2,4,6節の初期受入試験。a4d4e62の共有ROM規則を使用する。完全な連続領域コンパイラではない。

`src/pose_region.cpp` は小Q12箱の全点（最大64）または有限の相関経路集合（最大64）をseedなしでコンパイルする。共通Compiler/advance/spawnを使用。状態を共有しても辺の経路ビット集合を維持する。全Fの個体、保持node、時計、姿勢表、raw条件を保存する。予算超過は未完了とし、状態の完全再開は未実装。

`pose_region_view.py` は経路、raw条件、track対応を文脈として保存。seedなしでも同じkのraw条件を積集合にする。異なるk間は上側近似。seed適用後は同じZに複数Yを許す。前向きと逆向き支持、同時刻単射、信頼済みtrackの継続、optional観測、撤回を扱う。certified=false。連続領域未展開のため安全な排除はしない。

`player/pose_paths.py` は3zip由来のMotion、マーカー逆量子化、choose_track、smoothを継承。方向補正の有限サンプルと微小raw差を経路全体に対応付ける。マーカー区間と最大軸変位1541 raw/Fを条件とする。厳密な物理到達の証明、連続区間のQ12ガード分割と出生点の記号式は未実装。

## 局所結果

JPN ROMから新規抽出したF01P00.bin/encfld.binで添付固定点4ケース通過。X=[-212975,-212974]、H=819、Zpos=16384、yaw=10217、保持node53、tod1の箱。1023msはY=1/2、10002共同(Z,Y,A)。4026msはY=2でnode53/54別文脈。種57のみ1966 Z、種57+53で865、種57+54で1221、共通120。X=-212992、yaw=[10216,10217]でもY=1/2。合成局所試験であって実際の166F姿勢ではない。

## 画像結果

以前の正規story-98800由来v9映像を再利用し、先頭315枚だけで位置推定を新規実行（312F評価、lag3の先読み）。48F始動、phase0、tod1、ROM入口高さ819。240/315枚からの補正値-0.012750375796745652/-0.008763847863947698rad、中間値と微小raw差を含む12経路でY=44・配置4/54。±0.1radの診断的方向感度仮説を加えると20経路。0.1radは証明済みの誤差上限ではない。

20経路、312F、1486頂点（根含む）、1485辺、最大12同時状態、5409回の状態/入力評価。166F Y27/28、192F 28/40、194F 28/42、256F 30/44、300/312F 33/44。166Fの28側は54出生、27側は未出生。312F配置候補は(0,4,54),(3,4,54),(4,54)。

300/312Fの画像内種57を目視で同一個体と仮定し後からseed194290を適用。Z=3740、共同4945、現在AT3348。観測なしはZ5001、共同10002、現在AT5012。正解(2332,44,2376)を保持。狭い12経路の同観測はZ2125、A2125。別の理想観測（300/312Fの内部2体種/node/instanceを使う検証）では20経路Z665、共同691、現在AT666。実測主人公は入力にしていない。独立監査では真Zで48–312F全Yとnode多重集合が一致する完全な文脈/親辺の支持が16経路。目視は自動認識の精度評価ではない。

独立具体計算で20×312×5001=31206240件を照合、差0、欠落0。現行モデル内等価性。新規headless再生は行っていない。1553Fへの領域版延長は未実施。暗転切断と候補引継ぎの合意は維持。

## 再現

```
# ROMDIRはJPN ROMからrun.resourcesで抽出。IMAGESは315枚のみ。
g++ -std=c++20 -O2 -I src tests/dq9_at_guard_regression.cpp -o guard
./guard ROMDIR/F01P00.bin ROMDIR/encfld.bin
g++ -std=c++20 -O2 src/pose_region.cpp -o pose_region
./pose_region ROMDIR box box1023 10000 -212975 -212974 16384 16384 10217 10217 1023
./pose_region ROMDIR box box4026 10000 -212975 -212974 16384 16384 10217 10217 4026
python -m player.pose_paths ROM IMAGES PATHS --end 312 --lag 3 --active 48 --phase 0 --tod 1 --calibration 240 315 --bias-radius 0.1
./pose_region ROMDIR PATHS/manifest.tsv GRAPH 100000
printf '%s\n' '[{"frame":300,"species":[57],"track":"cactus"},{"frame":312,"species":[57],"track":"cactus"}]' > obs.json
python pose_region_view.py GRAPH obs.json structural.json
python pose_region_view.py GRAPH obs.json seeded.json --seed 194290
g++ -std=c++20 -O2 validation/pose_region_compare.cpp -o compare
./compare ROMDIR PATHS/manifest.tsv 194290 0 5000 concrete.bin
python validation/compare_pose_region.py GRAPH concrete.bin --seed 194290
python tests/pose_region_view.py
```

既存run.pyへの自動接続なし。完全連続位置範囲、yaw/速度の物理関係、必要時分割、state2、同行者、退出、画面矩形再投影、ソフト順位が残る。全候補の安全な除外を宣言しない。旧固定経路比較を残す。