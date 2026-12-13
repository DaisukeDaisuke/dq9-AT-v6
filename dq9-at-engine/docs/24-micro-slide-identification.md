# 24 観測が区別する過去とstate 2の修正

> **Astra旧資料｜現行の指示・優先順位ではない。** 8候補での比較を、直前区間全体の識別力に換算しない。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

添付24-review-instructions.mdを対象にした実装。目的は画像の個体観測に対応する過去の枝と相対乱数番号を説明し、現在ATの共同候補を返すこと。有限姿勢版を維持し、全連続領域の網羅やATの安全な棄却は宣言しない。

## v9の独立対照

正規story-98800.dstから312F進めた99112Fに戻し、ATだけを変更して8候補を640F再生。validation/eight_counterfactuals.py。seed 194290、Z=714,1975,2303,2311,2376,2688,3812,4836。全slot種と外生経路の一致で99352Fに8、99360Fに714/2303/2376、99460Fに2303/2376、99532Fに2376。現在AT=2414、99752Fでは2467。観測の完全性は検証だけの仮定。全5001件をv9で試したわけではない。

## 共有state 2

v4 func_020795e8はfld_mons_dataの行動mode/速度levelを設定。02076fdcは速度0/0x9a/0xe6/0x1c2を設定、02076da0は旋回速度0x328、02033710→0203348cは旋回後に旧速度と角度制限で変位、020771fcはtarget方向再設定と到着でstate1。Q12 sin/cos/atan（生成テーブルをJPN ROMの8192+129 halfwordと照合）、速度levelの遅延評価、保持nodeとtarget ID、実yawと目標yawを共通状態に追加。壁、地面、反応/行動全般、表示と内部更新の位相は未完成。従ってfree-horizontal branchのunsupportedを維持。

新規v9 truthからprepare_snapshot.py --end 420 --tod 1。添付at_snapshot_audit.cppを旧23版と修正版で実行。全5001Zの完全な種多重集合の連続一致は、99298F=8/8、99352F=8/8、99360F=3/3、99460F=0/2、99532F=0/1（旧/新）。真Z2376の旧種初差は相対263（99375F）、新は420まで差なし。終端Y=38、A=2414。粗XZ同一ビンの初差は旧203（99315F）、新238（99350F）。99301F slot0種57のXZは旧(-177201,-1714)、新(-177263,-1754)、実測(-177263,-1754)。99350Fでは実測X=-167789、モデルX=-168246、次行モデルX=-167789。描画と論理更新が1Fずれる反例で、座標丸めの閾値を合わせるための補正は入れていない。隣接±1Fのビン比較でも401Fで初差が残るので、全物理の一致とは言わない。新生個体の高さ819/実測824の差も残る。

## seedなしの過去から観測を説明

同じpose_region.cppを検証専用DQ9_POSE_SNAPSHOT_AUDIT付きでビルドし、途中状態と外生経路だけを入力。未来Y、敵、seedは構築に入れない。通常本番バイナリではsnapshot入口は無効。421標本、11266頂点/11271辺、最大80状態。種1/node78 (frame249=99360F) と種1/node8 (frame421=99532F) の理想正観測を与える。後からseedを適用すると全5001Zのうち前者のみ1608、後者のみ1638、両方516（現在AT333種類）。8候補内は前者3件、両方2376のみ。中間の種56/node7を追加すると124Z、91A。観測は内部の種とnode由来であって、画像認識の成功ではない。種抽選番号を入力に与えずpose_witnessで正解履歴を逆走すると、99360F group k33 / species k34、99460F group k35 / species k36、99532F group k37 / species k38。中間観測なしでも未観測の生成が消費2を説明。seedなしの同観測の終端Yは38,40,42,44,46,48,49,50,51,52,55。関係を捨てず他の履歴も保存。

## 領域と本体接続

node_domains.buildは親の到達済み部分箱を拡張して子セルと交差、同じ箱だけを共有する。指示書の0→1→2の偽の接続を除く。L-infinity速度包絡の数学であり、ROMの入力・yaw・速度・衝突まで含めた物理到達証明ではない。末尾lag clampを廃止。translated_originは固定変位列の起点区間を交差する。全連続領域の生成述語分割は依然未実装。

run.py build-pose は画像+ROMだけで有限姿勢版を生成、observe-poseは同じ保存グラフへ観測やseedを後から適用する。既存の具体runは維持。任意の検出グループの種候補は選言、任意スキップ、同時刻単射と信頼済みtrackを保持。pose_region_viewの順位は単一履歴内の重みの総和。pose_witnessは支持された親辺から観測対応、出生node、group、species_kを復元する。compact_y_dagは経路マスクの積と観測時点を保存、Zが複数Yを取る場合も経路間で和集合とする。固定経路内の排他性検査は維持。未校正の画像矩形はメタデータとして保存し、世界座標の強い棄却に使わない。

実際に315枚の画像でbuild-poseを再実行（312F+lag3、calibration240/315、bias-radius0.1、active48 phase0 tod1）。20経路1486頂点/1485辺、peak12。observe-poseも成功。新規v9で735枚の画像取得は成功したが、732Fまでの構築中に一時実行環境が失われたため結果は取得できなかった。先に確認した試験と実装を復元し、ソースを保存。今回の本番画像試験は312Fまで。連続領域分割、完全なROM物理、画像矩形の再投影、暗転跨ぎ自動接続、予算切れからの完全再開は未達。旧暗転切断・候補引継ぎ合意は維持。

## 再現

```
python validation/eight_counterfactuals.py EXE ROM DSM DST OUT --seed 194290 --indices 714 1975 2303 2311 2376 2688 3812 4836 --allow-crc-mismatch
python validation/prepare_snapshot.py OUT/2376.json SNAP --end 420 --tod 1
g++ -std=c++20 -O2 -I src validation/at_snapshot_audit.cpp -o audit
./audit ROMDIR SNAP 194290 0 5000
g++ -std=c++20 -O2 -DDQ9_POSE_SNAPSHOT_AUDIT src/pose_region.cpp -o snapshot-graph
# MANIFEST: quoted SNAP/trace.tsv, active=1 phase=0 tod=1
./snapshot-graph ROMDIR MANIFEST GRAPH 100000 SNAP/snapshot.tsv
printf '%s\n' '[{"frame":249,"species":[1],"nodes":[78],"track":"birth_a"},{"frame":421,"species":[1],"nodes":[8],"track":"birth_c"}]' > obs.json
python pose_region_view.py GRAPH obs.json seedless.json
python pose_region_view.py GRAPH obs.json seeded.json --seed 194290
python pose_witness.py GRAPH seeded.json witness.json --Z 2376 --Y 38
python run.py build-pose ROM IMAGES OUT --end 312 --lag 3 --active 48 --phase 0 --tod 1 --calibration 240 315 --bias-radius 0.1
python run.py observe-pose OUT/graph OBS VIEW
python run.py observe-pose OUT/graph OBS VIEW2 --seed 194290
```
ROMDIRはJPN ROMからrun.resourcesで抽出する。検証用snapshot graphを本番CLIには渡さない。ROM/DSM/DST/内部トレース/画像/生成済みDAGは配布ZIPから除外。