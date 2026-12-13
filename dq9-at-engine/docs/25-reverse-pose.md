# 映像から作った姿勢DAGを観測から入口へ逆にたどる

> **Astra旧資料｜現行の指示・優先順位ではない。** 画素一致の事後検査と、その時点の映像だけで選べる履歴を区別する。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

F01について、既存の build-pose が出力する全フレームのDAGに二つの問い合わせを追加した。ROMと画像だけで生成したグラフを残し、観測の変更時も同じグラフを使う。従来の observe-pose はそのまま利用可能。

## 観測と出生の関係

```bash
python run.py build-pose game.nds screenshots out --end 820 --lag 3 --active 48 --phase 0 --tod 1 --calibration 240 315 --bias-radius 0.1 --detect
python run.py reverse-pose out/graph validation/pose_examples/moomon.json free.json --explain
python run.py reverse-pose out/graph validation/pose_examples/moomon.json seeded.json --explain --seed 194290
python run.py reverse-pose out/graph validation/pose_examples/right_slime.json right.json --seed 194290 --explain
python run.py rank-pose out/graph out/observations.json scores.json --seed 194290
```

入力画像は上記条件で823枚。これらは story-98800.dst の実験仮説である。732Fだけの場合は735枚の入力で end を732とし、820Fを要求する例を除く。出力JSONには新しい名前を指定する。reverse_pose.py は標準ライブラリだけでも直接実行できる。

reverse-pose のJSONは追跡区間の配列で、各区間は同じ出生に対応する陽性観測の配列。たとえば次は2時点の同じモーモンと、その右に別のスライムがいるという仮説。

```json
[
  [{"frame":732,"species":56,"side":1},{"frame":820,"species":56,"side":-1}],
  [{"frame":820,"species":1,"side":1}]
]
```

frame は1始まり。side は任意で右が1、左が−1、0は制限なし。ここでは主人公に対するX差の符号が画面の左右に対応すると仮定し、slack はワールド単位で許す反対側への幅。任意の node はその時点の保持index。区間同士が同時に映れば対応は単射。非重複区間では同一個体の再発見も許す。現在は区間内で生成された個体に限る。入力は手動で選んだ条件で、自動検出の誤りを強制棄却に使う用途ではない。

cases の births は入力順に (種抽選k, 出生f, 出生index)。--explain の draws は最初と最後の種抽選の間で実際に消費した (k, f, site, 出生indexまたはnull)。逆走時は同じkを参照する許容raw集合を交差し、消費辺を越えたらその条件を作業領域から外す。seed付きでは越える前に r[Z+k] の条件をZ集合へ反映する。seedなしの別番号間は独立近似。後からseedを適用するには元グラフを再利用する。

各ケースの path_mask は経路番号のビット、Z_mask_hex は Z−lo のビット。両者が同時に成立する組だけを用いる。現在ATは各組の Z+Y を重複排除した current_AT。予算は同じ逆走層の文脈数で、上限超過は UNRESOLVED_LIMIT。未対応物理・連続姿勢領域を残すので certified は常に false。

rank-pose は build-pose --detect の observations.json を入力とし、検出群を省略可能な種候補として評価する。各経路・Zの一意な遷移を検査し、同時刻の単射最大重みをビット集合DPで求め、同じ現在ATでは最大値を採る。信頼済みtrackや過去への対応説明は reverse-pose 側で扱う。順位に一意性の保証はない。

## 追試結果

新規v9全描画で98800FのATを2325と1853にした2本は、98801〜99532Fの全732枚が一致した。99532Fの現在ATは2414と1942。最初の画像差は99599Fの右端2画素、99620Fには530画素差となる。両者は99532Fの保持index 8の種が異なる。98880Fで初めてATだけを変更した再生はロード時の履歴も異なるので区別する。

| グラフ | 手動条件 | 経路とZの組 | 現在ATの種類 | 2414と1942のうち残るもの |
|---|---|---:|---:|---|
| 732F | moomon | 6399 | 560 | 両方 |
| 820F | moomon | 6399 | 520 | 両方 |
| 820F | right_slime | 2049 | 168 | 2414 |
| 820F | right_moomon | 1716 | 136 | 1942 |

820Fの二条件は左に既存のモーモン、右に別個体を仮定した。右の種だけを変更した。左右は近似で、結果は自動認識による一意特定ではない。732Fで先の二つのスライムの保持indexと種を理想入力にした対照では、間に未観測のindex 7の生成が必要で、seedなしでも種抽選間隔は4。映像のモーモンだけでは2と4が残る。

## 検証コマンド

```bash
python tests/reverse_query.py --rank
g++ -std=c++20 -O3 -Isrc validation/check_probe.cpp -o check_probe
./check_probe out/rom out/paths/manifest.tsv 194290 5000 check.bin
python validation/verify_reverse.py out/graph check.bin
python validation/pixel_window.py EXE ROM DSM DST
```

check_probe は同じ共通エンジンを具体実行し、逆探索の支持を1経路・1候補ずつ検算する。pixel_window はv9の診断専用で、既知のCRC差を許容する。元のstory-98800.dstとmetaを使用する。2本に加え、開始AT4785の対照も出す。

実験用のコンパイル定義 DQ9_EXPERIMENTAL_FREE_CHASE は通常無効。state 10旋回とstate 4の変位後判定を試せる。99497Fの追跡解除は改善するが、99539Fの壁接触を解いておらず、99752Fの現在ATが実測2467から2414へずれる。通常ビルドへの置換には使わない。v4の根拠は func_02076b58、func_020332ac、func_020776a0、func_02077788、func_02033f44。
