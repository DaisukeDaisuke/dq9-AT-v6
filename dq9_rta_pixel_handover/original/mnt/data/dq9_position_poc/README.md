# DQ9 JPN — スクリーンショットからの主人公座標推定 CPU PoC

## 実行方法

Python 3.11 以降、Node.js（GP2 展開用）、`requirements.txt` のライブラリが必要。
実行時に実際の NDS ROM を読む。抽出済みマップ画像や座標 DB は入力しない。

```sh
python -m pip install -r requirements.txt
python estimate.py game.nds screenshots result.json
```

`screenshots` は上下を縦に連結した 256×384 RGB PPM の連続画像（`1.ppm`, `2.ppm`, …）。番号順に処理する。画像はゲームの進行順で欠落がないことを想定。ROM と画像以外の実行時入力はない。現バージョンは全区間を使うオフライン推定で、ネイティブ解像度専用、単一マップ区間向け。

出力 `positions` の各要素は `chunkx`, `chunkz`, `x`, `z`（chunk 内ワールド座標）、`raw_x`, `raw_z`（符号付き Q12）、`map_candidates`, `map_names`, `quality` を含む。chunk は16ワールド単位、負座標にも floor division を適用する。

## モジュール

- `rom_assets.py`: ROM から NitroFS/NARC/GP2、ミニマップ画像・設定、マップ名、入口候補、ARM9 の三角関数・atan・十字キー角度テーブル、矢印スプライト情報をメモリに展開する。`gp2.js` は添付 node-dq9-tools_v2 のライブラリで、V3 のコードではない。
- `vision.py`: 5bit 色の背景指紋照合とオリジナル画像座標への登録、マーカー候補・タッチ矢印方向。マップ名は ROM の画像対応から取得し、画面のマップ名の文字認識は未実装。
- `movement.py`: 画像に依存しない Q12 の水平自由移動カーネル。v4 `func_02032e58`, `UpdateGameObjectTurn_02033710`, `func_0203348c`, `func_020332ac`、`ExtendedVectorMath.cpp`, `func_020c2c5c`, `func_020c2f18`, `fix32_Atan2.cpp` を参照。速度上限393、加減速40/tick、旋回804/tick。旋回後に旧速度から変位を計算する。衝突、強制移動、梯子等は未実装。
- `estimate.py`: 描画差分による tick 仮説、角度補正の推定、Viterbi マーカー対応、入口候補選択、mini 量子化範囲を満たす移動軌跡の有界最小二乗推定。角度補正はクリップごとに一定と仮定。厳密な移動再現・候補全列挙ではない。
- `capture.py`, `known_input.py`, `evaluate.py`: 評価専用。推定器に import されない。DSM と内部座標はこの経路だけで読む。

## 検証の再現

ヘッドレス v8 の実行ファイル、添付 story.dsm、指定 DST と対応 `.dst.meta` を利用する。

```sh
python capture.py /path/dq9-movie game.nds story.dsm /path/story-98800.dst capture-98800 --allow-crc-mismatch
python estimate.py game.nds capture-98800/screenshots result-98800.json
python known_input.py game.nds story.dsm result-98800.json 98800 known-98800.json
python evaluate.py result-98800.json capture-98800/truth/positions.jsonl known-98800.json metric-98800.json
```

78000、185000 についても同様。各180フレーム。提供 ROM の CRC E8E285F2 と DSM の E86470EF が異なるため明示的な override が必要だった。既存 DST の seed metadata を復元時に引き継いだ。元の RTA/DSM との完全同期を証明したものではない。再取得した540画像は以前の取得分と全件一致した。

評価結果は `metrics.json`、各フレーム比較は `comparison-*.csv`、画像のみの出力は `result-*.json`、既知入力テストは `known-*.json`、自由移動の単体試験は `unit-tests.json`。ROM の SHA-256 と評価前出力のハッシュ、実行時間は `run-manifest.json`。ROM・スクリーンショット・DSM・DST は同梱していない。

## 実測結果と限界

描画の3フレーム差を補正した XZ RMSE は 185000: 0.09400、78000: 0.17607、98800: 0.04059。暗転等で観測できない範囲を除く。98800 は M01→F01 の ROM 入口候補が一意となり、開始位置が正解と一致した。ただし移動元を画面から直接認識したわけではない。78000/185000 は入口からの全履歴がないため、入口を強制せず、観測から初期位置を推定した。

既知入力の相対積算 RMSE は順に 0.62961、0.16388、0.08912。98800 の入口からの絶対積算 RMSE は0.32855、mini 制約から開始タイミングを選択した場合0.14238。既知入力であっても tick・カメラ・衝突を完全に再現できていない。

3区間は主にタッチ操作であり、十字キーの8方向は単体試験のみ。矢印がない移動を映像から識別する処理は未実装。タッチ矢印の長さは方向決定後の速度には使用しない（移動開始閾値とは別）。

F01/H03 の同一画像・同名マップは候補を保持する。暗転中は観測ではなく外挿、任意解像度・圧縮の RTA 映像、連続マップ遷移、XY 特殊ミニマップ、動的マップ、地形 `.col2` の衝突再現は未対応。背景照合はネイティブ RGB5 の一致に依存する。今回の測定は一般化性能やリアルタイム性能の証明ではない。

今後は画像アダプターから独立した状態遷移を完成させ、入口からの厳密な Q12 軌跡候補を tick・入力角・衝突・カメラ状態の仮説ごとに保持し、mini 観測と矛盾する候補を除外する方式へ移行する。