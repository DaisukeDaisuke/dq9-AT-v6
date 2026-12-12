# DQ9 RTA録画デバッグ — ウォルロ限定の直接重み修正候補

## 対象と採用範囲

入力: ユーザー提供の `DQ9RTA_merged.tar.001` + `.002` を順に連結・展開した AV1 1920x720 15fps 45:44 のMKV。5fps / 512x192 に面積縮小し、左を上画面、右を下画面として使用。26区間、各4秒を抜き出した。全編の推論・全フレーム正解ラベルは行っていない。

開発は20,30,50秒の3区間。40,60秒は最初の失敗試作でも比較したため独立テストと扱わない。15,25,35,55秒は採用候補の選択後の追加評価。180,2400秒の別マップ試験はROIのみ。ラベルは手動概略矩形、部分遮蔽・画面端で曖昧な時点は除外し、種が不明な正例は-1。全て同じ録画で独立プレイではない。

**採用候補はウォルロ地方の実験用。全マップでの採用は棄却。** 別マップでROI検出の見逃しが残り誤検知も増える。`run_rta.py` は通常は元モデル、`--experimental-wollo` の場合にOCR確定したウォルロ地方だけ修正版を使用。他マップでは元モデルに戻し、教師不足は明示して推論を停止する。元モデルの別マップ精度も保証しない。

## 数値修正

既存のONNXを実行して各スケールの密な特徴とスコアを取得し、可視正例・背景負例を比較。最初の強い修正は全評価でTP28→46、FP7→2509、FN21→3となったため棄却。採用候補は開発3区間のみで18設定を比較し、正例重み0.25、ridge 0.005、残差gain 1.0を採用した。16pxヘッドは変更なし。32/64pxヘッドの `k32_W[0]`, `k32_bias[0]`, `k64_W[0]`, `k64_bias[0]` のみ変更。直接線形方程式で残差を求め、勾配更新・逆伝播・学習器は使用しない。位置回帰、追跡グラフ、教師エンコーダー、種のドメイン補正は変更なし。閾値0.625、ROI NMS0.25、IoU評価0.3。グラフと非変更初期化子が不変であることを3モデルで検証した。

| 区間 | 元 TP/FP/FN | 修正 TP/FP/FN |
|---|---:|---:|
| 開発20/30/50 | 13/4/20 | 22/4/11 |
| 比較40/60 | 15/3/1 | 16/5/0 |
| 追加15/25/35/55 | 4/1/9 | 11/3/2 |
| 別マップ180/2400 | 0/3/7 | 0/7/7 |

追加評価のF1は0.444→0.815、precision 0.800→0.786、recall 0.308→0.846。精度向上を全マップに外挿しない。正しいスライムとズッキーニャの見逃しが改善したが、木/背景に起因する可能性のある矩形誤検知も増加。

## 録画OCR・矢印・時間方向

地名パネルの白文字は録画縮小後に暗くなる。録画用OCRはmin(R,G,B)>130の比較を使用し、元のパネル形状、ROMフォント、辞書、ambiguity判定、2連続確定を保持。26区間の中央4フレーム（104画像）において元のOCRで名前確定0、録画用で62。62は自動確定数であり全ラベルの正答数ではない。

ROMの `data/ani/arrow0.spr` から `arrow3.spr` を初期化時に取得。v4 `src/Graphics/SPRSprite.cpp` の `TextureFileData`, `TexturePieceFileData`, `LoadFromSPR` に従って4bppテクスチャと16色パレットを読み出す。録画の色に許容差を持たせ、線状・長さ・位置条件で矢印を検出。青いスライムを一律消さない。`arrow_overlap` は遮蔽の可能性のメタデータであり、入力の塗りつぶし、隠れたモンスターの創作は行わない。短い矢印や他の青いUIへの誤反応は残る。マスク精度の全面ラベル評価なし。

既存モデルの3フレーム入力に加え、背景と局所の前後一致を検査したLK光学フローで1対1の可視個体関連付け。曖昧な関連付けは継承しない。直近最大3観測の全種スコアを平均し、margin<0.05ならaggregate_species=null。support=1は暫定、2以上は複数観測。未検出時に矩形を補完しない。時間的な関連付けは途切れる場合がある。地名変更/不明、区間境界では状態を初期化する。結合動画内部の同一地名でのハードカットを自動検出する仕組みは未実装なので、実行は元の連続区間単位に分ける。

25/55秒の2区間で元/新の統合ONNXを同じ教師バンク、閾値、NMS、サイズ制約、録画OCRで実行した。地名確定後に3フレーム入力が揃ったラベル時点だけ評価。元TP2 FP1 FN9、修正TP9 FP1 FN2。修正モデルの種正解は8/9（ROI対応済み）、時間集約も8/9。25秒の14番でホイミスライム(15)→スライム(1)に訂正されるが、別のズッキーニャが曖昧として保留になり、集約の全体正解数は同じ。support>=2に絞るとTP7 FP0 FN4となるため、暫定観測は削除せず別管理する。

## ファイル

- `rta_refined_detector.onnx`, `rta_refined.onnx`, `rta_refined_raw_teacher.onnx`: 同じ修正を適用したモデル。cached/rawを55秒区間の6番で実行し、矩形、score、valid、種ID等は一致、candidate_scores最大差7.45e-9。
- `patch.npz`: 既存initializerの置換値。16pxの値は同一。
- `tensor_verification.json`, `tune.json`, `raw_parity_rta.json`: 数値編集、選択結果、実行検証。
- `base_eval.json`, `new_eval.json`, `base_fresh.json`, `new_fresh.json`, `base_crossmap.json`, `new_crossmap.json`: 矩形ラベル・出力・対応。
- `temporal_*`, `ocr_arrow_eval.json`, `baseline.json`, `cli_smoke.jsonl`: 実推論ログ。
- `dense_debug.json`, `labels.json`: 開発の密なスコア診断とラベル。追加ラベルは `fresh_eval.py` と `crossmap_eval.py` に含む。
- `baseline.py`, `rta_edit.py`, `tune.py`, `fresh_eval.py`, `crossmap_eval.py`, `rta_adapter.py`, `evaluate_temporal.py`, `run_rta.py`: 再現コード。

## 再現

元バックアップのZIPをこのフォルダの `backup/` に展開し、`backup/original/dq9_full_reproducible.zip` を `original/`、`backup/release/dq9_ocr_roi_refinement.zip` を `release/` に展開する。元のROMを `game.nds` として用意する。ROM本体、教師画像・動画・元バックアップの再配布はしない。依存: Python, numpy, scipy, OpenCV, Node.js, FFmpeg, libonnxruntime.so.1.21。Python wheel不要（元キットのORT C API使用）。

```sh
python original/generate_onnx.py --out generated --model mnt/data/dq9_dynamic_teacher/encoder.onnx
python run_rta.py --video /path/to/DQ9RTA_merged.mkv --start 55 --duration 4 --bank backup/teacher/bank.npz --experimental-wollo --out test.jsonl
```

実際に上のCLIを55秒・2秒で実行し10行のJSONLを出力した。`--bank` は複数指定できる。既存バンクの10種以外は元キット `make_bank.py` でROM教師を生成して追加できるが、今回は新規教師生成を実行していない。全ての映像・全種の網羅を保証しない。

重み再計算の場合は元MKVから以下を実行する。`fit` は特徴採取のみ、`tune` が採用候補を保存する。`rta_edit.py patch` は最初の棄却実験の再現用であり採用候補ではない。別フォルダで実行すること。

```sh
mkdir -p clips
for t in 10 15 20 25 30 35 40 45 50 55 60 65 80 100 120 180 300 450 600 900 1200 1500 1800 2100 2400 2700; do
  ffmpeg -v error -ss "$t" -i /path/to/DQ9RTA_merged.mkv -t 4 -vf 'fps=5,scale=512:192:flags=area' -pix_fmt bgr24 -f rawvideo -y "clips/$t.raw"
done
OPENBLAS_NUM_THREADS=1 python rta_edit.py fit
OPENBLAS_NUM_THREADS=1 python tune.py
python rta_edit.py base
python rta_edit.py new
python fresh_eval.py base
python fresh_eval.py new
python crossmap_eval.py base
python crossmap_eval.py new
python evaluate_temporal.py base 25 55
python evaluate_temporal.py new 25 55
```

ORT起動時に環境由来のschema二重登録警告が出るが、上記の実行で推論結果が得られている。WebGPU/TensorRTは未実行。ラベルは概略矩形・同じ録画であるため、数値は限定的な検証結果であり、独立した正解データに基づく全編精度ではない。