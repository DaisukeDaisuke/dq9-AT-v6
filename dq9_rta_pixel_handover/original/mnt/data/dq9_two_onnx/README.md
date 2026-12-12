# DQ9 2段階・直接構築ONNX PoC

目的：過去3枚の下画面から種類非依存のモンスターROI・追跡番号を出すモデル1と、同一追跡IDのROI時系列から種類を出すモデル2。旧シルエット候補生成器は不使用。重みは共分散行列・固有値分解・正則化最小二乗・教師からの直接埋め込みで決定。勾配更新0、GPU学習0秒。ただしデータを用いた統計的学習である。良好な認識性能を達成したとは主張しない。

## ファイル

* `detect_track.onnx` (v2): 全画面の密な畳み込みNN、物体スコア・ROI・過去位置の回帰、ONNX内のTopK/NMS・一対一関連付け・ID割当。
* `species.onnx` (v2): ROI3時点のペア背景不変射影と直接生成した時系列プロトタイプ層、257種類IDのスコア。
* `species_ids.json`: スコア列とROMの種類ID・名称の対応。
* `v1/`: PCA/ReLU/リッジ初版の両モデルと測定データ。`v2_f1/`: v2の厳しい動作点の測定。
* `metrics.json`, `predictions.json`: v2の調整データ再現率80%以上を選んだ閾値0.8の実測。
* `review-*.jpg`: 左が目視矩形、右が推論結果。緑は位置一致（種類一致とは限らない）、赤は誤位置。
* `atlas.py`, `extract.py`, `render.py`: 既存PoCのCPU近似描画器を使ったROMクリップ抽出。正本Astra製WebGPU rendererの実行ではない。カメラ・fogの正確な再現なし。`atlas_manifest.json`に失敗種を記録。

## モデルの入出力

RGB float32 0..1。時間の古い順にRGBを連結。10ゲームフレーム間隔の3枚（現在、10、20フレーム前）。座標は下画面256×192のピクセル。

モデル1 inputs: `frames` [1,9,192,256], `prev_boxes` [96,4] float32 (x1,y1,x2,y2), `prev_ids` [96] int64 (-1は無効), `next_id` [1] int64, `threshold` [1] float32. 初回 prev_boxes=0, prev_ids=-1, next_id=0。

outputs: `boxes` [96,4], `scores` [96], `valid` [96] bool, `track_ids` [96] int64, `next_id_out` [1], `predicted_previous_center` [96,2]。状態を次回に渡す。スコアは校正済み確率ではない。逆方向移動量の回帰重みは直接計算、NMSと相互最小コストによる離散的なID割当は固定のONNX演算であって学習済み関連付けネットではない。最大96候補、完全遮蔽・連続未検出からの再識別は未対応。

モデル2 inputs: `roi_frames` [B,9,24,24]、個体ごとに正方形パディングした3枚。履歴が短い場合は最古のROIを反復。outputs: `species_scores` [B,257], `species_id` [B] int64。ROM上の見た目や名前が同じ別IDがあり、全IDの一意識別を保証しない。出現候補の制限は本体には入れない。

## 実測と制約

ROM出現258種中257種、12128クリップ、36384姿勢画像。13種はappearのrate=2曲線が既存デコーダー未対応、ID44は辞書名ASCII解釈エラー。全モーションをフレーム単位でレンダリングしたものではなく、各モーション2位相・8方向・3姿勢、pitch35度。v2種別用24256合成クリップ。ヘッドレスv8の100秒既存画像 + 40秒新規評価 + 25秒新規目視負例。画像取得のみ（restore/step/screenshot/quit）。Lua、RAM、ワールド座標、nodeは教師ラベル・推論に使わない。シードとCRC overrideは以前と同じ。目視矩形による正解IoU>=.3、追加で.5の結果あり。繰り返し観測を含む。

v2: 55001検出パッチ、うち30745実画像パッチ、3651 hard negatives。検出モデル重み計算約1.69s、種別約1.01s、データ生成・追加パッチ約24.9s（別途ROM描画32.4s）。GPU学習0。819時点の連続推論。初版は98800の位置8/13、FP96、追跡5/18、種類位置0/13。v2 F1動作点1.15では位置0/13、FP6、城下町FP0。再現率優先0.8では98800位置5/13、FP189、種類位置1/13、追跡0/18。新規160000位置4/7、FP33、種類位置1/7、新規200000位置1/4、FP90、既知種類+位置0/3。negative 125000/140000の18枚でFP2、town9枚でFP7。0.8でも実用水準にない。

正しい目視ROIを供給した種別モデルv2：98800 exact ID 1/13、ROM名一致3/13、top5 exact ID 9/13。ウォルロ6種に限定すると12/13（診断用、実運用に入れていない）。新規の既知種10観測はexact3/10、名前4/10。実時系列16観測 exact3/16、名前8/16、top5 11/16。最後の1枚を反復してもexact3/16、名前9/16、top5 13/16。時系列の種類識別に明確な優位性なし。514枚のROM合成診断では初版97/514、v2 268/514（exact ID）、背景は新規だがROM姿勢自体は学習用と同じ。独立した全種の実写検証ではない。

v2はv1結果を見て改訂した探索的比較。検出閾値は78000だけで決めたが、同じ評価映像を再利用しており完全な独立評価ではない。新規ラベルの種不明1件は位置評価のみ。画像の一部が見切れた対象は一部ignore。目視ラベルは完全無誤差ではない。v1評価の種不明1件の種別分母は修正前（該当正解0）。WebGPUは実測していない。CPU実測はONNX Runtime 1.21.0 C API。正本描画エンジンを直接実行した教師ではない。

## 再現

Python NumPy/SciPy/OpenCV/Numba/Torch（構造チェック）、Node GP2展開、Linux ORT 1.21共有ライブラリ。通常のONNX Runtime Python/JSでもモデルを実行可能。ROM、DST、DSM、大量の教師・実画像は同梱しない。各入力パスを環境変数で変更可能。

```
python atlas.py game.nds /tmp/dq9clipatlas
# capture_screen.pyで78000:3600F, 98800:1800F, 185000:600Fを/tmp/dq9longへ
# 125000/140000/160000/200000:600F、150000/155000/170000/190000/195000:300Fを/tmp/dq9newclipsへ
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python new_labels.py
python build.py
python evaluate.py
mkdir -p v1
cp detect_track.onnx species.onnx build_metrics.json metrics.json predictions.json v1/
python build_v2.py
python evaluate.py
mkdir -p v2_f1
cp metrics.json predictions.json v2_f1/
DQ9_RECALL80=1 python evaluate.py
```

`capture_screen.py` 引数: executable rom movie dst output_root count. `ort_native.py` は公式OrtApi v1.21.0の公開C ABIのみ利用。Python onnxruntime wheelは環境に無く導入試行失敗、システム共有ライブラリを使用した。共有ライブラリは起動時schema重複警告を出すが、両モデルの実行は成功。元repoへの変更・commit/pushなし。