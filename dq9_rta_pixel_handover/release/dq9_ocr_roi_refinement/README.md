# DQ9 ROI直接重み修正 + 上画面OCR (試験版)

元の `dq9_full_reproducible(1).zip` に追加するコードとモデル。ROM、ROM教師画像、エミュレータ本体、DSM、DSTは同梱しない。元のキットとプロジェクト添付が必要。

## 何を変えたか

- v9の `story-98800.dst` から `story.dsm` を再生し、全フレーム描画したネイティブ上下256×192画素を10フレーム間隔で取得。元キットと同じCRC不一致許容オプションおよびDSTのseedを使用した。
- 元の `repaired_fused.onnx` の既存中間特徴をORTで取得し、目視矩形に対するIoUと誤検出を使って残差をリッジ回帰で直接求めた。64スケールの `k64_W` の存在スコア行と `k64_bias[0]` のみ変更。16/32スケール、位置回帰、種エンコーダー、追跡グラフは不変。勾配学習なし。存在閾値0.625、教師類似度閾値0.11544733494520187は維持。
- v4の `src/Combat/Main/func_020a27cc.cpp` のカメラ定数 `0x7999 / 0xe000 / 0xf000` を確認し、元キットのROM頂点・通常カメラ由来サイズ包絡線と包含抑制を維持。`func_02073d58.cpp` の12スロットと `IsVisible` は内部状態で、画面に描画された個体数や完全遮蔽を証明しないため、新しい硬い個体数上限・RAM由来ラベルとして使用しない。`func_020733d8.cpp` の出現nodeと実描画矩形も混同しない。包絡線は新規に全種計算していない。追加のIoU 0.25 NMSは試験的で、近接した別個体を抑制する可能性があり `--no-nms` で解除できる。
- OCRはROM内のビットマップフォントと添付CSVの表示名辞書を使用。上画面の茶色・金色枠を検出して白画素の対称差で比較。2連続観測で確定。曖昧・非フィールド・空候補・教師欠落時は未観測とし、前マップの候補/トラック/時系列入力を流用しない。
- `encfld.bin` の map ID→table ID と `enc.json` の table ID→種を結合。昼夜や地形を地名だけで断定しない。同じ表示名を持つ複数zoneの候補は和集合。通常223表を元ROMと照合し不一致0件、149マップ。ウォルロ地方は同名高台も含め10種、エラフィタ地方は9種。宝の地図表は承認対象外。
- GitHubのenc.json本体を指定可能。`enc_species_v1.0.1.txt` は同ファイルの正の通常出現種だけを抽出した固定スナップショット（原本の全情報ではない）。GitHub連携で取得・照合したが、実行環境の外部ネットワークからrawファイル取得はできなかったため実測はこの抽出版で行った。

## ファイル

- `refined.onnx`: キャッシュ済み教師埋め込み入力の統合モデル。
- `refined_raw_teacher.onnx`: 教師画像入力の統合モデル。同じ重み修正。99130でcached/rawの矩形・種・候補スコア一致。
- `refined_detector.onnx`: ROIのみの検証用。
- `head_patch.npz`, `fit.json`: 数値編集と元/新モデルのSHA-256。
- `map_ocr.py`, `replay_ocr.py`, `make_bank.py`, `capture_samples.py`, `refine_roi.py`, `verify_roi.py`: 実行・再計算コード。
- `roi_eval.json`, `fused_metrics.json`, `fused_baseline.jsonl`, `fused_edited.jsonl`, `ocr_eval.jsonl`, `raw_parity.json`: 実測ログ。
- `labels_98800.json`: 目視による概略矩形。ユーザー提示の99050/99130は修正計算に含まれる回帰例。隣接フレームは独立した録画ではない。

## 再現手順

元キットを展開・モデル生成し、以下の例のKIT、ROM、DST、EMU、MODELROOTを実際のパスに設定する。依存は元キットのrequirementsおよびORT C API 1.21、Node.js。すべてUTF-8。

```sh
KIT=/path/to/dq9-restored
ROM=/path/to/game.nds
DST=/path/to/story-98800.dst
EMU=/path/to/v9/desmume/movie-native/dq9-movie
MODELROOT="$KIT/generated/mnt/data"
python "$KIT/generate_onnx.py" --out "$KIT/generated"
python capture_samples.py --exe "$EMU" --rom "$ROM" --movie /path/to/story.dsm --dst "$DST" --out frames --frames 98810:99850:10
```

OCRのみ（教師不要）:

```sh
python replay_ocr.py --kit "$KIT" --rom "$ROM" --map-csv dq9_map_list_jpn.csv --frames frames --enc-snapshot enc_species_v1.0.1.txt --ocr-only --out ocr.jsonl
```

実際のenc.jsonを使用するには、`--enc-snapshot enc_species_v1.0.1.txt` を `--enc-json /path/to/enc.json` に置換する。取得先: https://github.com/DaisukeDaisukeForks/dq9-AT-V3/blob/main/enc.json

教師バンク（今回の代替背景と部分レンダリングを再現。歴史的バンクのハッシュ再現ではない）:

```sh
python make_bank.py --kit "$KIT" --rom "$ROM" --ids 1,3,15,23,27,32,56,57,63,179 --frames frames --labels labels_98800.json --cache cache/wollo --out bank-wollo-expanded.npz
python make_bank.py --kit "$KIT" --rom "$ROM" --ids 5,12,26,29,33,60,80,142,144 --frames frames --labels labels_98800.json --cache cache/elafita --out bank-elafita.npz
python replay_ocr.py --kit "$KIT" --rom "$ROM" --map-csv dq9_map_list_jpn.csv --frames frames --enc-snapshot enc_species_v1.0.1.txt --model refined.onnx --encoder "$MODELROOT/dq9_dynamic_teacher/encoder.onnx" --bank bank-wollo-expanded.npz --bank bank-elafita.npz --out predictions.jsonl
```

既存の教師バンクも複数 `--bank` で読み込める。マップが切り替わって未収録種が現れたときは `missing-teachers` を出力する。候補を削って誤った種を強制確定しない。任意の種セットは `make_bank.py --ids ...` で作成可能。`--auto-bank-cache /path/to/cache --backgrounds /path/to/backgrounds.npy` でも未収録種をオンデマンド生成する。背景はRGB uint8 `[N,3,32,32,3]`。元キットの背景復元物、または次のように今回の背景を生成できる。

```sh
python -c 'import pathlib,numpy as np; from make_bank import background_samples; np.save("backgrounds.npy",background_samples(pathlib.Path("frames"),pathlib.Path("labels_98800.json")))'
```

オンデマンド生成は既存バンクなしの4フレームで実行し、ウォルロ10種1657教師を新規生成して99130で種57の検出まで確認した（`auto_test.jsonl`）。レンダラーに対応していない種では停止する場合がある。ゲーム画面からの自動選択であり、すべてのマップ・特殊モンスターのレンダリング対応は保証しない。NMSやサイズ制約は `--no-nms`、`--no-size-gate` で比較できる。

重み再計算（付属モデルをそのまま使う場合は不要）:

```sh
python refine_roi.py --kit "$KIT" --model "$MODELROOT/dq9_roi_repair/repaired_fused.onnx" --frames frames --labels labels_98800.json --out rebuilt-patch --lambda .001
python verify_roi.py --kit "$KIT" --base "$MODELROOT/dq9_roi_repair/scale_complete_residual_detector.onnx" --patch rebuilt-patch/head_patch.npz --frames frames --labels labels_98800.json --out rebuilt-patch
```

## 実測と限界

同じ拡張教師バンク、閾値、OCR、NMS、サイズ方針で65推論ステップを比較。未使用の17ラベルフレームでは、種+ROI(IoU>=0.3)のTP/FP/FNが11/3/2→12/2/1、F1 0.815→0.889。ROIのみは両方0.889。NMSなしのROI単独試験では未使用19フレームで0.828→0.800と悪化するため、重み単独の一般的向上を主張しない。NMS付きの同条件では0.889→0.889。99050は誤検出0、99130は57の検出、99520は57誤分類→56。99520はNMSで選択された矩形の変化を含む。ラベルは概略で、隣接フレーム・同一ムービーのため独立データではない。

エラフィタ地方は別のv8 DSTをv9で復元して200050以降の地名、200060の候補確定、200080以降5推論ステップを実行。ウォルロからキサゴナへの同一再生区間の地名変化と停止も確認した。長時間のv9再生は実行時間上限に達したため、キサゴナ地下階の連続切り替え・長時間全体F1・追跡IDの正答率は未実証。代替教師背景は今回の開発用負例から生成しており歴史的教師と非同一。ROM内フォントOCRはネイティブ画面用で、縮小録画・圧縮ノイズ・別言語・全UIへの頑健性は未保証。

参照元: https://github.com/DaisukeDaisukeForks/dq9-AT-V3 (`source-runtime.mjs`, `map-registration.mjs`, `location-worker.mjs`)、固定upstream https://github.com/DaisukeDaisuke/dq9-AT/tree/6d9ad00ee1be5cd669bc3b32621deff2b4a53038 (`web/map-name-roi.mjs`, `web/map-name-match.mjs`, `web/font-core.mjs`, `web/encounter-distribution.mjs`)。原本enc.json SHA-256 `d9548cb86385aa7b31b9735d0eeb042d470b9181873ae71de239762aba017c20`。