# DQ9 認識・エンカウントルーター 完全引き継ぎ手順

## 0. 構成と保全範囲

本ZIPは旧ZIPを別途要求しない。独自コード、ラベル、直接計算済み重み、初期化子、グラフ、評価ログを収録した。`original/` は当初の再構築キットを一切変更せず展開した内容。内部ZIPの原本（SHA-256 `2575f0be5e454e387e5c732df7548768616ba7d2ef4daf8529abbb98e09434ee`）は `original/` に展開済みであるため、重複するZIP本体はGit版に収録しない。`release/dq9_ocr_roi_refinement/` は旧OCR/ROIキットの原本コードとパッチ。生成可能なONNXを除いた。`provenance/` に変更前の接続コード、各監査資料を保全。`backup/raw_tensors/` は当時の独立した重みスナップショット。ROM本体、抽出アセット、全動画、v4、実行バイナリは同梱しない。

教師 `backup/teacher/bank.npz` は実測時の10種の原本であり、過去のROM教師と同一の再生成がこのバンクについて確認されていないため例外として収録。原本を置き換えず、再生成物は別パスへ。元動画・欠損補完バイトは収録しない。動画の不足は第5節を参照。モデル再生成には動画不要。

Windows互換のため、`backup/raw_tensors/before/` と `after/` では大文字名と競合する小文字側の9テンソルを各ディレクトリで改名した。`a.npy`、`b.npy`、`k16_b.npy`、`k16_u.npy`、`k32_b.npy`、`k32_u.npy`、`k64_b.npy`、`k64_u.npy`、`local_a.npy` の拡張子直前に `__lowercase` を付加している（例：`a__lowercase.npy`）。元のテンソル名はこの接尾辞を除いた名前であり、大文字側の名前と全テンソルのバイト列は変更していない。`provenance/backup_manifest.json` と `SHA256SUMS` は収録パスに対応する。

## 1. 展開・依存関係

```sh
unzip dq9_rta_species_handover.zip -d dq9-handover
cd dq9-handover
sha256sum -c SHA256SUMS
(cd original && sha256sum -c SHA256SUMS)
```

Linux x86_64 / Python 3.13.5、NumPy 2.3.5、SciPy 1.17.0、OpenCV 4.13.0.92、Node.js 22.16.0、FFmpeg、ONNX Runtime C ABI 1.21.0。歴史的全レンダリング・再計算用は `original/requirements-rebuild.txt`、`original/environment.json` を参照。

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install numpy==2.3.5 scipy==1.17.0 opencv-python-headless==4.13.0.92
# 全歴史的ビルダーを実行する場合のみ:
# pip install -r original/requirements-rebuild.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

ONNX Runtime Linux x64 v1.21.0 を https://github.com/microsoft/onnxruntime/releases/tag/v1.21.0 から取得し、展開した `lib` を `LD_LIBRARY_PATH` に追加する。`libonnxruntime.so.1.21` がなければ同ディレクトリで実体 `libonnxruntime.so.1.21.0` へのリンクを作る。Python版onnxruntimeは本コードには不要。C API版は `original/mnt/data/dq9_dynamic_scale/ort_native.py` を使う。

## 2. 生成済みONNXの完全復元（勾配更新0回）

```sh
python rebuild_models.py
```

このコマンドは元ソースを変更せず、(1) 原本の `original/generate_onnx.py` で9モデル、(2) `refine_roi.edit` と `head_patch.npz` でOCR修正版3モデル、(3) 同関数と `patch.npz` でRTA修正版3モデル、(4) `build_open.py` と `new_basis.npz` / `expanded_basis.npz` でOpen-set版5モデルを生成する。合計20の配布モデルについて保存時のSHA-256を検査する（旧9モデルは元ビルダー内部、残り11は `MODEL_SHA256.json`）。実験用の追加出力も生成するが、既定実行には使わない。

`encoder.onnx` の個別再生成:

```sh
python original/generate_onnx.py --out generated --model mnt/data/dq9_dynamic_teacher/encoder.onnx
```

出力: `generated/mnt/data/dq9_dynamic_teacher/encoder.onnx`。SHA-256 `6c1a54281335badac804ecb6f0b1806fcbbc018d05ae8a2fef8629fa3b926dc3`。この手順はROM不要。元の計算済みテンソルとグラフを再構成するもので、再学習ではない。

## 3. 指摘されたソースの復元場所

以下はROMから生成するものではないため、オリジナルを直接収録している。新環境ではZIP展開だけで復元できる。

| ファイル | 配置・使い方 |
|---|---|
| baseline.py | ルート。`python baseline.py`（clips、ROM、bank、再生成モデルが必要） |
| replay_ocr.py | `release/dq9_ocr_roi_refinement/replay_ocr.py`。元の単独OCR実行・教師キャッシュ実装 |
| verify_roi.py | `release/dq9_ocr_roi_refinement/verify_roi.py`。元の検証実装 |
| refine_roi.py | 同上。protobuf編集とトレースの支援 |
| make_bank.py | 同上。ROM教師生成 |
| build_open.py | ルート。既存グラフに局所RBFと未知棄却を直接構築 |
| 当初の全重みビルダー | `original/mnt/data/` 内および元ZIP。`original/README.md` 第4節に計算順序 |

`baseline.py` は上記 release の同名モジュールを読み込むように元から構成されている。`router_map_ocr.py` はルーターの元 `map_ocr.py` をバイト単位で保存した別名。`enc_route.py` のimport一行だけを変更し、legacy OCRとの名前衝突を回避した。接続コードはv2の `run_rta.py`、`rta_adapter.py`、`open_decode.py` をルートに配置した。

## 4. ROM・提供済みソースの復元

プロジェクト原本を `/path/to/project-files` に集める。ROM SHA-256は `b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d`。

```sh
PROJECT=/path/to/project-files
cat "$PROJECT"/dq9_nds_4b219246.nds.gz.00{1,2,3} | gzip -dc > game.nds
echo 'b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d  game.nds' | sha256sum -c -
```

ルーターは起動時にROMからfont GP2、minimap OBG、COL2、maplist9、encfldを読み、矢印4 SPRを取り出す。中間アセットファイルを別途用意する必要はない。必要なGP2/ROM読取コードは当初の独自ソースに保持済み。v4参照原本 `dq9-code-prebuilt_v4-sandbox.tar.gz` はプロジェクトから展開する（認識実行自体には不要）。参照箇所はルーターの `provenance/router_original/README.md`、`RTA_README.md`、`original/README.md` に記録。

歴史的教師の再生成と検証（元のDSM/DSTとv8/v9エミュレータ添付を使用）:

```sh
cd original
python restore_project_inputs.py --project-dir "$PROJECT" --rom ../game.nds
python restore_teachers.py --rom ../game.nds --out rebuilt --verify
cd ..
```

元キットの添付要件、CRC、レンダラー、フレーム復元の詳細は `original/README.md`。v8エミュレータ添付が無い環境ではその歴史的再レンダリングができない場合がある。20モデルの復元と保存済み教師による現行認識には不要。

拡張ウォルロ教師の再生成（別ファイルに出力。保存済みバンクとのビット一致は未保証）:

```sh
ROOT="$PWD"
cd release/dq9_ocr_roi_refinement
python capture_samples.py --exe /path/to/v9/desmume/movie-native/dq9-movie \
  --rom "$ROOT/game.nds" --movie "$PROJECT/story.dsm" --dst /path/to/story-98800.dst \
  --out frames --frames 98810:99850:10
python make_bank.py --kit "$ROOT/original" --rom "$ROOT/game.nds" \
  --ids 1,3,15,23,27,32,56,57,63,179 --frames frames --labels labels_98800.json \
  --cache cache/wollo --out bank-wollo-regenerated.npz
cd "$ROOT"
```

`--ids` を必要種へ変更して追加バンクを作る。キャッシュは種セットごとに分離する。全種対応は未保証。元バンクと同じハッシュが確認できるまで `backup/teacher/bank.npz` を削除しない。

## 5. RTA動画の復元

完全な原本 `.001` と `.002` がある場合のみ、順番に連結してtarからMKVを取り出す:

```sh
cat "$PROJECT/DQ9RTA_merged.tar.001" "$PROJECT/DQ9RTA_merged.tar.002" > DQ9RTA_merged.tar
tar -xf DQ9RTA_merged.tar
```

過去の調査では分割添付が短縮されており、連結だけで当時の作業用MKVを完全復元できなかった。本ZIPには欠損補完バイトを収録しない。`recovery/video_manifest.json` に調査時のサイズ・SHA・オフセットを監査情報として保持する。完全な原本動画を用意すること。過去の補完バイトを別途所有する場合に限り、`restore_video.py` の `--gap-dir` にそのディレクトリを指定して当時の作業版を復元できる。

```sh
python restore_video.py --project-dir "$PROJECT" --gap-dir /path/to/external-gaps --out DQ9RTA_merged.mkv
```

外部補完ファイルがなければこの手順は実行できない。モデル・独自コードの復元には不要。動画が不足する場合は完全復元したと主張しない。

## 6. 統合認識の実行（別ZIP不要）

```sh
python -m unittest -v test_router
python run_rta.py --rom game.nds --video DQ9RTA_merged.mkv \
  --start 25 --duration 3 --bank backup/teacher/bank.npz \
  --maps dq9_map_list_jpn.csv --enc-snapshot enc_species_v1.0.1.txt \
  --debug-unknown --out result.jsonl
```

enc.json本体を使う場合は `--enc-snapshot ...` を `--enc-json /path/to/enc.json` に置換。元URL https://github.com/DaisukeDaisukeForks/dq9-AT-V3/blob/main/enc.json 。配布スナップショット223表は通常種集合のみで、確率全体の複製ではない。手書き範囲 `ranges.txt` は監査専用。`run_rta.py` はルーター候補、教師バンク、未知棄却、時間関連付けを結合。村・町等では認識を止め、教師不足は明示し、`--debug-unknown` 時だけ未知矩形を出す。`--bank` は複数回指定可能。

既定はOpen-set版の旧ROI。`--experimental-roi` は同じ未知棄却付きの拡張ROI版で、優位性が未確立のため選択制を維持。最大120秒の連続区間ごとに起動し、編集カットではリセットする。

## 7. 数値再計算（任意、原本と分離）

元モデルのビット一致復元は2節を使う。新しい計算実験は別の作業コピーで行う。RTAの `baseline.py`、`rta_edit.py fit`、`tune.py`、追加評価コマンドは `RTA_README.md` のクリップ抽出手順に従う。`rta_edit.py patch` は棄却した実験なので既定に使わない。ネイティブの `verify_roi.py` の再実行は `release/dq9_ocr_roi_refinement/README.md` の capture_samples と verify_roi のコマンドに従う。元の全数値ビルダーは `original/README.md` 第4節、初期実験の各READMEに記録。数値の再計算が異なるBLAS・ランタイムでビット一致するとは保証しない。

## 8. 検証と制限

今回20モデルのSHA一致、元の297ペイロード一致、ルーター4テスト、25秒から3秒の統合推論を実行した。実行ログ `integration_smoke.jsonl` / `integration_smoke.log`。C API環境からのschema登録警告とONNXの上書き可能パラメータ警告は出たが終了コード0。全編精度・全種教師の再生成・昼夜自動判定・すべての歴史的実験の数値再計算は今回の納品検査に含まない。認識改善そのものは今回実施していない。`AGENTS.md` の納品条件に従って、次回も新たな不可逆成果を保存する。

## 9. 2026-12-12 映像認識追加実験の復元

第8節までの検証記録は旧引き継ぎ版のもの。今回の新規実験の設計・
実測・再計算手順は `VISION_BRIEF_RESULTS.md` を参照。
旧20モデル、`encoder.onnx`、`baseline.py`、`replay_ocr.py`、
`verify_roi.py` の原本と復元経路は維持している。

```sh
python rebuild_models.py
python vision_quality.py
python vision_rom_proposal.py --weights vision_rom_weights.npz
sha256sum -c VISION_MODEL_SHA256SUMS
```

存在・品質分離案は棄却。ROM前景投影は候補再現率で有望だが、
確定種・誤検出・追跡の検証は未了。どちらも既定認識には未接続。
旧統合CLIの仕様・エンカウントルーターは変えていない。
新規モデルは保存済み係数から復元し、動画とROMを要求しない。
現環境の分割tarはヘッダー通りの動画サイズに達していた。
第5節の欠損記述は旧環境の記録。動画は一切同梱していない。

## 10. 種識別器の統合実験（2026-12-12）

`SPECIES_BRIEF_RESULTS.md` に採用判断、比較結果、データ制限を記録した。
両実験は確定種の成績で既定に劣るため、本番CLIは変更していない。
元の24モデルに加え、今回の3モデルを保存時のSHAまで復元する。

```sh
python rebuild_models.py
python vision_quality.py
python vision_rom_proposal.py --weights vision_rom_weights.npz
sha256sum -c VISION_MODEL_SHA256SUMS
python species_common.py
python species_adapted.py
python species_adapted_fixed.py
sha256sum -c SPECIES_MODEL_SHA256SUMS
```

`species_common_weights.npz` と `species_adapted_weights.npz` は独自の
計算済み埋め込み・直接構築係数。動画やROMを必要とせず再生成可能。
`species_adapted_fixed.py` は評価時の固定入力グラフを保全する。
追加教師の元アセットからの再構築は第9節のアトラス生成とクリップ
抽出の後、別の作業コピーで実行する:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python species_common.py --fit --atlas vision_atlas
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python species_adapted.py --fit --atlas vision_atlas
python species_adapted_fixed.py
python species_evaluate.py
python species_evaluate.py --adapted --fixed
```

実験CLI（本番AT入力には使用しない）:

```sh
python run_rta_mixed.py --rom game.nds --video DQ9RTA_merged.mkv \\
  --start 55 --duration 4 --enc-snapshot enc_species_v1.0.1.txt \\
  --debug-unknown --out mixed.jsonl
```

既定の実験識別器はadapted。`--classifier prototype` は第一案の再現。
adaptedでは `--bank /path/to/extra.npz` を繰り返して追加教師を投入できる。
raw bankの復元は第4節。`roi_unknown`、`provisional_detections` はAT証拠ではない。
実験の`detections`/`new_observations`も誤確定・ID分断を含み得る。
旧版の`baseline.py`、`replay_ocr.py`、`verify_roi.py`、`encoder.onnx`、
当初の重みビルダーの復元経路は変更していない。

## 11. 背景残差による種検証（2026-12-12）

`PIXEL_BRIEF_RESULTS.md` は検証結果と棄却理由。既定CLIは変更しない。
旧27モデルの再構築は前節までの手順。新規28番目のモデルは
保存済み `vision_rom_weights.npz` と `pixel_evidence.py` だけから
生成する（ROM、動画、追加教師画像不要）。OpenCVの版は第1節に従う。

```sh
python pixel_evidence.py
sha256sum -c PIXEL_MODEL_SHA256SUMS
python -m unittest -v test_pixel_evidence
```

既定経路と画素照合を並行実行するオフラインの検証:

```sh
python pixel_evaluate.py --rom game.nds --video DQ9RTA_merged.mkv --audit --out pixel_audit_replay.jsonl
python pixel_evaluate.py --rom game.nds --video DQ9RTA_merged.mkv --start 247.6 --duration 4 --out pixel_review_replay.jsonl
```

ROM・動画の復元は第4・5節。`detections` は既定経路の結果。
`pixel_candidates` と `pixel_groups` は診断のみ。
`pixel_new_observations` は空のまま。追加確定は検証できていない。
部分アフィン版は `pixel_evidence_initial.py` を別作業コピーで
`pixel_evidence.py` として配置すれば再現できる。
出力のモデルハッシュは両版共通（変更はホスト側の背景推定と支持判定）。
従来のビルダー、ソース、モデル、教師バンク、依存ファイルは維持する。