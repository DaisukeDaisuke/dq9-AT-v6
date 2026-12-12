# DQ9 認識モデル再構築キット

2026-12-11 時点の最新修正版。追加学習や別方式の教師への置換はしていない。
このZIPは**ソース・目視ラベル・計算済み重み・グラフ定義・復元手順**の最小構成であり、スタンドアロンの実行環境ではない。

ROM、プロジェクト添付のDSM/DST、エミュレータ、v4、生成済みONNX、教師NPZ、教師アトラス、背景画像、動画を同梱しない。
元の添付を削除せず、既存のプロジェクト資料から復元する。

## 1. 最短の重み復元（ROM・GPU・NumPy不要）

```sh
unzip dq9_full_reproducible.zip -d dq9-restored
cd dq9-restored
sha256sum -c SHA256SUMS
python3 generate_onnx.py --out generated
```

`fast_onnx/manifest.json` は元のモデル別のテンソル名・形状・型・ハッシュ、`*.graph` は生テンソルを抜いたprotobufグラフ、`tensors/` は重複排除した計算済みテンソルである。ジェネレータがテンソルを再挿入し、元のONNXとSHA-256が完全に一致することを確認する。単なるONNXファイルのコピーではない。生成対象を `--model mnt/data/dq9_roi_repair/repaired_fused.onnx` で限定できる。

最新実行モデルは `generated/mnt/data/dq9_roi_repair/repaired_fused.onnx`（キャッシュ教師特徴入力）および `repaired_raw_teacher.onnx`（教師画像入力）。教師エンコーダーは `generated/mnt/data/dq9_dynamic_teacher/encoder.onnx`。
旧モデルのうち、直接重み再計算に必要なベースだけも復元できる。最新推論には使用しない。

## 2. 依存環境とプロジェクト資料

元環境は Linux x86_64、Python 3.13.5、glibc 2.41。`environment.json` にバージョンを記録した。
NumPy/OpenCV/SciPy、PyTorch CPU、Numba 等は `requirements-rebuild.txt` を参照。PyTorch CPU版の取得先は https://download.pytorch.org/whl/cpu 。Node.js（元は22.16.0）、動画生成時のみFFmpegが必要。

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-rebuild.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

歴史的実験コードは ONNX Runtime 1.21 の C ABI (`libonnxruntime.so.1.21`) を利用する。OSのパッケージまたは https://github.com/microsoft/onnxruntime/releases/tag/v1.21.0 のLinux x64版をインストールし、ライブラリのディレクトリを `LD_LIBRARY_PATH` に追加する。必要なら同ディレクトリで `libonnxruntime.so.1.21` を実ファイル `libonnxruntime.so.1.21.0` へのシンボリックリンクにする。元の実行環境では `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.21.0` を使用した。ランタイムバイナリは本ZIPには入れていない。ONNX編集のためには別途 `pip install onnx` も可能。

プロジェクトの元添付（`--project-dir` で指定するディレクトリに用意）:

- `dq9_nds_4b219246.nds.gz.001`〜`.003`、または利用者が用意した同一JPN ROM
- `story.dsm`
- `story-checkpoint.tar.gz`（78000、98800のDSTと.meta）
- `story-checkpoints-125000-200000-v8.tar.gz`（195000等のDSTと.meta）
- `dq9-headless-v8-dst-movie.zip`、`dq9-headless-v9-dst-movie.zip`

`restore_project_inputs.py` は上記添付のSHA-256を検証し、パッケージ配下へ必要なファイルのみ配置する。元添付を変更しない。ROMが手元にある場合は `--rom /path/game.nds` を追加。ROM SHA-256は `b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d`。

`dq9-code-prebuilt_v4-sandbox.tar.gz` は描画・カメラ等の根拠資料。最新推論や既存教師の復元時にv4を再展開する必要はない。`node-dq9-tools_v2.zip` の必要なGP2読取コードは元実験ソースに含む。

`enc.json` は https://github.com/DaisukeDaisukeForks/dq9-AT-V3/blob/main/enc.json （v1.0.1、取得時のコンパクトUTF-8 JSON SHA-256 `d9548cb86385aa7b31b9735d0eeb042d470b9181873ae71de239762aba017c20`）。他マップで動的候補集合を作るときはこの原本を取得して利用する。今回の3マップの候補IDは元の `bank_inventory.json` と元実験コードに保持してあり、原本の再取得なしで再現できる。

## 3. ROM教師・背景・実画像を復元して推論を検証

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 restore_project_inputs.py --project-dir /path/to/project-files
python3 restore_teachers.py --rom project_inputs/game.nds --out rebuilt --verify
```

同じROMを別パスで指定した場合は `--rom` を両コマンドに適宜指定する。
`restore_teachers.py` は元のレンダラー、GP2展開、アニメーション、ライティングと合成処理を再利用する。元の背景抽出に必要な185時点だけをv8のstep-2で取得し、元の目視ラベルとseed482から背景128クリップを再生成する。v9の検証用画像は全フレーム描画を有効化し、必要な12枚だけ保存する。

全教師アトラスのNPZを元のハッシュと照合する（`atlas_inventory.json`）。3つの教師バンクを生成し `rebuilt/banks/` および `rebuilt/work/` 下の歴史的配置に複製する。既存の教師を別方式に置き換えない。

| バンク | 種数 | 有効クリップ数 |
|---|---:|---:|
| bank-wollo.npz | 6 | 1046 |
| bank-ruins.npz | 5 | 856 |
| bank-elafita.npz | 9 | 1557 |

`analyze.py` 60行目の保存先は `mnt/data/dq9_weight_diagnosis/bank-wollo.npz`・`bank-elafita.npz`。`evaluate_sizes.py` 65〜74行目は `mnt/data/dq9_dynamic_scale/bank-{wollo,ruins,elafita}.npz` を参照する。同名2組のSHA-256は一致していた。両方の配置を自動復元する。詳細は `bank_inventory.json`。

NPZの`x`はuint8 `[有効教師数,9,24,24]`、`valid`はbool `[候補種数,最大教師数]`、`ids`はint64の候補ID。xをvalidのTrue位置へ配置してfloat32/255に変換する。

`--verify` は再生成ONNXで4時点の実画像を推論し、raw/cachedの種類・矩形・候補スコアを照合する。結果は `rebuilt/verification.json`。別ディレクトリ展開試験の実測記録は `verification/` に保存した。初期状態からの回帰試験であり、全個体を正しく認識するという保証ではない。

## 4. 最新の重み計算を再実行する（任意）

高速復元と、新しい重み計算の実験は分ける。前者は正確に元の重みを取り戻す操作、後者は元の計算式・教師・目視ラベルを使って変更を研究する操作である。

```sh
python3 prepare_latest_fit.py --rom project_inputs/game.nds --teachers rebuilt
cd editable-fit/mnt/data/dq9_roi_repair
python3 scale_repair.py
python3 adapt_species.py
python3 verify_models.py
```

`prepare_latest_fit.py` は元の絶対パスを展開先に置換した独立した書込み可能なソースツリーを用意し、元の計算済みベースONNX、3バンク、ROM、元のラベルに対応するv9画面を配置する。元の `scale_labels.json` の433画像（現在と過去2時点）だけ取得するので、最新の重み再計算のために長時間の全映像をディスク保存する必要はない。

`scale_repair.py` は `local_cnn.py` / `repair.py` の局所畳み込み表現、探索サイズ別射影・RBF・位置回帰を直接算出。`adapt_species.py` は元の共通768次元エンコーダーに実画像側の線形補正を算出。`merge_adapter.py` はグラフを構築しraw/cachedモデルを出力する。元の固定閾値は存在0.625、教師類似度0.11544733494520187。

さらに初期実験から重みを数値再計算したい場合は、`restore_frames.py --list` で元のキャプチャ定義を参照し、`--rom ... --group dq9long --group dq9newclips --group dq9capclips` 等で元の画像を生成する（全フレームを保存するため大きな空き容量が必要）。`restore_paths.py --copy` が作成する `work-rebuild/` に教師復元先 `rebuilt/work/tmp/dq9clipatlas` と `dq9lightingatlas` をリンクし、`generate_onnx.py --out work-rebuild` で必要なベースモデルを配置する。元の計算順序・入力は各ディレクトリのREADMEとソースを参照する。

- 初期ROI: `dq9_two_onnx/build.py`, `build_v2.py`, `dq9_capacity/real_capacity.py`
- 種別射影: `dq9_lighting_nn/expanded.py` → `dq9_dynamic_teacher/build.py expanded_visible_lighting.onnx --out ...`
- 統合: `dq9_dynamic_scale/merge.py`、最新の上記 `scale_repair.py` / `adapt_species.py`

旧実験のREADMEには当時の絶対パスや生成済み結果へのリンクがある。今回のZIPはそれら過去の出力を全て復元する目的ではない。別環境での数値計算結果のビット一致はBLAS等に依存するため保証しない。正確な元重みには1節のジェネレータを使用する。最新の全数値フィットを今回新たに実行してはいない。

## 5. 重み・ネットワークを編集

```sh
M=generated/mnt/data/dq9_roi_repair/repaired_fused.onnx
python3 edit_tensor.py "$M"                         # テンソル一覧
python3 edit_tensor.py "$M" --tensor real_domain_adapter --extract adapter.npy
# NumPy等で adapter.npy を加工して adapter-new.npy として保存
python3 edit_tensor.py "$M" --tensor real_domain_adapter --replace adapter-new.npy --out edited.onnx
```

`edit_tensor.py` は同じ形状・型の初期化子を置き換え、元のモデルを変更しない。変更後のモデルには元のSHA-256一致を要求しない。ネットワーク構造を編集する場合は、元の `graph.py`、`merge_adapter.py`、`scale_repair.py` の演算グラフ生成コードを変更するか、標準の `onnx.load` / `onnx.checker.check_model` / `onnx.save` を使う。元の `fast_onnx/` を変更する必要はない。

## 6. 動画再作成

6分動画はこのZIPとは別ファイル。`mnt/data/dq9_98800_latest/replay.py` は98801〜120400の連続キャプチャを使い、最新モデルを10フレーム間隔で実行する。`restore_frames.py --rom ... --group dq9-98800-360s`、`generate_onnx.py --out work-rebuild`、3バンクを `work-rebuild/mnt/data/dq9_dynamic_scale/` に配置した後、`work-rebuild/mnt/data/dq9_98800_latest/replay.py` を実行する。6fps・2160動画フレーム、フレーム番号・ROI・種類・追跡番号付き。マップ区間は元の目視判定。場面ゲートなし。

## 7. 保全と限界

`FILE_MANIFEST.tsv`、`SHA256SUMS` に全収録ペイロードを記録する（マニフェスト自身の自己参照は除外）。元ファイルは削除しない。ソースと再計算不能な目視ラベル、確定済み重み、必要な設定・参照結果のみ保存。描画上の近似、見逃し、誤検知、追跡の問題は従来のままであり、復元パッケージ化は精度改善ではない。