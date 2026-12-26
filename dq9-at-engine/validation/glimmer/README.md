# Glimmer 視覚部 2 / 4 / 8 / 10 / 15 層の再現

[80章：最初の10層](../../docs/80-glimmer-field-probe.md)・[81章：15層、伝達と座標の切り分け](../../docs/81-glimmer-trace.md)。ウィングスネークだけのオフライン検査。`live.py` の本番処理やAT候補は変更しない。動画の時刻・目視点は評価と識別器学習のため。部屋固定の診断も本番の地図認識ではない。

## 入力

- JPN ROM と [dataset.py](dataset.py) の `CLIPS` に対応する4録画。各ID（`_xFMGe-sMAA`、`D-uw5B9n3_8`、`Qi6UnPUTap8`、`SaCQBpX6PDA`）をファイル名に含む `.mp4` を1本ずつ同じディレクトリに置く。この試験の時刻は配信タイマーではなくファイル先頭基準。版や切り出し位置が違う映像では添付の行ラベルは使えない。
- ユーザーの手元の録画とROMだけを読み込む。動画・抽出画面・ROM・レンダリング結果・モデルの重みはGitに含めない。ネットワークが必要なのは依存の導入と `fetch.py`。後者は公開の固定リビジョンから `curl` のRangeで必要なテンソルを取得し、結合後のSHA-256も検査する。言語モデルは読み込まない。
- 計測環境：Python 3.12.16、torch 2.16.0+cpu、transformers 5.27.1、safetensors 0.8.0、numpy 2.5.5、opencv-python-headless 5.1.0.95、Pillow 13.0.0。以下はbash例。RTXでは対応するCUDA版PyTorchを別途用意し、`DEVICE=cuda` にする。推論は同じPythonのまま。CUDAでの数値一致・速度は未検査。

## 実行

`dq9-at-engine/` から開始し、スクリプトの外に作業ディレクトリを分ける。`ROM`、`VIDEOS` は絶対パスで設定する。依存導入例はCPU版。

```bash
set -eu
: "${ROM:?JPN ROM path}" "${VIDEOS:?MP4 directory}"
export OPENBLAS_NUM_THREADS=4
P="$PWD/validation/glimmer"
DEVICE=${DEVICE:-cpu}
mkdir -p work/glimmer
cd work/glimmer
uv venv --python 3.12
. .venv/bin/activate
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers==5.27.1 safetensors==0.8.0 numpy==2.5.5 opencv-python-headless==5.1.0.95 pillow==13.0.0
python "$P/fetch.py"
python "$P/cache.py" "$ROM" "$VIDEOS"
python "$P/run.py" --device "$DEVICE"
python "$P/score.py"
python "$P/extra.py"
python "$P/trace.py" --device "$DEVICE"
python "$P/control.py" --device "$DEVICE"
```

- `cache.py`：既存の `bank.py`、`live.py`、`monster_match.frames` を実行。ログとキャッシュのPTS、半秒格子でF06と読めた行番号を検査する。`v111` は広間対照。`v9` は59.94 fps。`data()` は時刻ずれを検出する補助であり、動画内容の一致までは保証しない。
- `run.py`：2枚一組を全画面で処理。既定では一度の15層実行で5段階の出力を保存する。10層までしか使わないなら `fetch.py`, `run.py`, `score.py`, `extra.py` の全てに `--depth 10` を付ける。`trace.py` と `control.py` は15層の実行が必要。デバイスを切り替えるときは別の作業ディレクトリを使う。
- `score.py`：線形識別器を層ごとに学習し、`features15/head*.npz`, `scores.npz`, `errors.csv` を保存。`extra.py` は別の40組と2体例を `extra.npz` に保存。`blue.py` の連結成分とは別に、青色のパッチ比率も `score.py` で計算する。
- `trace.py`：全パッチの並びと各ブロックの残差加算、標本457の再推論と保存スコアの一致を検査し、`trace457.png`（上から前、後、15層目のスコア。黄A、緑B）、`features15/residual.csv`、`interventions.csv` を生成。`control.py` は全開発標本で入力だけを変える対照 `control.csv`。
- 比較用の数値は [results/](results/) に収録。`errors.csv` は陽性だけ、`control.csv` は陰性を含み位置誤差は陽性だけ。`winner` は0始まり `18*row+col`。`residual.csv` の `A1` は1層目のAttention、`M1` はMLP、列A/Bは比較する2パッチ。層別に別々の識別器を使用し、出力は確率ではない。

## 第82章：追加学習なしの見本照合と追跡

[結果と限界](../../docs/82-frozen-retrieval.md)。上記 `fetch.py`、`cache.py`、`run.py` の既定15層までを実行すればよい。`score.py` の学習処理、`head*.npz`、ONNX は不要。局所ピーク・重心の関数のみ再利用。作業ディレクトリはそのまま。

```bash
python "$P/retrieve.py" --device "$DEVICE"
python "$P/compare_refs.py" --examples
python "$P/check_retrieval.py"
python "$P/flow.py"
```

`retrieve.py` は `route.npz` の合成見本と録画の各パッチ間の最大内積を6種別に計算。`compare_refs.py` は通常はROM見本と背景辞書のみ、`--examples` があると参考用に手指定の録画見本を使う条件も並べる。`check_retrieval.py` で初めて評価ラベルと比較する。`flow.py` は `rom_bg4` のみ使用し、順位が交代する場面を検査。`results/retrieval.csv` と `results/flow.csv` が比較用。`double_peaks` は5180秒の位置番号をスコア順に最大2個並べたもので、IDではない。

## 付随する調査・可視化

同じ作業ディレクトリで実行。比較パネルだけは Noto Sans JP の可変ウェイトフォントを `noto.ttf` として置く。`panels.py` の枠は初回確認した固定例、`show.py` は再計算した局所最大。`sheet.py` は目視用の時刻シークで、学習用のサンプリングには使わない。

```bash
python "$P/sheet.py" "$VIDEOS"/*D-uw5B9n3_8*.mp4 9055 0.5 8 4 --bottom
python "$P/probe.py" > probe.log
python "$P/blue.py" > blue.log
python "$P/panels.py"
python "$P/show.py" --layer 10
python "$P/show.py" --layer 15
```
