# 69　v5の地図を動画の時刻に頼らず検出する

**v5のDSMとRTA動画は別走行。** 片方のフレーム、所要時間、AT、採取状態、進行、入力を他方に転記しない。v5内でロードのどの処理がATを使うか検証し、本体に渡すのは静的な規則のみ。

## 再現（dq9-at-engine から）

```bash
V9=../../tool/dq9-headless-v9-dst-movie/desmume
ROM=../../tool/baserom_dqix_jpn.nds
V5=../../v5-data/story_v5
OUT=../../.dq9-at-private/v5
mkdir -p "$OUT"
# 配布バイナリに実行ビットがない場合はコピーに付与
cp "$V9/movie-native/dq9-movie" "$OUT/dq9-movie"
chmod +x "$OUT/dq9-movie"
python3 -B -m validation.v5_zones "$OUT/dq9-movie" "$ROM" "$V5" "$OUT/census" --workers 2 > "$OUT/census.csv"
# v9を別ディレクトリにビルド。フックは記録のみ、ゲスト書き換えなし
python3 -B validation/build_zone_trace.py "$V9" "$OUT/probe"
python3 -B -m validation.v5_zones "$OUT/probe/movie-native/dq9-movie" "$ROM" "$V5" "$OUT/final" --workers 5 --replay > "$OUT/final.csv"
```

- 標準版は検証表の81地点（追加の106328を含む）を検査。これだけでは短い地図が落ちる。`--replay` は隣接DST間を `movie/v5.dsm` の入力で毎フレーム観測。CRC例外・seed指定なし、描画省略あり、ピクセル評価ではない。各DSTのSHA-256、始端・終端のAT/BT状態、区間消費、リセット、部分書込みとフレーム連続性を検査。全RAM一致の検査ではない。108000以降は配布カウンタの起点が異なるため、`verification.jsonl` の `*DrawsFromV5Start` に区間差を足す。検証表以外の `story-260000.dst` を混ぜない。
- JPN `GameState` 0x020f33d8 + 0x3f8 の `ZoneEntry` 先頭u16。`GetZoneEntry_0200fd0c` のJPN番地0x0200fb68は `add r0,r0,#0x3f8; bx lr`。ROM `data/map/maplist9.bin` の命令103で名称・キーに変換。標準v9の `actors.mapRaw` は別の値（例：DSM 90000は2305だがZoneEntryは20005）。**行先が切り替わった時点であり、ロード完了でも操作解禁でもない。** 戦闘復帰など同一IDの再読込は変化一覧には出ない。
- `samples.jsonl` はフレーム境界、`rng.jsonl`・`calls.jsonl` は実行中のフック。`rand` のLRが0x02031eb4ならラッパーの `stmdb sp!,{r3,r4,r5,lr}` に従いSP+12の呼出元を読む。初版ではmain RAMだけ見て失敗した。DTCMも必要。オーバーレイは番地単独でなく呼出元も照合する。

## 検出結果

0〜235210で52種類、先頭を含む108区間。初回はD03M06、終端はT01M08。抜粋：

|DSM|通算|行先|v5開始からのAT消費（ロード前の境界）|
|---:|---:|---|---:|
|89801|349802|F05|11073|
|90911|350912|F06|11130|
|92292|352293|D04|11166|
|92528|352529|D04M01|11168|
|93329|353330|D04M02|11169|
|142230|402231|F06|32593|

3000F間隔だとF06もD04も抜ける。D04M02では `actors` の種3・表30を13個の異なるinstanceで確認（最初98986）。これは内部スロットの検査で、映像上の認識、最速、他走行での出現を意味しない。
