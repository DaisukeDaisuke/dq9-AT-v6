# 第40章の端の対照実験（旧条件を再構築する場合のみ）

`/tmp/dq9-edge.*/cuts.py`, `dq9-belief.*/{predict,trace,duo,prefix}.py`, `dq9-query.*/compare.py` を保存。現行推論から import しない。個人パスと消える中間JSONへの依存を外し、`--town-only --probe` の `passages`/`probe.residual` を直接読む。`predict` の集計はその場で出力し、pickleを保存・再読する工程は不要。図を組むだけのスクリプト・画像、巨大な途中状態は含めない。仮の視野や片の対応を手で与える対照であり、AT推論の入力には使わない。

`dq9-at-engine/` から実行。`ROM` はJPN、`DIR` はPRISM校正8ファイル、`VIDEOS` は元MP4のディレクトリ、`OUT` は外部作業用。`ENC_JSON` は1.0.1。`$OUT/$key-index.json` は [rebuild_route](../../rebuild_route.py) または [map_index](../../map_index.py) の地名索引。元録画と一致しない秒は使えない。

```bash
export ROM DIR VIDEOS OUT PYTHONPATH=.
A=$PWD/validation/prism/archive/edge
for key in SaCQ Qi6 xFM; do
  video=("$VIDEOS"/*"$key"*.mp4)
  run() { python -B -m validation.prism.auto_passage "$ROM" "$ENC_JSON" "$DIR" "$video" "$OUT/$key-$1.json" --index "$OUT/$key-index.json" --town-only "${@:2}"; }
  run probe --probe
  python -B "$A/cuts.py" "$key"
  run base --legacy
  run edge --dag-edge
  run history --dag-edge --edge-history
done
python -B "$A/predict.py" 10701 6817 5138 5856 6515 11769 11921 10828
python -B "$A/trace.py" 10701 6817 6515
python -B "$A/duo.py"
python -B "$A/prefix.py" 10701 6515
(cd "$OUT" && python -B "$A/compare.py" edge history)
```

`cuts` は旧位置条件で落ちた片のX/Z等を外す対照。`trace` と `duo` は全区間の〇による事後仮説、`prefix` は指定標本より先を隠す別の検算。`compare.py final trail` は当時の別実装の同値確認で `*-final.json` と `*-trail.json` も必要。通常比較には `edge history` でよい。現行の再構築は [第40章のマップ間接続](../../../../docs/40-route-chain.md) を参照。
