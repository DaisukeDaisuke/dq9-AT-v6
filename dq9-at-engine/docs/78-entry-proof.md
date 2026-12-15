# 78　地図進入の消費を下限と直前の親に接続する

## 道中の下限：同じロードは一度だけ

`route_floor.py --atlas-loads` は[76章の表](76-lr-load-bounds.md)とROMのSHA-1を照合し、台帳で `load` または `load_on_entry:true` と明示した通常読込だけに `min(Atlas.load(zone).draws)` を入れる。容器・NPC・表示の合計なので従来の容器のみの `--loads` と排他。個数・進行不明のまま、表示は0も含め、NPC本体と初期位相は[共有条件](73-shared-placement.md)で足す。戦闘復帰や同じ区間の次の観測で再加算せず、未対応の地図に通常読込が指定されたら止める。

[台帳例](../examples/route-evidence.json)の10回は D01M02、D01M04 各1、C01 3回各20、D03M01 2回各14、D03M03 16、D03M05 3、M03 28。計137を該当区間の出生制約の**前**に入れる。`rows.episode_load` が同じ区間の複数観測に表示されても、観測ごとに積み上げない。

|同じ台帳と起点|消費数だけ|種族順不同の下限|起点0…3000全体の最小増分|
|---|---:|---:|---:|
|ロードを加算しない|104|180|131|
|容器のみ|149|218|169|
|通常初期化|241|295|266|

`180+137` ではない。必要な抽選が現れるまでの空きに既知の消費が入るため。通常初期化の成功・記載した入場・目撃・同一乱数起点が前提で、実走の無条件の証明ではない。シナリオに渡すのは下限295と出典。2万幅の上端は引き続き診断用。ロードを仮定しない既定のレポートは変更前とバイト一致。

```sh
# dq9-at-engine/ から。OUT は作業用ディレクトリ
ROM=../../tool/baserom_dqix_jpn.nds
python3 -B route_floor.py "$ROM" examples/route-evidence.json --atlas-loads \
  --entry-width 20000 --pickup-timer examples/pickup-timer.json --scenario-out "$OUT/floor.json"
python3 -B -m unittest tests.test_route_floor tests.test_map_load
```
