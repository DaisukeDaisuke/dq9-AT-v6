# 71　全地図のAT表とZoom（ルーラ）の着地

本体用は [data/map-entry-at.json](../data/map-entry-at.json)。**v5の観測値は入れていない。** `maps` はJPN `maplist9.bin` 命令103の非ゼロID全871件。ID=0のダミー139行は除外。`key` はROM短縮名。名前だけだと区別できない7401・7402を含め、外観7400から地下7403まで別エントリ。`first_shrine` は[70章](70-static-loads.md)の初訪問の条件と内訳を固定値の表と分離したもの。

|分類|件数|読み方|
|---|---:|---|
|固定|233|`fixed_draws` が整数。0もある。通常の初期化成分のみ|
|条件付き|291|`fixed_draws` はnull。`load_draws` は進行・フラグ・現在個数等を指定しない外側集合。`npc` と `markers` を使って絞る|
|戦闘用の地図|182|kind 4。戦闘をフィールド進入と同一視しない。`load_draws:null`|
|自動生成ダンジョン|165|kind 6。フロア・地図情報に依存する別経路。`load_draws:null`|

`load_draws` は乱数を消費する全処理の上限ではない。容器、NPC初期化、採取物表示の合計。暗転、転移元の最終更新、イベント、カメラ、戦闘等を含めない。v5で検算した地図は51種であり全地図の実測ではない。特殊な地図で通常のロードが実行されるかをこの表で判定しない。

```python
from map_load import Atlas
m = Atlas()  # ROM/DSTなしで利用可
print(m.load(7400).draws)  # [2]
print(m.load('D04M01', [4,3,1], False, flags={'65625':False,'65626':False}).draws)  # [1]
print(m.load(7402, [4,3,2], False, flags={'65626':False}).draws)  # [29]
print(m.zoom_load(3, uncollected=True).draws)  # ベクセリア→F05: 3..7
print(m.zoom_load(4, story=[7,2,1], night=False, spring=5, uncollected=True).draws)  # 14..17
```

- `containers` は非空rankの登録数。`npc` はROMの命令順をIDごとの在否に縮約。`rules` は上から順に適用し `present` で上書きする。`story` は完全一致、`span` は章×1000+段階×10+小段階の閉区間。[73章の更新](73-shared-placement.md)以後、進行・昼夜・フラグは同一ロード内で共有。未知のクエスト条件には適用と非適用を残す。1定義に本体1、`sprite:true` ならさらに1。宿（R01〜R04）では通常定義から除外される1〜63番を、来客状態が不明なので `guest:true` で0/1/2の外側集合にする。`02064d48,02098268,02064e88` 参照。R05の別名ごとの容器も別々に集計。
- `markers` は泉群0〜7順の `[初回充填済み・未採取なら最低,最大]`。未指定時の下端は0。特殊なR01M07は `izmitm.bin` の98,99に対し各8ビット以下。`mode` と進行条件は70章を参照。通常読込の成功を前提とする。
- `Script.cpp:93–186,242–253` は実引数のみ書き換え、戻り値で実行を中断しない。短い命令17は `0206d4e0:39` で何もしない。短い命令5では既存パラメータ領域を保持し、数値のToIntを適用。すべての短い行を一般の除去命令としない。
- `callers` はJPN v4 `config/jpn/arm9` のmainと全overlayの `arm_call` 再配置を列挙したもの。**0x02003c30へ直接79箇所、0x02031ea8へ12箇所**。LRはBL番地+4。前者でLR=0x02031eb4なら、後者を見て容器0x0207cfecとgroup・種族等を分離。`other` は未分類であり0消費ではない。間接呼出し全網羅の証明ではない。自動生成の例は `Grotto/Main/GenerateObjectPosition.cpp` → `ChooseTileFeaturePosition/Orientation`。

## Zoomとキメラのつばさを分ける

`zoom` 配下のキーは `looladata.bin` 命令103の行先ID（全18）。同一地図に複数の着地点があるので、`zone` と `xyz_q12` の両方で照合する。`landing_draws` は地図進入分、`uncollected_landing_draws` は未採取条件の進入分。経路全体は次の分解。

```text
操作処理 → ZoneEntry設定 → 旧地図の残り → 着地先ロード(stage 0..9入口) → 生成関数初呼出し
```

JPN `Overlay_2/func_ov002_02165b44.cpp:113–159`。どちらも `SetZoneEntry` のLRは0x021669ac。直前のアイテム0x5603処理（LR 0x021668ac）と `SpendMP`（0x021668f0）で識別する。**v5で実際の呪文は最後の2回。** 洞窟脱出の別経路（142229、LR 0x021ac368）は含めない。

|v5 DSM操作|方法|出発→行先ID/地図|旧地図の残り|着地初期化|操作処理入口→初生成呼出し|
|---:|---|---|---:|---:|---:|
|40416|つばさ|D03M01→2/F02|71|10|81|
|59013|つばさ|S01M01→2/F02|0|10|10|
|143301|つばさ|F06→3/F05|0|6|6|
|167394|つばさ|M03→2/F02|4|10|14|
|215546|Zoom|M05→4/F07|18|15|33|
|225509|Zoom|X02→4/F07|0|16|16|

6回とも操作処理入口→設定とstage 9入口→初生成呼出しは各0。旧地図の71はgroup 69・種族1・敵移動1。4と18は `02041634` と `02041224` が各2回と各9回。**同じZoom先の15と16はNPC初期化が両方2、表示が13と14。** 進行7.2.1・未採取・仮に泉群5ならF07着地は静的に14〜17。15固定でも16固定でもない。行先IDだけで出発側の消費を決めない。これらはv5の結果で、他走行の地図間総差の根拠にしない。

## 再現

```bash
# dq9-at-engine/ から。--check を外すとJSONを再生成
python -B -m validation.build_map_atlas ../../tool/baserom_dqix_jpn.nds ../../tool/dqix-decomp-decomp-matching/config/jpn/arm9 --check
python -B map_load.py - examples/shrine-loads.json
# 69章の現行ビルドと --replay が必要
python -B -m validation.v5_zoom ../../.dq9-at-private/v5/final
```
