# DQ9 録画用エンカウント・マップルーター
勾配更新0回。ゲーム映像のみで推論し、起動時にJP ROMからフォント、BMMP/OBG、COL2、maplist9、encfldを抽出。手書き時間ラベルは監査専用。
## 実行
Python 3、numpy、opencv-python、Node.js、FFmpeg が必要。
```
python enc_route.py --rom game.nds --maps dq9_map_list_jpn.csv --enc-json enc.json --video DQ9RTA_merged.mkv --fps 2 --duration 1262 --ranges ranges.txt --out result
```
enc.jsonを別途GitHubから取得するか、同梱の `--enc-snapshot enc_species_v1.0.1.txt` を代わりに指定する。snapshotは通常出現種の集合だけを保存し、GitHub取得時の223集合と完全一致（正規化FNV32=1213504624）。確率の完全一致を検証したものではない。重みはROMから抽出する。
結合例: `cat DQ9RTA_merged.tar.001 DQ9RTA_merged.tar.002 > DQ9RTA_merged.tar`、tarの中のmkvを展開。ROMは自分のものを使用。
## 出力
- `table_ids`/`table_hex`: 認識したゾーンに属する通常出現テーブルの候補。`species_ids` はその和集合（ONNX候補）。
- `player_ground_table_ids`: ミニマップのマーカーとCOL2を照合した足元の候補。スポーン位置そのものではないので種候補からは除外しない。
- `state`: unknown, tentative, settlement, no-normal-field-table, mixed-zone, single-table, multiple-tables, unapproved-or-conflict。`settlement`はマップ種別かつROMに通常テーブルなし、カズチャ村のような敵の出る村は除外。通常表なし≠すべて安全。
- `ready`: OCR確認、映像状態、承認テーブルの存在を満たす。混合ゾーンでも通常候補は提供するが空ゾーンも明示。
- `reset`: マップ/ゾーン/候補変更、画面消失で追跡状態をリセットする。
- `selector_evidence`: 時間帯は未観測、地形は足元から別途推定。昼夜の確定はしていない。`time_zero` はv4のGetTimeOfDay()==0を指す。明示的に渡した既知値は絞り込みに使用できる。
- `audit.json`: 人手ラベルは16進数。逆順7:48~7:46は無効、区間重複は独立集計。区間ラベルの一致は正答率ではない。
## 前回のONNXデバッグキットへの接続
`integration/`の2ファイルを前回キットの同名ファイルに置き換え、`enc_route.py`を同じディレクトリへ。従来の教師バンク/ONNX/依存ディレクトリを維持し、run_rta.pyに `--maps` と `--enc-json` または `--enc-snapshot` を追加指定する。ROM由来の種候補を渡し、ゾーン/テーブル変更で状態をリセットする。構文検査済みだが今回の全区間でONNX再推論はしていない。前回の教師不足は解消していない。
## 検証
`python -m unittest -v test_router` 4件成功。`results/`は映像冒頭21:02、2fps、2524サンプルの実行結果。昼夜未確定のフォールバック修正は保存済み地形観測から再計算、変更0件。45分44秒の全編検証ではない。手書きの有効範囲が対象。正解ラベルなしの全フレーム精度、村検出の再現率は測定していない。OCR信頼度・地形誤差・同名別ゾーン・メニュー判定に未解決の曖昧さがある。ROM、動画、ROM抽出画像は同梱しない。
## 一次根拠
JP ROM encfld.bin / maplist9.bin / minimap.gp2 / 各AMD J COL2。v4デコンパイル func_02073ec4（時間・地形フィルタとfallback）、func_020995f8 / GetBattleZoneId_0204bd7c / func_02099a68（地形→戦闘ゾーン）。提供マップCSV、GitHub enc.json 1.0.1。
