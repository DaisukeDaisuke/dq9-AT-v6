# 20 主人公位置履歴からのseed非依存Y DAG PoC

> **Astra旧資料｜現行の指示・優先順位ではない。** seed非依存のY列が作れても、現在ATが決まるとは限らない。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

目的は映像とJPN ROMからYを再構築し、観測で枝を拘束すること。総当たりを先に計算して圧縮する方式ではない。旧3zipの ddddfff.txt 225–267、ffffsaaa.txt 595 の消費構造を出発点とする。現行field近似の記号的実行を使うため、ROMの全規則を再現したとは扱わない。

## 再現・入力の分離

validation/capture_position_images.py は v9 の step、screenshot、quit だけで画像を生成し、step応答のATカウンターを別のauditディレクトリに置く。画像推定とグラフ構築はこのauditを参照しない。既存 validation/prepare_oracle_paths.py で ROM と画像から経路を生成する。active、phase、tod、height、lagは確定値でなく経路仮説。

```sh
python validation/capture_position_images.py EXE ROM story.dsm story-98800.dst REPLAY --frames 1553 --allow-crc-mismatch
python validation/prepare_oracle_paths.py ROM REPLAY/screenshots PATHS --count 1553
g++ -std=c++20 -O2 src/position_y_dag.cpp -o /tmp/position_y_dag
/tmp/position_y_dag PATHS/rom PATHS/p000003.tsv GRAPH 48 0 1 0 - 0 5000 structural 100000
python compact_y_dag.py compile GRAPH GRAPH.json
python compact_y_dag.py slide GRAPH.json --seed 194290 --lo 0 --hi 5000
```

seedを指定しないstructural構築は乱数列を生成せず終了する。別の出力prefixでseedを指定すると構築後に具体実行による検算を行う。seedが必要なlazyは別方式。検算は本番の入力ではない。固定消費を消さず、種を式のまま保持できるときは遅延評価する。frame,Yの表示頂点の共有と、後続の条件が異なる文脈の同一視は別。

## 実行記録

98800Fからの1553F（次の暗転直前）について、同一経路仮説で構造447123頂点・880128辺、合流318959回、最大同時状態21000。seedなしの構築5.41401秒。seed194290と987654321の構造ファイルはseedなしとバイト一致。SHA256先頭16桁はvertices c867b64877a4224d、edges 5995bf1196b9f916、classes 41a092690f02dd42。それぞれ1553×5001=7766553件のYが現行具体実行と一致。compact版は14824 Y頂点、375629文脈、808634辺。別Python実装のスライドも全1553FのY分布・増分を検算。短区間360Fの初期版は51頂点・50辺。全区間の真Z=2332ではモデル終端Y426、v9実測374（48F起点）。最初のY差は166F、unsupportedは286F。これらはグラフ構築の成立とモデルの誤りを区別するための記録。安全な棄却やAT一意特定は未達。

## 暗転と候補の引継ぎ（12–14章の継承）

14ラグ区間中12区間がReadBlocksFromCartridgeと時間的に重複し、13区間が暗転またはフェード中。通常フィールドでの743更新中742回は2tick/33ms。これはv9の特定区間の実測であり、一般の実機や重いマップの保証ではない。

暗転の詳細なロード時間・乱数消費時刻を追跡することを要求しない。現在ATの候補集合を維持し、暗転・ロードでの未観測消費を新しい開始ATへ吸収する。同じseed epochで、退出時の候補Aと未観測消費差kの合法な組から次のZ'=A+kを作り、新区間ではY'=0から再基準化する。kが未知の場合はその不確定な関係を保持し、根拠なしにk=0や7を固定しない。探索範囲で切る場合は範囲外の未解決を区別する。以前の候補を無条件に0..5000へ戻すという合意ではない。

新規フィールド初期化が成立する枝ではROM由来の初期状態を作る。同一field lifetimeを維持した暗転・イベントなら占有・個体・時計を保持し、未観測期間の遷移の可能性を残す。画面だけで区別できないなら両仮説を残す。mapRaw、内部キュー、カセット関数トレースは本番判定に使用しない。seed再設定が起きるなら同じ加法式で接続しない。

今回のPoCは単一field epochの画像経路を扱い、相対1554F以後の暗転を展開しない。暗転前後の候補集合の自動引継ぎ、次マップのROM規則、観測からの共同占有逆拘束との統合は未実装。実行したグラフ構築を、これらの完成とは区別する。