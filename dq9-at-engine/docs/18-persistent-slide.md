# 18 保存型マイクロスライドの接続・独立検証

> **Astra旧資料｜現行の指示・優先順位ではない。** 探索構造の保存と、実ゲームの正解履歴が残ることは別。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

目的はAT特定と正しいYの保持。添付 `18-implementation-contract.md` は採用すべき仕様であり、この章は実際に変更した部分と実測結果を区別する。旧3.zipの ddddfff 428–454、ggggg 573–581、ffffsaaa 270–321 を再読した。未知占有を自由に置くと移動の乱数拘束が失われる。一択でも消費し、slot途中の占有を扱う。従来の具体計算と逆照合の共通規則を維持する。

## 実装

`Index::retain_graph` は観測による局所枝刈りと非観測層のactor破棄を止める。`persistent_slide.cpp` はseed非依存で全層のノード・親辺・各抽選の相対番号/方法/結果クラス/サイト・固定消費・状態をTSVへ保存する。フレーム単位の辺で、slot内の中間ガードの全てまでは記録していない。根は明示的な仮想入口か検証専用snapshot。snapshot読込を `src/snapshot.hpp` に共通化。

`persistent_view.py` は保存した構造を読み、同一世界の状態と個体割当を文脈キーとして自然結合する。各Zの乱数クラスのマスクを交差し、観測付きの前向き到達と後ろ向き支持を計算する。ORの別支持を残し、Zだけで不適切に結合しない。観測追加・撤回は元の構造から再評価する（依存辺だけの更新ではない）。各観測版の入力、前向き/逆向きマスク、有効辺・文脈、モデル内の棄却理由、候補、未解決をSQLiteの一トランザクションに追加。G_ の重み付き部分単射は表示順の情報であり、棄却しない。

現在は完全な逆遷移生成器ではなく、記号的順方向索引を保存し、その上で観測の逆像を求める橋渡し。抽選で種を即時に分岐する既存規則、固定区間の層展開も維持。未展開の続きの復元・再開実行、時間領域からの仮想経路全展開、state 2の自由移動と観測位相、slot途中の詳細イベントは未実装。完全なsnapshotではないため一般の実機矛盾判定を保証しない。

`player/boundary.py` は初期暗転がない等の時、入口上限・不明な下限・継続/停止/進入仮説を返す。`paths`/`run.py` は仮想根の展開ができない場合 `UNRESOLVED_HISTORY` として終了し、空nodeを捏造しない。`latest_start_for_birth` は明示的な更新列から時計条件の必要上限を求める補助関数。現状は全出生候補の時刻領域への接続まではしていない。

## 新規検証（2026-12-12の作業）

v9バイナリ、JPN ROM、story.dsm、受入済みstory-98800.dst/metaから360Fを新規再生。CRC相違許容。画像とROMで `validation/prepare_oracle_paths.py` を実行。M01→F01、入口raw(-269516,819,-35061)、active48、phase0、tod1、lag3、seed194290、Z=0..5000。全構造は360層、46,746頂点、46,745辺（根含む）。先頭300Fだけに種57、XZ(-44,0)、半径2の正観測。312Fにも同じtrackを追加し、その後撤回。出生node、時刻、真AT/Yは推定に使わない。理想観測は内部座標を丸めた条件。

| 観測端 | 観測 | joint(Z,Y,A) | 有効辺 | 具体実行との差集合 |
|---|---|---:|---:|---:|
|300|なし|5001|1161|—|
|300|種57 一体|1215|435|0|
|312|同一個体の追加|1215|483|0|
|300|追加を撤回|1215|435|元の集合に復帰|

真の共同候補 (2332,44,2376) は生存。固定の一経路・一始動仮説でのモデル内結果。16章の660F/1500Fの真値脱落は未解決。

別の新規v9再生は99112Fを起点に240F、真のZ=2376のみの独立評価データを取得。`prepare_snapshot.py --end 240 --species-only --tod 0/1` を使用。各昼夜仮説の全構造は241層、45,627頂点、45,890辺、観測後の有効辺241。保存型、旧逆探索、具体全走査がそれぞれ42件・8件に一致し、和集合46件。真の共同候補(2376,32,2408)がtod1に残る。全候補を未対応の可能性ありとして別途保持（既存モデルのunsupported）。一意特定ではない。今回33候補のv9変異再生は繰り返していない。

局所合成テストは5001候補。観測なし→2456→2456→別個体矛盾0→種矛盾0→撤回2456→全撤回5001。各段階を具体実行と比較。同一個体/別個体、観測撤回、SQLite再読、部分archive、文脈予算切れ、保存範囲外、G_非棄却を検査。添付指示書の最小Python検算も実行し346→20、42/8/46を再現。

## 再現

```
python -m validation.capture /path/dq9-movie game.nds story.dsm story-98800.dst /tmp/capture --count 360 --allow-crc-mismatch
python validation/prepare_oracle_paths.py game.nds /tmp/capture/screenshots /tmp/paths --count 360
g++ -std=c++20 -O2 src/persistent_slide.cpp -o /tmp/persistent_slide
/tmp/persistent_slide /tmp/paths/rom /tmp/paths/p000003.tsv 48 0 1 /tmp/graph.tsv 250000
printf 'R_a 300 57 world_xz -44 0 2\n' > /tmp/track.tsv
python persistent_view.py /tmp/graph.tsv /tmp/track.tsv /tmp/view.sqlite --seed 194290 --lo 0 --hi 5000 --end 300
```

途中状態は `validation/guest_identification.py` を `--seed 194290 --lo 2376 --hi 2376 --frames 240 --allow-crc-mismatch` で実行し `prepare_snapshot.py` へ。`persistent_slide resources trace.tsv 0 0 TOD graph.tsv 250000 --validation-snapshot snapshot.tsv`。同じtracksと `snapshot_model.cpp` の具体/旧逆探索と比較する。実測内部データは検証限定であり本番の入口にしない。

## 次の課題

全構造の46,746頂点という値は、有効な435辺や指示書の局所24辺とは異なる。記号索引を保存できたことは、観測から必要な占有履歴だけを直接構築したことを意味しない。ROMのイベント単位での逆像、遅延種評価、時刻領域、休止・再開が必要。最優先の成功基準は真のAT/Yが残ることと現在ATの一意性であり、頂点数を減らすこと自体ではない。全フルバックアップから巨大なarchive/SQLite/証拠/ROM/ビルド生成物は除外する。