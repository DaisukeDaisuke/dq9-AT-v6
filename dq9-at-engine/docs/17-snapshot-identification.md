# 17 実ゲームの識別力と近似モデルの識別力を分離する

> **Astra旧資料｜現行の指示・優先順位ではない。** 途中状態を揃えた33候補の実測と5,001候補のモデル比較は、動画だけでのAT特定試験ではない。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

根拠: DQ9-AT-engine-brief.md、元 dq9-at (3).zip の ffffsaaa.txt 253–321・323以降、ddddfff.txt 428–454、ggggg.txt 546–589、JPN v4 func_02078e60 / func_02076df4 / func_02076ccc / func_ov017_021a1ad0 / func_02076fdc / func_020771fc。旧78000 DSTの数値は現在の実証に使わない。旧移動16/17一致は要求時刻を校正した局所実験であり、要求時刻の自力予測ではない。

## 独立の実ゲーム反実仮想

正しい story-98800.dst、seed 194290、v9の元バイナリを使用。CRC mismatch許容、全描画。312F進めて99112Fの途中DSTを保存。生成時計924ms、既存slot0/1は種57/56、占有index54/4。開始AT真値2376。v9 at-shiftにより同一DSTのATのみを変更し、2360..2392の33候補を348F再生。LCGのstateと各候補のZ+自力消費Yの一致およびAT reset不変を検査。候補照合は全slotの種multiset、種+2単位XZ量子化multiset、種+実測XYZ multisetで行う。未来AT/Yは照合に使わない。主人公/同行者の記録座標・方向・flags、loopとゲーム時間を比較して、同一外生経路と異なる経路を区別。

| 絶対F | 同一外生経路数 | 種のみ現在AT | 粗XZ込み現在AT |
|---|---:|---|---|
| 99112 | 33 | 2360..2392 | 同左 |
| 99172 | 33 | 2379,2380,2381 | 2379,2380 |
| 99232 | 33 | 2381,2382 | 同左 |
| 99298 | 33 | 2408 | 2408 |
| 99352 | 33 | 2408 | 2408 |
| 99460 | 23 | 2412 | 2412 |

最初の一意時刻は99298F（186F後）。真Y=32。240Fまでは全33候補の測定した外生経路が同一。348Fで10候補は異なる経路となるので固定経路試験から区別する。これは限定範囲かつ画面外も含む完全観測での実ゲームの証明であり、全5001候補・映像のみ・任意mapに外挿しない。33範囲は真値近傍の診断である。全slotのmultiset比較は継続IDを要求しない。全状態の同一性を証明したわけでもない。

## 共通モデルの変更と独立比較

Actorに出生node、slot、初期個体ID、前状態、mode、monster flags、targetを追加し、状態キーに反映。負の初期IDは初期個体であり出生時刻を捏造しない。新出生は空きslotを利用。advanceのsnapshot_originでは先頭観測を進めず、明示的なmove/spawn時間と初期時計を使用する。slot順に更新→その個体の消滅を行う。通常待機で4000ms超の既知局所経路は move_target の候補選別と Random::draw を使用し、候補1でも消費1。初回旗・候補0は消費なし。状態enter失敗・nodeID/index・以前の行動4/5/6・検知・壁衝突・terrain・特殊ゾーン・全状態ディスパッチは完全再現していない。state2到達後はunsupportedを付けて凍結する診断モデル。特に func_020332ac / 02033710 / 0203348c / 020771fc による物理移動は未統合。誤ったモデルの棄却を真の棄却として使わない。

HistoryEvidenceの @complete frame count は明示的な全slot観測の場合だけ使用。R_ は同一個体を複数時刻で同じ起源に対応させ、別R_に同一起源を使わない。初期個体にも対応。G_ の重み付き個体対応は別のソフト順位で、各frameで一個体を複数の群に使い回さない。未対応群は許す。従来の最大重み1件の加算はG_なしの互換入力のみ。認識の確率やハード棄却とは扱わない。マイクロスライドは逆方向の個体対応・乱数条件照合を維持し、単独個体の凍結近似を移動後の必要条件として使わない。空入口からの出生幾何は広い必要候補に留め、共同占有は共通状態に依存する。直接逆遷移の完全実装ではないため索引の増加/探索上限を明示する。

同じ99112Fから240Fの新規v9記録を使用。初期個体、player node、実測主人公/同行者軌跡、時間を与え、昼夜は0/1の2仮説（実測で確定していない）。移動と生成の観測フレーム位相は当該記録のloop/pendingから対応する診断仮説。完全な任意時刻のRAM復元ではない。Z=0..5000を独立に試し、未来敵は観測照合のみ。真Zのwatchは事後診断用で候補判定に使わない。

| 観測 | 昼夜0 | 昼夜1 | 合同候補 |
|---|---:|---:|---:|
| 全slot種・継続ID | 42 | 8 | 46 distinct (Z,Y,A) |
| 上記+半径2の粗XZ | 0 | 0 | 0 |

種だけの場合、全46モデル適合候補のY=32、昼夜1に(2376,32,2408)が残る。具体実行と記号逆照合は各条件で全(Z,Y)集合一致。真ZのYは240Fの全観測フレームで一致するが、粗座標照合では99350Fのslot0種57が最初の粗XZ不一致。v9は99299Fにstate2へ入り移動し、モデルはstate2の位置を凍結していた。これはAT一意化の成功ではない。真のY生存と候補削減は部分的前進。モデル全候補にunsupportedの余地があり、46は安全な候補上限/下限ではない。旧16章の数値と混同しない。

## 再現

巨大証拠は外部ディレクトリに再生成。元v9、正しいDST/meta、ROM、story.dsmを用意する。以下の出力は本番入力に接続しない。

```sh
python validation/guest_identification.py /path/dq9-movie game.nds story.dsm story-98800.dst /tmp/guest-id --seed 194290 --lo 2360 --hi 2392 --jobs 6 --allow-crc-mismatch
python -c 'from pathlib import Path; from run import resources; resources("game.nds",Path("/tmp/rom-res"))'
g++ -std=c++20 -O2 validation/snapshot_model.cpp -o /tmp/snapshot_model
python validation/prepare_snapshot.py /tmp/guest-id/truth.json /tmp/snap1 --end 240 --tod 1 --species-only
/tmp/snapshot_model /tmp/rom-res /tmp/snap1/snapshot.tsv /tmp/snap1/trace.tsv /tmp/snap1/tracks.tsv 194290 0 5000 /tmp/snap1/out 250000 2376
bash tests/run.sh
```

同じ出力先に --species-only なしで粗XZ比較、--tod 0で別仮説。guest-idのtruth.jsonは実測・評価資料、snapshot/trace/tracksへ分離後に使用する。snapshot_modelは本番メインから独立し、同じadvanceとIndexを使用する。今後の判定基準は真の候補の生存、現在ATの識別力、モデルと実ゲームの初回差異であり、DAGを作ること自体ではない。