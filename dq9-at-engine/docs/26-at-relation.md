# AT特定エンジンから観測と消費の関係を取り出す

> **Astra旧資料｜現行の指示・優先順位ではない。** 観測と消費の対応だけでは、現在ATの一意性は示せない。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

対象は DaisukeDaisuke/dq9-AT-v6 の 8c73469b。作業ディレクトリは dq9-at-engine。Python 3.12、C++20で検証。推論の入力は姿勢DAGと観測JSONで、画像処理とエミュレータの内部値は不要。

## 入口に戻してから乱数列を当てる

```bash
python at_relation.py compile out/graph tracks.json plan.json --optional
python at_relation.py slide plan.json first.json --seed 194290 --lo 0 --hi 5000
python at_relation.py slide plan.json no_last.json --seed 194290 --ignore 4
python at_relation.py slide plan.json require_pair.json --seed 194290 --require 3 --require 4 --separate 3 4
python at_witness.py out/graph first.json witness.json --seed 194290 --path 3 --z 2332
python at_probe.py out/graph first.json tests.json
```

各出力には新規ファイル名を指定する。最後の3例は5軌跡の検証例用。path と Z は slide 出力の top_support 内の origins から選ぶ。既存の reverse-pose / rank-pose は引き続き使える。

入力例。最外配列の添字が0始まりの軌跡ID。各内側配列が一個体で、各要素はこのエポックの1始まりの相対フレーム。

```json
[
  [{"frame":720,"species":56,"side":1},{"frame":819,"species":56,"dx":[-9,-1]}],
  [{"frame":819,"species":[1,56],"dx":[1,9],"dz":[-6,1]}]
]
```

- species は種IDまたは候補集合。各観測を同じ出生の同じrawと交差する。途中で種を替える説明はできない。
- dx と dz は敵から主人公を引いたワールド座標の閉区間。Q12整数を4096で割った単位。画像画素やカメラ座標を直接入れない。side はワールドXの符号。node は観測時に保持しているindexで、出生indexとは限らない。欠測は行を入れない。
- 同一フレームの対応は単射。離れた断片間は既定で同一出生を許す。別個体性が分かる場合だけ --separate I J を指定する。未採用の軌跡には適用されない。
- --optional は軌跡単位の採否を両方残す。既定は全件必須。--require I と --ignore I は何度でも指定できる。--ignore は任意観測としてコンパイルしたときのみ有効。先頭を含む任意の断片を無視できる。--explain は観測された出生の間の抽選を残す。全フレームは at_witness.py で再構成する。
- 途中状態の診断DAGや不完全なグラフは受け付けない。予算を超えた場合は UNRESOLVED_LIMIT を返し、候補ゼロに変換しない。計算量は分岐・対応の重なりに依存する。長い窓や多数の任意軌跡で増える。

旧来のseedなしの集計は消費辺を越えた時点で許容rawを忘れていた。今回は、同一kの再読と観測を交差してから、制約を (k, 許容集合ID, 後続ポインタ) として共有する。全域を許すkは省略しても終端Yに含める。負のポインタは終端頂点。パス、抽選、出生対応、終端を異なる履歴間で交換しない。

slide は S0=seed からアフィン変換の二乗で lo に進む。乱数の各許容集合についてテープ全体を一度だけ判定し、kビットずらして後続の支持と交差する。計画ファイルだけで別seed、別Z範囲を再評価できる。Z_mask_hex のビット i は lo+i。path_mask のビット p はmanifestの0始まりの行p。births の各要素は [種抽選k, 出生相対F, 出生index] または未採用を示す空配列。終端ATはそのケースの Z+Y。Zの和集合とYの和集合から直積を作らない。

## 結果の読み方

current_AT は観測の採否を含む全支持。tiers は各ATを一つの共同履歴で達成できた最大一致軌跡数別に一度だけ集計する。top_support は最上位層で同一(path,Z)の複数割当を一件にした支持数。support_leaders はその最大値の同率全件。経路のサンプリングやZ窓に依存し、確率ではない。首位が一つでも outcome は AMBIGUOUS になり得る。MODEL_SINGLETON は有限モデル内の支持が一件。NO_MODEL_SUPPORT はモデルに解がない状態。どちらも実機の証明にはならない。unsupported_A は未対応処理を通った履歴が存在するAT。certified は常に false。

at_probe.py は少数の生存履歴を再走査し、あるフレームでの保持nodeと種の陽性条件がどの履歴を残すかを出す。同じ支持集合は最初の一例にまとめる。複数条件の併用は history_mask 同士を交差してからATを射影する。画面に映る保証はなく、非検出を否定条件にしない。histories の行順は [path,Z,A,terminal]。出力は可視性を仮定しない感度分析に限る。

## 暗転

```bash
python at_chain.py before.json after.json joined.json --assume-reentry --dmin 0 --dmax 12
```

両方とも同じseedで解いた結果。LCGリセットがなく新規進入と判断できる時だけ Z次=A前+D とする。0〜12は引数例で、固定消費を仮定していない。predecessors に前ケース番号と対応範囲を残す。D上限が不明、または次の探索窓からはみ出す場合は UNRESOLVED_WINDOW。単なる暗転では UNRESOLVED_CONTINUATION と前履歴を返す。同一フィールドの再開には個体・占有・時計を保持した連続DAGが必要。自動リセットしない。

## C++側の条件

```bash
g++ -std=c++20 -O3 src/pose_region.cpp -o pose_region
./pose_region out/rom out/paths/manifest.tsv out/graph 100000
./pose_region f02/rom f02/paths/manifest.tsv f02/strong 100000 --strong-for 35
python tests/reverse_query.py --rank
g++ -std=c++20 -O2 -Isrc tests/field_reactions.cpp -o reactions
./reactions
```

通常manifestはF01またはF02の単一フィールドで1〜64経路。1行は引用符付き姿勢TSVパス、active、phase、tod。例では種35のみ強者側の反応を選ぶ。v4の02078998では主人公側攻撃＋守備と敵側の3倍の比較、強制値±99に依存。未指定の種は従来の弱者仮説。強弱が未知なら別々のグラフを保存して両方を残す。状態10の反応で弱側2または強側3だけが rand()%2 を追加消費する。遅延種も同じ述語で分ける。020790acの17b、02076df4の移動モード、02079040から02028638の復帰先選択を反映した。状態3のフェード、壁衝突、近接解除、地形、味方、強さの自動判定は完全には扱わない。実験用 FREE_CHASE は既定無効を維持。

## 再検証

```bash
g++ -O3 -std=c++20 -Isrc validation/all_y.cpp -o all_y
./all_y out/rom out/paths/manifest.tsv 194290 5000 y.bin
python -c "from rank_pose import rank; print(rank('out/graph',None,194290,5000,'y.bin')['concrete_comparison'])"
g++ -O3 -std=c++20 -Isrc validation/track_reference.cpp -o track_reference
python validation/verify_tracks.py ./track_reference out 194290 first.json
python validation/audit_origins.py EXE ROM DSM DST runs.jsonl slime-required.json moomon-required.json
python validation/audit_y.py y.bin runs.jsonl timing.json
```

all_y の対象はF01/F02。強者仮説は最後に同じ種IDのCSVを追加する。verify_tracks はF01の種単独とdxで構成した任意観測の検算用。audit_origins はstory-98800.dst用の診断であり、基準の初期化差7を利用する。DSMのCRC差を明示許容する。audit_y は98881〜99620Fを比較する。いずれも本番の入力経路には接続しない。
