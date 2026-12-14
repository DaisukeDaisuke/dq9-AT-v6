# DQ9 AT 統合エンジン / entry-rooted integration baseline 0.2

**作業前に必読：[再発禁止事項](../AGENTS.md)・[第36章 メタルスライム最速スポーンとAT下限](docs/36-metal-slime-window.md)・[第34章 直前区間のAT特定](docs/34-at-identification-first.md)。** 以下の「現行」「目的」も含め、過去の開発記録を最新の要求と取り違えないこと。

**第01〜33章はAstraの旧作業の検証用。** [索引](docs/00-index.md)から今回の問いに関係する箇所だけを参照する。旧コードの実測値を達成目標にしたり、再現・修復を優先したりしない。

### 第17章当時の識別試験と共通遷移の修正

v9の同一途中DSTでATだけを変えた33候補の実測と、5,001候補の途中状態モデル比較を分離した。生成・移動の完全再現はまだ成立しない。R_ は理想観測の共同履歴、G_ は各フレームの条件付き認識群として扱う。G_ があるときの現行スコアは個体の重複使用を許さない重み付き対応の合計（旧最高一件方式はG_なしの互換入力のみ）。認証はしない。

**目的はふういんのほこらでのメタルスライム最速スポーン。道中はAT下限の証明、直前区間は1分以内のAT特定が課題。** 10研究ZIPのうち再利用できるカーネルを一つの実行系に統合した開発基準版。現在のモデルは未完成であり、AT確定器として使用不可。`summary.json` は常に `certified:false`。

## 旧実装の参照先（作業順ではない）

* **AT接続後、出生ごとにYを調べる診断は[31章](docs/31-attempt-gap.md)**。成功後の最小標本差と、実測整合経路の辺を固定しても失敗だけで9通りのYが残る反例。
* [31章補足：出生間隔と失敗回数の同時成立](docs/31-interval-audit.md)。全経路での比較と固定経路の事後検査。
* [32章：個体識別とnode占有状態の分離](docs/32-node-occupancy.md)。seedなしで種族と位置を別々に伏せ、候補を減らす占有と近傍判定の根拠を切り分ける。
* [33章：マイクロスライドDAGの逆問題と4→5出生間の判定境界](docs/33-microslide-constraints.md)。静止した敵でも近傍判定が反転する条件と、試行時点の不確かさを整理する。
* **精密時計なし・未説明消費なしのROM試行版は[30章](docs/30-rom-attempts.md)**。`compile --rom-attempts 2 --heading-span 8 --node-policy hold` で進行方位、占有、fallbackと出生失敗の条件付きDAGを作る。`slide --max-y 80` で初めてseedを与える。v9の全消費増分を事後照合し、成功・失敗辺の有無と識別力を区別した。陽性のみではなおAT未特定。
* **映像からのマイクロスライドDAGの旧試作は[29章](docs/29-sampled-birth-events.md)**。`rta_node_input.py` → `rta_birth_relation.py compile`（seed・内部時計なし）→ `slide` → `witness`。観測個体の出生候補を位置DAGと結び、指定した `(Z,Y)` から主人公セル列と個体履歴を取り出す。精密時計の復元は入口条件にしない。v9の内部値は独立検証用。後述の `run.py` は別の比較経路。

* `docs/00-index.md`: 研究間の接続・各章・旧研究10件の処置。
* `docs/01-goal.md` ～ `docs/08-validation.md`: 過去合意の当時の評価、コードとの対応、反例・完成条件。
* `run.py`: ROMと連続画像から、主人公候補 → 共通field → 候補別Y → モンスター観測照合 → ATと軌跡の共同候補表。座標への自動フィードバックは接続しない。
* `src/field.cpp`: 唯一のフィールド規則。`src/frontier.cpp` の `advance` を `src/engine.cpp` が使用。旧 `inverse.cpp` / `rules.cpp` も同じfieldを参照する局所比較ツール。旧ツール内の校正条件は本番に使わない。
* `rom/`: 共通ROM資源。`player/`: ミニマップ画像アダプタ、画像非依存のQ12移動・座標推定、初期軌跡候補。`vision/`: モンスターのシルエット・相対色差・時系列。`validation/`: ヘッドレス取得・独立評価・廃止実験。`tests/`: 回帰・相関不変条件。
* **旧フィードバックの検証と失敗条件**: `docs/09-player-feedback.md`。未確定ATの得票による更新と、配置による過去位置の拘束を区別する。
* **第11章の境界条件・過去履歴拘束**: `docs/11-entry-history.md`。入口仮説とROM入口位置を必要とし、生成時計0から開始。空フィールドに根を持つ具体履歴の出生・観測個体の対応を過去方向に拘束する。非進入/未探索履歴を表現していないため認証・強制棄却はしない。09章の負のフィードバック切断は維持。
* **旧検証の撤回**: ユーザーが配布 `story-78000.dst` を不正と指摘したため、08・10章等の78000由来の数値は正しいstoryの検証根拠から除外。`validation/capture.py` は該当DSTのSHA256を拒否する。受理済みの98800Fを使用する。旧章のCLIは旧版の記録。
* **ラグ調査**: `docs/12-lag.md` と `validation/probe_lag.py`。正しい98800Fから1800Fを新規検証し、ROM読み込み・展開中の長い更新停止と3tick/50msの上限を確認。固定33ms/固定位相のfieldモデルの限界を明記。内部時計は検証専用で、メイン推論に未接続。
* **関数入口・復帰の直接計測と視覚確認**: `docs/13-card-trace.md`、`validation/cardtrace/`。v9のARM9命令実行フックを検証専用に再ビルドし、ReadBlocksFromCartridgeの全80入口・80復帰とラグ14区間の実画像を照合。前章のPCサンプリングより直接的な検証。推論への接続は行わない。

* **第14章のYの起点・映像境界・長区間の反例**: `docs/14-rebased-Y.md`。真の入口からのフィールド消費を対象に、先行ロード消費をZへ吸収する。旧起点の初期化7は診断専用。暗転・ミニマップの切替は入口候補にすぎず、内部mapRawを本番に使用しない。独立監査 `validation/scan_visual_boundaries.py` と `validation/audit_rebased_y.py`。本体の推論は未変更。
* **理想観測のAT識別能力とマイクロスライド**: `docs/15-oracle-identification.md` と旧試作 `docs/16-micro-slide.md`。`src/micro_slide.cpp` は観測から出生候補を逆算し、記号遷移索引を経由して過去の枝の乱数条件を一次元列に照合する独立ソルバー。順方向状態共有と混同しない。当時のfieldとの全共同候補集合を3区間で比較。正解AT/Yを失う長区間の反例も維持。実ゲームの完全な逆遷移ではなく、モデル内整合出力に限定する。16章の再現手順を参照。

* **実RTAの精密時計非依存PoC**: [28章](docs/28-rta-birth-relation.md)。録画からROM位置領域・出生逆拘束を作り、seedを後から重ねる。未説明消費を分離する実験経路であり、AT確定器ではない。

## 必要環境とデータ

Linux、Python 3.11以降、numpy/scipy/Pillow/OpenCV、Node.js、g++ C++20。`vision/requirements.txt` は元PoCの固定バージョン情報（厳密再現用）。今回の実行環境の版は `docs/08-validation.md` に記録。旧研究ZIP不要。別途必要なのはユーザー提供のJPN ROM、検証時のみv9ヘッドレス実行ファイル、story.dsmと正しいDST/meta。ROM・DSM・DST・既存抽出資源・教師画像・過去の正解・校正ログ・学習済み係数・スクリーンショット・ビルド済みバイナリは同梱しない。

```sh
python -m pip install numpy scipy Pillow opencv-python
# 新規画像取得。CRC不一致許容は検証用。実機との同期保証ではない。
python validation/capture.py /path/dq9-movie game.nds story.dsm story-98800.dst /tmp/new98800 --count 360 --allow-crc-mismatch
# 実行時に真値は読み込まない。seedは既知条件。heightはROM入口、activeは暗転解除区間のサンプル。14章の起点では先行ロード消費をZに吸収する。
OPENBLAS_NUM_THREADS=1 python run.py game.nds /tmp/new98800/screenshots /tmp/at-run \
  --seed 194290 --lo 0 --hi 5000 --clock 0 --height 819 \
  --active 48 54 65 --phase 0 1 --tod 0 1 --lag 3 --offset 0 --entry-draws 0 --stride 60 --proposals 3
# 事後比較、実画像に候補を重ねる、実装不変条件
python validation/audit_rebased_y.py /tmp/at-run/candidates.tsv /tmp/new98800/truth/positions.jsonl --origin 48 --end 360
python validation/preview.py /tmp/new98800/screenshots /tmp/at-run/observations.json /tmp/preview
bash tests/run.sh /tmp/at-run
```

画像は上下連結256×384 PPM、`1.ppm` から欠落なし。具体展開は暗転からの単一フィールド進入仮説、F01/F02/F63の静的資源に対応。入口仮説のない途中開始は `UNRESOLVED_HISTORY` と時刻領域を出す（欠測区間の具体展開はまだできない）。seed・ATの探索範囲・高さ・稼働開始時刻・進入初期化消費は明示的仮説。従来の入口展開は生成時計0。暗転が進入の証明ではないためunknown_history_unresolved=trueを返す。`--temporal` はアニメーション教師と相対色差/時系列特徴も生成する。学習済み分類器を持ち込まないため、その追加特徴自体は現段階で棄却や重みに使用しない。アニメーション教師による元のスコア差は反映する。

## 保存型マイクロスライド（18章）

既存の `advance` から観測非依存の親辺、個体状態、全抽選（固定消費を含む）を保存し、別プロセスで観測を追加・撤回する。従来の `run.py` は比較用として維持し、自動確定には接続しない。

```sh
g++ -std=c++20 -O2 src/persistent_slide.cpp -o /tmp/persistent_slide
/tmp/persistent_slide /tmp/at-run/rom /tmp/at-run/p000003.tsv 48 0 1 /tmp/graph.tsv 250000
python persistent_view.py /tmp/graph.tsv /tmp/at-run/tracks.tsv /tmp/view.sqlite \
  --seed 194290 --lo 0 --hi 5000 --end 300
```

同じarchiveを用いて改訂したtracksを再入力すればSQLiteに新しい観測版が追加される。`--end` は格納済み論理層番号（入口の相対Fと同一の連番）。値は経路manifestに合わせて選ぶ。観測範囲外・予算切れは未解決。archive自体は外部作業ディレクトリに置く。現在の方式は全層の記号的順方向索引を保持する橋渡し実装であり、直接の逆遷移生成、依存辺だけの再計算、未展開からの再開、state 2物理、未観測入口経路の網羅は未完成。詳しくは18章。

## 出力と再利用方法

`player.json`: 画像からの推定、mini量子化制約、時系列。`hypotheses.tsv` と `p*.tsv`: 選んだ経路・高さ・時計・位相の仮説。`observations.json`: 画面座標、種競合、特徴。`evidence.tsv`: ソルバー入力。`candidates.tsv`: path/Z/Y_model/A_model/乱数state/スコア/個体/時計の対応。`summary.json`: 同じ共同関係から投影した開始AT順位と経路順位。YやAはあくまでモデル値。初期個体空、未再現消費の余地がある。現在ATのモデル集合は真の可能集合の上界でも下界でもない。

1つのZを `engine` に指定し、最後にtrace出力パスを追加すれば各経路の毎フレームY・個体状態が出る。`engine resources hypotheses.tsv evidence.tsv seed lo hi candidates.tsv [trace.tsv] [--tracks tracks.tsv]`。経路manifestは `id 0 active_frame phase tod "trace-path" entry_hypothesis entry_draws`、経路行は `frame zone mapRaw yaw rawX rawY rawZ keys`。フレームは画像相対1始まり。`evidence.tsv` の行は `frame species weight [species|world_xz x z tolerance|distance3d distance tolerance]`。後二者は独立して確立された世界座標/相対距離証拠のみ。画像矩形をそのまま世界座標にしない。現行画像経路はspeciesのみ出す。G_ 群がある場合は個体の重複使用を許さない重み付き対応の合計、G_ がない互換入力では各フレームの最高一致値を使用する。いずれも確率・必要条件ではない。候補を削除しない。`tracks.tsv` は `id frame species [species|world_xz x z tolerance|distance3d distance tolerance]`、同一ID・時刻の複数種は選言。任意の末尾 `w=重み` を受理する（種のみの場合も `species` を明示）。`G_` は認識候補群で互いに独立な実個体とは仮定しない。`R_` は診断用の明示的な同一・別個体条件。候補表の `track_history` は対応する出生frame@Y@node、`history_summary.json` は候補群別のモデル内候補数。詳細は11章。

## 主人公位置の単体検証とATからのフィードバック

```sh
OPENBLAS_NUM_THREADS=1 python -m player.estimate game.nds /tmp/new98800/screenshots /tmp/player.json
python -m validation.known_input game.nds story.dsm /tmp/player.json 98800 /tmp/known.json
python -m validation.evaluate_player /tmp/player.json /tmp/new98800/truth/positions.jsonl /tmp/known.json /tmp/metric.json
```

負のフィードバックはメインループから切断した。`--feedback-rounds 0` のみ互換用に受理し、正の値はエラー。`--feedback-step` / `--feedback-budget` は廃止。通常実行は初期軌跡とZの共同候補を計算するだけで、ATスコアにより軌跡を追加・変更・除外しない。`feedback.json` / `feedback_by_z.tsv` は生成しない。旧方式は `validation/legacy_feedback.py` に失敗実験として保存。確定したATとその時刻を起点とする過去位置の逆拘束は将来の別処理であり、現時点では未実装。詳しくは09章。

## 開発原則

仕様変更は旧ZIPをコピーして別PoCを作らず、このツリーの該当規則を修正する。テストが測るのは問題（真AT保持、正しいY、予測一致、経路補正）であって、特定アルゴリズムの採用ではない。再取得データは外部作業ディレクトリへ。章中の過去測定値は根拠・反例の記録で、実行時入力ではない。

配布ZIPは毎回この統合ツリー全体のフルバックアップとする。差分だけの配布は禁止。巨大な検証証拠、生成済み資源、ROM/DSM/DST、ビルド生成物は本体に含めない。検証証拠は別配布または外部作業ディレクトリに保存し、再生成コードと章は本体に残す。