# 00 相互関係・研究資産の整理

**作業前に必読：[再発禁止事項](../../AGENTS.md)・[36章 最速スポーン・AT下限・ラグと戦闘](36-metal-slime-window.md)・[34章 直前区間の推論](34-at-identification-first.md)。** 全章とも当時の記録。必読と固定仕様を混同しないこと。

一次根拠は添付JPN v4デコンパイル、二次根拠はROM、独立検証は新規ヘッドレス画面。旧チャットの合意は現在の会話、AT.txt、ffff.txt、カメラ.txt、旧ZIP内の9記録に限定して回収した。参照不能な別チャットを読んだとは主張しない。

[35章 モーモン回転除け：発見・追尾・突進の判定仕様](35-field-reaction.md) — JPN ROMで確認した状態表・種別設定・乱数条件と平地の近似手順。

## 因果関係と逆方向

ROM入口・ミニマップ観測・移動Q12・描画同期 → P(t),L。Pと時計・地形・占有・個体状態 → node選択、失敗試行、生成補正、グループ/種抽選、移動/消滅 → 乱数消費位置Y(t)と状態H(t)。既知seed+ZとYが具体的乱数を決め、乱数は再びHへ作用。Hは主人公との衝突/反応によってPにも作用し得る。画像から独立に得る種/矩形/形状/時系列はHを拘束。画面座標と世界座標の接続が成立すれば、出生・移動履歴→過去P→別生成→Y→Zに逆伝播する。

本版は P/時計の有限サンプル→field→Y/種→ソフト順位→P/Zへの投影まで実行。HからPへの衝突の動的更新、画像の3D幾何、時間付き個体対応、一般の逆到達可能性、完全Yは未完成。単純な有向パイプラインで全て解けたとは扱わない。

## 10 ZIPの処置

| 元資産 | 引継ぎ先 | 現時点の使用・限界 |
|---|---|---|
| position_poc | rom/rom_assets.py, player/minimap_vision.py, player/movement.py, player/estimate.py, validation/known_input.py | 実画像経路。単一Viterbiの周囲を有限サンプリング。AT側からの再探索は切断（09章）。厳密経路全列挙ではない |
| silhouette_probe | vision/extract.py, baseline.py | ROM教師を再生成、画面候補 |
| candidate_ablation | vision/probe.py | --temporal時に相対色差計算。過去学習済み係数なし |
| temporal_probe | vision/temporal.py | --temporal時に同じ画像列で時系列特徴。個体確定未実装 |
| field-y-poc | src/field.cpp の共通祖先 | branch版に一本化。元の抽出済み資源は廃棄 |
| field-branch-poc | src/field.cpp, frontier.cpp | advance共有。新engineは経路別具体実行。frontierは比較用 |
| inverse-geometry-poc | src/inverse.cpp, engineの幾何証拠API | 局所逆拘束は比較用。主経路でのworld_xz/distance3dは入力アダプタ未完成 |
| operation-reverse-poc | src/rules.cpp, docs/04,05 | 幾何・移動・逆方向DPを比較用に保持。同一field参照 |
| 1800f-raster-validation | validation/capture.py,preview.py, docs/08 | 実画面の再取得方法。既存画像・ログなし |
| at-validation-78000-98800 | validation/compare.py, docs/08 | 真ATとYの独立比較・識別能力を評価。理想観測実験と画像入力を区別 |

章別：01 目的/AT、02 主人公/時間、03 画像/カメラ、04 field/Y、05 逆拘束/相関、06 共有と最適化、07 契約と失敗時、08 実測/次の変更。旧研究コードの provenance は `sources.tsv`。今後は章と回帰試験を同じ変更で更新。

09章は負のフィードバック切断の現行仕様。10章は旧独立監査であり配布78000 DSTの不正指摘により実測根拠を撤回。11章が現行の空node入口・過去履歴拘束・正しい98800Fでの検証仕様。旧章の実行条件より優先する。

12章はv4時間処理とv9の新規1800Fラグ調査。tick・真の経過ms・描画更新の区別と、主人公/field双方の共有時間軸という課題を整理。実装変更ではなく独立検証。5000程度のAT候補の具体実行を優先し、DAGの高速化は必要時の手段。

13章は関数入口・復帰の直接ダンプ、ラグフレームの判定、実画像の目視確認による12章の検証強化。全ZIPフルバックアップ（巨大証拠・一時データを除く）を配布規則とする。

14章は現在のY起点・イベント条件・映像のみの境界監査と、360F/1500Fの新規対照実験。先行ロード消費をZに吸収する方式を優先し、旧起点の初期化7は診断専用。内部mapRawは本番で使用しない。長さによって過去の主人公方向/位置が変わる反例を追加。09章の負のフィードバック切断を維持。

15章は理想モンスター観測によるAT識別能力と真値脱落の監査。16章はマイクロスライドDAGの現行定義と観測先行の独立逆拘束ソルバー。12/14章のDAG高速化の扱いは順方向状態共有に限る。逆問題の解法としてのマイクロスライドは別に検証する。生成条件を変える位置・方向の不確定性は分岐として表現するべきで、単一軌跡の精度完全化を前提としない。

17章は実ゲームの識別力とモデル再現力を別々に測定する。途中DST復元、共通slot更新・局所移動抽選、初期個体識別、全観測対応、G_順位の修正を記録。16章以前の実測は過去バージョンの結果であり、17章の変更後の数値としては使わない。

18章は添付のマイクロスライド指示書（原文 `18-implementation-contract.md`）を保存し、観測独立の構造と観測版ごとの有効部分を分離した実装を記録する。旧入口例外は未解決領域へ変更。18章の保存型探索は独立経路であり、17章のフィールド物理の不完全さを解消したものではない。

20章は主人公の画像由来位置履歴からseed非依存のY DAGを構築するPoCと、暗転前後の候補引継ぎ仕様を記録。14章のロード消費吸収を維持する。現行モデル内の一致と実ゲーム再現性は別に評価する。

- [24-micro-slide-identification.md](24-micro-slide-identification.md): 8候補の独立v9、state2自由移動、観測からk=34/38の出生逆支持、本体接続。

- [19-geometry-y.md](19-geometry-y.md): 主人公経路の幾何分離、固定経路のv9対照実験。
- [21-node-y-view.md](21-node-y-view.md): seedなしnode履歴の保存・観測からの逆支持・ATスライド検算。12入口仮説の真Y脱落を明示。
- [22-position-domains.md](22-position-domains.md): 既知ROMのQ12生成妨害数学、位置区間node DAG、初回移動と通常3Fラグの対照試験。
- [23-pose-region.md](23-pose-region.md): 画像由来の有限姿勢領域と共同履歴の検算。
- [25-reverse-pose.md](25-reverse-pose.md) 入口への逆探索、同時観測とv9の画素一致対照。
- [28章](28-rta-birth-relation.md) 実録画の3zip系位置セルと出生逆拘束。
- [29章](29-sampled-birth-events.md) 標本別の個体履歴・占有と未説明消費の比較。
- [30章](30-rom-attempts.md) 方向・fallback・失敗試行の可変消費DAG、通常移動の占有更新と暗転接続、v9全増分監査。
