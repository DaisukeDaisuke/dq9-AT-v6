# 12 実機ラグの原因と共有時間軸 — v9独立調査

> **Astra旧資料｜現行の指示・優先順位ではない。** ラグの調査と、AT候補ごとの具体再生を採用する判断は別。
> 作業前に[再発禁止事項](../../AGENTS.md)・[36章の目的](36-metal-slime-window.md)・[34章の直前区間](34-at-identification-first.md)を確認する。

## 問題と過去合意

本番は画面（エミュレータまたはOBS）とROMのみ。内部tick・AT・PC・Luaは検証専用。目的は未知のラグを自由に分岐することではなく、実際の時間処理に基づき主人公位置とfield/Yに同じ時間仮説を与え、ATを特定すること。元ZIP `dfff.txt` 384–436行の時計上限と共有時間軸の合意は有効。5000程度のAT範囲は具体実行を優先し、マイクロスライドDAGは性能が必要になった際の手段。負のフィードバックは切断維持。

## v4の根拠（JPN）

* `src/Combat/Main/func_02012bd8.cpp:11–19`（JPN 0x020129a0）: VBlank割り込みがGameState+0x3c8を加算。
* `src/Combat/Overlay_17/0218b688.cpp:933–938,956–974`: field更新を先に行う。通常は既経過VBlank数を見て追加待機を減らす。3D swapと最後のVBlank待機の後、ハードウェア時刻差からCalculateDeltaTimeを呼ぶ。特殊フラグの場合は0。次に時刻保存・ループカウンタ加算・VRAM転送。この順序のため、今回計算した時間値は先行するfield処理に遡及適用されない。
* `src/NitroSDK/Timing.cpp:72–82`: GetCurrentTimestampはDSハードウェアtimer0とoverflow数。OBSの時間でもホストのCPU時間でもない。
* `src/GameState/GameTime.cpp:6–24`（JPN 0x0200ffac）: tick=min(currentNumTicks,3)、pendingをクリア、true_ms=floor(min(経過us,50000)/1000)、effective_msはgameSpeed/4096倍、animationDeltaTimeはeffective_ms/17のQ12。tick数と経過msは別変数。上限で切られた時間はこの処理に繰り越さない。
* `src/Combat/Overlay_17/func_ov017_0218cbd4.cpp:146–148` → `func_ov017_021a205c` → `src/Combat/Main/func_020733d8.cpp:118–125`: 生成時計はGetTrueDeltaTimeを加え1000ms閾値を判定。主人公移動のtickモデルとは別。field/描画の適用順序を保持する。
* `src/NitroSDK/Filesystem/CardReadManager.cpp:226–265`: カートリッジの読み取りループはROMCTRLのWORD_READY/BUSYを実際に待つ。JPN関数アドレスは0x020d26b4、サイズ0xf0。DecompressA/Bは0x020cc4dc/0x020cc660。これらはv4 JPN symbols.txtから照合した。

## 再生方法・結果

受理済みstory-98800.dst（SHA256 `4e75b9327f3e3f9776ec9a1f5bd87e690609893067e45070978d9c00ae568d52`）、同伴meta、story.dsm、v9 native（SHA256 `d1cdfee58003c4f7eb5c9c049708943318e02e9edf7735dae5776f79e04f354b`）、全描画・step 1。CRC不一致許容、metaのseed引数を使用。新規RAM書き込み/乱数介入なし。実機同一タイミングを保証しない。

```
python validation/probe_lag.py /path/dq9-movie /path/game.nds /path/story.dsm /path/story-98800.dst /tmp/lag-fresh --count 1800 --registers --allow-crc-mismatch
```

毎フレームのGameState+0x3b4..0x3cb（JPN base=0x020f33d8）とループcounter 0x02114af0、上下画面のハッシュを取得。`--registers` はPC/LR等も取得。ログは外部作業ディレクトリのみ。counterはfield overlayのloop末尾で加算される。別overlayにも利用されるため全ゲーム共通のfield処理回数とは扱わない。1F境界サンプルであり命令単位プロファイルではない。

600Fと1800Fの再取得の最初600Fは共通取得項目が完全一致。追加した配布スクリプトも80Fで長い試験の先頭と完全一致した。1800Fでcounter加算873回（1Fに複数加算なし）、2tick/33ms 854回、3tick/50ms 13回、2tick/31,41,25,29,27,19ms各1回。計1759tick・29004ms（観測された更新値の合計であり全てが生成時計に加算されるわけではない）。98863–100349Fの743回中742回は通常2tick/33ms、99965Fのみ3tick/50ms。

| 前回→次回counter更新 | 間隔 | 途中のPCサンプル |
|---|---:|---|
| 98807→98810 | 3F | ReadBlocksFromCartridge |
| 98810→98815 | 5F | ReadBlocksFromCartridge, DecompressA |
| 98815→98839 | 24F | 中間23回中19回がReadBlocksFromCartridge、ほかファイル探索/コピー/展開 |
| 98855→98861 | 6F | DecompressB、材質処理、ROM読み込み |
| 99962→99965 | 3F | 中間2回が割り込み待ち、終了境界は地形三角形探索関数。原因の命令単位確定はできない |
| 100419→100436 | 17F | ROM読み込み・metadata・展開・mutex処理 |

長いロード直後は3tick/50ms。98816–98838の23サンプルで画像は連続同一。全区間の連続画像1799組のうち、両画面同一かつcounter更新あり870、同一かつ更新なし101、画像変化ありかつ更新なし826、変化ありかつ更新あり2。従って同一画像を即「ゲーム更新なし」と分類してはいけない。counterと描画更新位相のずれがある。OBS圧縮や欠落の評価は未実施。

## 統合への適用（現行の欠陥・次の作業）

`src/frontier.cpp:17–21` の画像相対f%2と固定33msは真の更新列ではない。`player/estimate.py:9–19` のchanged_pixels閾値と上限3は画像仮説であって時計の確定ではない。`player/hypotheses.py` のlagは軌跡の固定shiftであり途中で変化するラグを表現しない。この三箇所が独立の時間を持つ問題を解消する必要がある。

共通時間軸は、観測時刻、描画更新候補、field主ループの更新候補、適用されるtick/true_ms/effective_ms、稼働状態を区別する。通常の2tick/33msを優先候補とし、暗転・ロード・画像同期の異常付近だけ合法な更新列を探索する。ただし画像が変化しないだけで更新を棄却しない。初期化中のAT消費（実測98830に2、98837に5）はmain loop counterが停止中でも生じたため、ロードを一律AT停止として扱わない。生成時計はfield有効時の呼び出しにのみ進める。実機のROM読み出し速度・描画・CPU負荷の差は別途評価が必要。現段階では検証用の時計情報を本番入力にせず、フィールドカーネル変更や画像だけの時間復元の成立を主張しない。

優先する回帰試験: 正しい時間列を診断入力した場合と固定33msモデルのY/出生差、画像だけから時間候補を復元した場合の真値保持、正常区間とロード区間の両方で再現。未知の時間列に対して、AT候補を安易に強制除外しない。ゲーム処理と画像取得のラグを別々に検証する。