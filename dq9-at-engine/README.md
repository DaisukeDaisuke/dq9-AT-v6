# ふういんのほこらのメタルスライム初回出現 PoC

**[東→西→ふういんのほこらのマップ間AT推論](docs/40-route-chain.md)**。`--hall-bank` で広間の目撃から東・西にも支持を返す。[元動画の地名検出](docs/40-auto-passage.md)。地名一覧のみなら `python -m validation.prism.map_index ROM VIDEO maps.json`。`auto_passage` は指定時刻・目視の敵ラベルなしで通過ごとの候補と矛盾を返す。オフライン用。

**[通常進入の下限と、F05末→F06→ふういんのほこらの接続](docs/78-entry-proof.md)**。`route_floor.py --atlas-loads` と `live.py --walk-proof examples/walk-proof.json` は独立の追加条件。出口の更新を切り、保留消費を親別に接続する。広間の初期化32は総差ではなく、残り不明なら操作は出さない。

**[独立した外部時計で採取の再抽選を除外する](docs/68-external-pickup-timer.md)**。`python pickup_timer.py ROM TIMER.json` で映像なしに点検できる。`route_floor.py --scenario-out` で生成したシナリオには、生成時または `live.py` 実行時に `--pickup-timer FILE` を指定する。時計なし・境界未解決は `pickup_clock_unresolved`。`examples/pickup-timer.json` は仮の入力例で実測値ではない。

**[屋外の占有・抽選を入口まで逆拘束する推論と検証](docs/60-entry-slide.md)**。[62章の186件](docs/62-review-fixes.md)は旧採取位相での比較値。外部時計例・F05入口幅2万・地図間総差0〜8では4734.933秒の現在ATは条件付き3件。広間への総消費・最速操作は未解決。52・55章の比較用には `--legacy` を追加する。

**[ウォルロ地方初進入からの連続AT下限・直前への引継ぎ](docs/52-route-floor.md)**。`route_floor.py` は目視で確認した通常出生の必要条件を使う。初進入時の上限と後半の仮定を区別する。

**[ROMからの敵テンプレート作成・地名認識・実時間検査](docs/51-rom-vision.md)**。`monster_match.py` は位置検出単体、`live.py` は地図・追跡・AT候補への逐次接続。カメラ、標準入力、動画に対応。[旧切出しバンクとの比較](docs/47-live.md)。

[目的](docs/36-metal-slime-window.md)・[逆算](docs/34-at-identification-first.md)・[制限と検算](docs/45-shrine.md)。旧 `src/` の実装は廃止。屋外の既定経路は `live.py → approach.py → field_slide.py`。`shrine.py` の有限例と旧経路は[56章](docs/56-inverse-status.md)を参照。`retired/` は依存していた過去の記録で実行対象外。旧版全体は `cb90798`。

```sh
cd dq9-at-engine
python run.py /path/to/baserom_dqix_jpn.nds examples/conditional.json
bash tests/run.sh
```

Python 3.11以上、NumPy、Node.js。例は仮想入力。実走のAT、操作の実機到達性、全操作中の最速を保証しない。
