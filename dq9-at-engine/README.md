# ふういんのほこらのメタルスライム初回出現 PoC

**[屋外の占有・抽選を入口まで逆拘束する推論と検証](docs/60-entry-slide.md)**。`route_floor.py --scenario-out` はこの経路を生成する。[57章](docs/57-clocked-approach.md)のF06継続観測での矛盾を修正。[レビュー修正と特殊枠の周期反映後](docs/62-review-fixes.md)、4734.933秒の現在ATは条件付き186件。[通常採取の履歴](docs/61-pickup-history.md)・広間への総消費・最速操作は未解決。52・55章の比較用には `--legacy` を追加する。

**[ウォルロ地方初進入からの連続AT下限・直前への引継ぎ](docs/52-route-floor.md)**。`route_floor.py` は目視で確認した通常出生の必要条件を使う。初進入時の上限と後半の仮定を区別する。

**[ROMからの敵テンプレート作成・地名認識・実時間検査](docs/51-rom-vision.md)**。`monster_match.py` は位置検出単体、`live.py` は地図・追跡・AT候補への逐次接続。カメラ、標準入力、動画に対応。[旧切出しバンクとの比較](docs/47-live.md)。

[目的](docs/36-metal-slime-window.md)・[逆算](docs/34-at-identification-first.md)・[制限と検算](docs/45-shrine.md)。旧 `src/` の実装は廃止。屋外の既定経路は `live.py → approach.py → field_slide.py`。`shrine.py` の有限例と旧経路は[56章](docs/56-inverse-status.md)を参照。`retired/` は依存していた過去の記録で実行対象外。旧版全体は `cb90798`。

```sh
cd dq9-at-engine
python run.py /path/to/baserom_dqix_jpn.nds examples/conditional.json
bash tests/run.sh
```

Python 3.11以上、NumPy、Node.js。例は仮想入力。実走のAT、操作の実機到達性、全操作中の最速を保証しない。
