# ふういんのほこらのメタルスライム初回出現 PoC

**[屋外の時計・占有・移動・採取をつないだ推論と検証](docs/57-clocked-approach.md)**。`route_floor.py --scenario-out` はこの経路を生成する。52・55章の比較用には `--legacy` を追加する。条件付きの結果で、継続観測では矛盾あり。

**[ウォルロ地方初進入からの連続AT下限・直前への引継ぎ](docs/52-route-floor.md)**。`route_floor.py` は目視で確認した通常出生の必要条件を使う。初進入時の上限と後半の仮定を区別する。

**[ROMからの敵テンプレート作成・地名認識・実時間検査](docs/51-rom-vision.md)**。`monster_match.py` は位置検出単体、`live.py` は地図・追跡・AT候補への逐次接続。カメラ、標準入力、動画に対応。[旧切出しバンクとの比較](docs/47-live.md)。

[目的](docs/36-metal-slime-window.md)・[逆算](docs/34-at-identification-first.md)・[制限と検算](docs/45-shrine.md)。旧 `src/` の実装は廃止。配置から過去を逆算して前回の支持に接続する手順は `shrine.py` と `live.py` にある（[56章：実装範囲と未接続部分](docs/56-inverse-status.md)）。`retired/` は依存していた過去の記録で実行対象外。旧版全体は `cb90798`。

```sh
cd dq9-at-engine
python run.py /path/to/baserom_dqix_jpn.nds examples/conditional.json
bash tests/run.sh
```

Python 3.11以上、NumPy、Node.js。例は仮想入力。実走のAT、操作の実機到達性、全操作中の最速を保証しない。
