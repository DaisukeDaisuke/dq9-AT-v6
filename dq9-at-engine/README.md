# ふういんのほこらのメタルスライム初回出現 PoC

**[リアルタイム入力・テンプレート作成・再生検査](docs/47-live.md)**。`monster_match.py` は位置検出単体、`live.py` は地図・追跡・AT候補への逐次接続。カメラ、標準入力、動画に対応。

[目的](docs/36-metal-slime-window.md)・[逆算](docs/34-at-identification-first.md)・[制限と検算](docs/45-shrine.md)。旧 `src/` は棄却した。`retired/` は依存していた過去の記録で実行対象外。旧版全体は `cb90798`。

```sh
cd dq9-at-engine
python run.py /path/to/baserom_dqix_jpn.nds examples/conditional.json
bash tests/run.sh
```

Python 3.11以上、NumPy、Node.js。例は仮想入力。実走のAT、操作の実機到達性、全操作中の最速を保証しない。
