# 63　敵の観測から、どの時点のATを絞り、何を決められるか

対象 `24c16cf`。目的は[36章](36-metal-slime-window.md)のふういんのほこらでのメタルスライム最速スポーン。局所課題は[34章](34-at-identification-first.md)の直前区間における現在AT特定。道中での下限、判定までの60秒、広間進入前に使える操作を別々に評価する。今回は設計・実効性のレビューであり、推論器の変更ではない。

## まず出力先を確認

`live.stream` では F05・F06 の敵と主人公の観測を `Online.observe` に渡す。`--scenario` を省くと認識だけ。`route_floor.py --scenario-out` が作る設定では `Approach` を使う。最初に D04M01 を認識したとき **一度だけ** `arrival` を呼ぶ。D04M02 の `shrine_sightings` は判定後の目撃で、屋外ATの逆算にも進入前の操作にも使わない。したがって「広間でメタルがよく見つかる」と「直前のATがよく絞れる」は別の主張である。

`arrival` は、屋外観測が解決済みでも `to_shrine` がなければ `unknown_entry_consumption`、総差があっても操作列がなければ `no_control_domain`。屋外のATだけを1件にしても、この2条件は変化しない。[62章](62-review-fixes.md)の186は最後の観測時点の条件付き件数で、退出・広間の件数でも正解の残存確認でもない。
