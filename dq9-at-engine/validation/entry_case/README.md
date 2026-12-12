# F01 入口の再現試験

対象は dq9-AT-v6 の 282cf126。実験記録は指示書の2〜3節を参照。この一式はv9で記録した主人公の姿勢を使う診断専用。推論器から import しない。

## 同梱データで確認

検証ZIPなら展開先で `python3 verify.py` を実行する。Python 3.10以上の標準ライブラリだけで、保存済みデータの比較と境界条件を点検できる。diffは指示書・検証コード・この手順書だけを追加するため、記録を再生成するかZIPを使う。

- core は基準3件、2起点×変更時点2通り、初期化2消費だけ変えて戻した対照2件。grid は別の20起点。long は99752Fまでの2件。sweep は変更時点の切り分け用。各JSONLは1行1F。
- 各CSVの fixed は48/0固定、phase は画面の変化から48/0か49/1、calibrated は実測に合わせた2種類の入口時計。最初の敵がいない区間ではcalibratedの敵移動を省略する。画像入力の0/33/50制限を迂回してC++のRowに値を直接渡す実験。主人公座標・yawは全方式で各再生の実測。_chase は既存の実験用マクロを有効にした結果。
- first_*_diff の空欄は当該比較区間で差なし。Yと敵slot・種は98881F、生成時計と保持nodeは98848Fから比較する。first_unsupported は共通エンジンのフラグが初めて立ったF。end は戦闘フックを含む完了Fの直前または指定終端。遭遇準備の消費は残す。
- JSONLの at はホスト介入を反映した累積位置。各行は次の介入の直前。98880F終了後の変更は98881F行から反映される。draws は介入を数えない。lr は各AT消費時の戻り先。player と敵座標は符号付き32bitとして解釈する。enemies は slot, species, instance, x, y, z。screens は上下のSHA-256で、changed_pixelsは前Fから下画面で変わった画素数。node はリーダーの保持index、zone0_timer はJPNの先頭active zoneの+8。F01のzone IDは20001。
- details には既定の主要経路と境界テストがある。TSV先頭のframeは絶対完了F。attempt内のFは相対F。requests内の生成Fはmainのrng.fの規約で相対F−1。追跡版は chase_details に分けた。これらのログには診断専用の内部情報が含まれる。

## C++で再計算

Linux、C++20、Python 3.10以上、NumPy、Node.jsを使用。Eをdq9-at-engine、Pをこの手順書のあるディレクトリ、ROMをJPN ROMの絶対パスに設定する。生成物は新しい作業ディレクトリに置く。ZIPのログを使うときは下の RUNS をZIP展開先に設定する。

```bash
set -eu
python3 "$P/prepare_rom.py" "$E" "$ROM" rom
g++ -std=c++20 -O2 -I"$E/src" "$P/check_field.cpp" -o check_field
g++ -std=c++20 -O2 -DDQ9_EXPERIMENTAL_FREE_CHASE -I"$E/src" "$P/check_field.cpp" -o check_chase
for group in core grid long; do
  python3 "$P/compare_field.py" ./check_field rom "$RUNS/$group" "$group.csv" --traces "base-$group"
  python3 "$P/compare_field.py" ./check_chase rom "$RUNS/$group" "${group}_chase.csv" --traces "chase-$group"
done
```

## v9で再採取

同梱ログがないときは先にこの節を実行する。EXEをv9 nativeのdq9-movie、DSMをstory.dsm、DSTを正規story-98800.dstに設定。同名.metaも同じ場所に置く。ROMのCRC E8E285F2 とDSMの記録 E86470EF の差を明示許容する。V9の実行ファイル・ROM・DSM・DST・画像は同梱していない。

```bash
set -eu
RUNS="$PWD/runs"
capture_entry() {
  python3 "$P/entry_probe.py" "$EXE" "$ROM" "$DSM" "$DST" "$RUNS/$1" "${@:2}"
}
capture_entry core --zs 1913 4792 --shifts 98829 98830 --clock --pixels-until 99000
capture_entry core --zs 1913 4792 --shifts 98829 --restore-at 98830 --clock --pixels-until 99000
capture_entry core --zs 2332 2331 1860 --shifts 98800 --clock --pixels-until 99000
capture_entry grid --zs $(seq 250 250 5000) --shifts 98800 --clock --pixels-until 98885
capture_entry long --zs 2332 4500 --shifts 98800 --end 99752 --clock --pixels-until 98885
capture_entry sweep --zs 1913 4792 --shifts 98800 98880 --end 99752 --pixels-until 99000
capture_entry sweep --zs 1913 4792 --shifts 98829 98830 98836 98837 --pixels-until 99000
python3 "$E/validation/pixel_window.py" "$EXE" "$ROM" "$DSM" "$DST"
```

v4の参照先は GameState/GameTime.cpp、Combat/Overlay_17/0218b688.cpp、Combat/Main の func_020733d8、func_02073dfc、func_02031118、func_020339c8、func_02028524、func_02076b58、func_02077788。関数名とJPN実行アドレスの対応はconfig/jpn/arm9/symbols.txt、relocs.txtで確認する。時計は validation/probe_lag.py の読み取り位置、生成時計はJPNの data_020fdd44 と func_020733d8 に基づく。入力のSHA-256は次の通り。

```text
b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d  ROM
d1cdfee58003c4f7eb5c9c049708943318e02e9edf7735dae5776f79e04f354b  dq9-movie
30e26d5140346feb8325af8c0216a67f52fdf9b62b9ad44fc5e3d2abd3270059  story.dsm
4e75b9327f3e3f9776ec9a1f5bd87e690609893067e45070978d9c00ae568d52  story-98800.dst
1809c98f60297f65029e4428cf114ae1127671b4cc3cbc0f3060fbe67ac34c37  story-98800.dst.meta
```
