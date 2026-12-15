# 79　引継ぎ：地名を自動で読み、敵観測をATに接続する（作業停止）

## 最後の訂正を最優先

ユーザーの最後の訂正は **「地名だよ」**。上画面の**地名文字**を自動検出すること。地図の左上の地形パッチを探すことではない。`vision/titles.py:Titles.read(top)` はROMのf10文字列を上画面の上端18行から照合し、`title, keys, xy, score` を返す。`validation/scan_route.py` の使い方も参照。MP4全体の左上がDS上画面。撮影時刻から正解の地図・進入元を設定したり、手で敵種を選んだりしない。地名が共通のキーがあるので、前後に読めた地名候補とROM遷移を突き合わせる。候補が残れば保留。地名だけから室内キーを断定しない。

**依頼は引継ぎを書いて停止。再開は次の指示後。** `AGENTS.md` と34～46章を章末まで確認する。第12章を読め、削除済みv3を調べろという指示ではない。

## 目的・入力

- 最終目的は「ふういんのほこら」でメタルスライム最速スポーン。種3は重み1/16。少数候補なら共通操作を探せばよいとAT絞り込みを後回しにしない。
- ユーザーの新しい前提は **20分頃の初フィールドでAT ≥ 3000**。52章・`examples/route-evidence.json` の初期区間 `[0,3000]` は今回の指示と逆。3000固定、後のマップの上限3000でもない。seed `0x32741`。正解AT、時刻別正解地図、神託の座標・Y・種・保持nodeは入力不可。
- ウォルロ、西セントシュタイン等は下限モード。**実動画の観測器→観測を要求する逆向きのDAG→同じ履歴を支えるAT候補**を作る。ロード回数や手作業の目撃台帳を足すだけでは依頼を満たさない。入口消費の正確な値や0の証明は目的外。直前だけ現在ATの特定を目指す。モデルが落とした候補の最小値を客観的下限としない。
- 作業ディレクトリ `~/work/dq9-AT-v6/dq9-at-engine`。`../../tool/baserom_dqix_jpn.nds` と `../../tool/*qJJclQfjXu8*.mp4`。JPN確認は `~/work/tool/AGENTS.md`、`dq9-code/root.md` に従う。今回 `DQ9_CLANGD=/tmp/clangd_23.1.0/bin/clangd`（提供zip展開）で `dq9-code.py --version jpn calls src/Combat/Main/func_020733d8.cpp 107 23 --direction outgoing --limit 50` 等を実行。正の方向勝者がなければ409行の剰余抽選、497・513行のgroup・種、528行の登録、成功時だけ時計リセット。`0218cbd4:146–170` の生成・採取・敵更新の順を分ける。

## 保存済みの作業（main 9b2b7e5、push済み）

`live.py → approach.py → field_slide.py:Slide.join → inverse_field.py:Query`。右端から観測を供給する出生の集合を要求し、移動・採取を戻し、同じ乱数列で支持のある抽選位置を左へ投影する。既存個体の種は元の出生辺で拘束。空から一意な占有だけを先読みする。**完全な逆物理ソルバーではない。** 不明な保持・失敗・移動費用は必要条件に緩め、実際の親で再検査する。B以降の物理更新も残る。組み合わせ爆発がなくなったという証明はない。`lag_retry.py` は全体矛盾時、直前の解決済み境界以降の末尾2更新を既定とした単発の50ms/3tick再試行。全ラグの網羅ではない。

`foot_domain.py` は任意の条件付き検査。`clocked.flat_camera={"F06":0}` は、同じ平面・固定カメラで相対Zが手前ほど横倍率が小さくならず、投影中心が敵の検出矩形の横幅内にあると仮定。0は矩形外への追加px、入口消費ではない。同じ親が過去の不等式も満たす必要がある。6件を見てから考え同じ録画で試した仮説で、独立検証ではない。F05へ一律適用すると矛盾した。既定にはしていない。

### 再現（生成物はGit外）

```sh
ROM=../../tool/baserom_dqix_jpn.nds
VIDEO=$(printf '%s' ../../tool/*qJJclQfjXu8*.mp4)
OUT=$(mktemp -d)
python3 -B -m unittest discover -t . -s tests
python3 -B rom/renderer/bank.py "$ROM" "$OUT/route.npz" --zones 20001 20002 20003 20004 20005 20006 20038 7101 7102 7103 7104 7105 7301 7302 7303 7304 7305 7306 7307 7402
# 以下は旧条件との比較専用。新しい初フィールド下限ではない。
python3 -B route_floor.py "$ROM" examples/route-evidence.json --atlas-loads --entry-width 20000 --pickup-timer examples/pickup-timer.json --scenario-out "$OUT/floor.json"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d["clocked"]["flat_camera"]={"F06":0}; json.dump(d,open(sys.argv[2],"w"))' "$OUT/floor.json" "$OUT/west.json"
for k in floor west; do
  python3 -B live.py "$VIDEO" "$OUT/route.npz" --start 4701 --seconds 46 --rom "$ROM" --scenario "$OUT/$k.json" --walk-proof examples/walk-proof.json > "$OUT/$k.jsonl"
done
python3 -B -m validation.approach_demands "$ROM" "$VIDEO" "$OUT/west.json" "$OUT/west.jsonl" --walk-proof examples/walk-proof.json
```

- 同じ旧窓295…20294・非ペース各1回、最終屋外4734.933秒まで。変更前49.86秒、逆算初版60.61秒、共有・時計のみ更新の短絡後49.38秒。154観測のAT集合は一致。末尾は3420,7731,8140,8263,8475,10147。F06投影あり34.68秒・7731,8475。時間は局所ラグ再試行の追加前。既存72試験と新規7試験は別々に合格。**正解残存も一意化も未確認**。
- 2件はRAMなしでMP4直接から再現。5体の対応はともに出生ID 1,0,13,20,25。ただし7731のF05末7692/7693は34ms仮説、F06は33ms。8475のF05末8405/8407も34ms、F06も34ms。F06だけで34msを除いて7731としない。両マップ33ms固定では広い条件8140のみ、F06投影を加えると4733秒に矛盾した（再試行追加前）。
- `dq9-code.py` で `CalculateDeltaTime(`、`currentNumTicks_` を検索。`0218b688.cpp:956–971`、`GameTime.cpp:6–24`、`Timing.cpp:36–84`、`02012bd8:11–19`。仮に1VBlank=560190タイマー入力サイクル、取りこぼしなし、毎更新2tickなら、30回連続34msは `30*34*33514 > 61*560190+64` で1VBlankの端数を許しても不足。周期はv9同梱ソースを後で参照した条件であり、映像の実測でも2件の入力でもない。一定34msを実機で成立する証拠にしない。混在列やラグを含めて真のATは未解決。

## 最後の未完了作業（停止時点）

- 作業ツリーに `observed_route.py`、`examples/observed-route.json`、`approach.py` と `player/approach.py` の追試用差分あり。**未完成**。`observed_route.py` は現在 `Titles.read` の候補を手指定の `map/from` で照合するため自動判別になっていない。この指定を取り除くのが必要。`vision/field_map.py` は最後の訂正を受ける前に書いた地形パッチの誤解による未使用試作。採用しない。
- 実際に `validation.scan_route` でMP4をROMバンクに掛けた。`--window 1205 1240 --window 1432 1464 --window 2197 2228 --window 2303 2332 --window 2586 2606 --window 2874 2896 --window 4285 4309 --window 4375 4405`。自動検出には木や城門が連続検出される誤りあり。人間が正解の種や検出IDを教えて成立させない。試作のF01は1210.0/2205.6秒に `marker_path_conflict`、F02は2306.6秒に `lag_budget`。いずれもATなしの証明ではない。
- 既存の目視台帳の順不同出生対を下端3000から辿った参考値3009、3080、3177、ロード込み3317は**自動観測から求めた下限ではない**。初期値を単一値として最小増分を主張してはいけない。ユーザー指定3000以外に、この作業で新たな客観的下限は確定していない。
