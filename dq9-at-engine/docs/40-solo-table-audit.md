# 一人旅の映像だけで見つかる二つの未解決点：時刻表と出生後の消費

基点 `a024bdd`。第32〜44章の原章に照らし、[自動接続](40-route-chain.md)の**入力仮定を調べた**。推論器・既定値の変更ではない。一人旅の元MP4を再デコード、指定初期seed、JPN ROM、既存の地名索引・PRISM校正・ROMバンクを使用。DST、入力ログ、RAM、正解AT、実測消費、4人旅から選んだ補正は不使用。既知の録画上の探索的比較で未知録画の盲検ではない。東の0..59999は探索窓、上位8軌跡は全解ではない。通常ロード・採取再抽選なし・33ms/2tick等の仮定はそのまま。

## 1. 夕方は昼表。夜になったら、その後の抽選だけを切り替える

[39章](39-q12-preconditions.md)のエラフィタの話は今回の経路にも関係する。JPN `GameState/GameTime.cpp:28–65`、`GameState/TimeOfDay.h`、`Combat/Main/func_020733d8.cpp:497` → `func_02073ec4.cpp:32–末尾` を再確認。夜は0。group選択時点の時刻と生成先属性を使う。提供ROMを `run.resources` と `eligible_groups` で読み直すと、東の属性1は昼16→夜18（種78,22,51の重み5,7,3→7,5,3）、西の属性1/2は20→21（88,51,10,147が6,3,4,4→6,3,6,2）。例えば西では種族抽選の生値 `[25059,28914)` が昼147、夜10。広間は昼夜とも30。表を替えること自体はATへの加算ではない。

`validation/prism/pin_passage.py:ticks` と `pin_hall.py:tail` は `Tick.tod=1` 固定。別実験 `validation/prism/micro.py` に `--night-at` があっても `auto_passage` では使っていない。20通過の東西それぞれの地図初認識+6秒を目視し、下記の窓で時間経過も確認。昼固定を再実行し、暗い3窓では東西夜固定、途中で色が変わる1窓では西の途中から夜にした感度検査と比較した。表以外は同じ設定。表の正しさや認識精度を候補数の少なさで判定しない。

|窓先頭秒|西の判定秒|昼固定の西|対照の西|共通|対照でのみ残る西|広間最終の現在AT 昼→対照|
|---|---:|---:|---:|---:|---:|---:|
|Qi6 12591|12638.5|52|33|24|9|332→209|
|xFM 11921|11970.1|31|59|16|43|104→170|
|SaCQ 12981（軸再検査）|13031.3|104|46|34|12|両方矛盾|
|SaCQ 12159（西途中で切替）|12205.7|47|64|47|17|108→127|

- 同じ時点の `current` の集合比較。SaCQ 12981 は両条件とも通常は東で矛盾、同じ矢印保留で西まで進んだ[条件付き](40-axis-retry.md)の結果。夜表だけで全滅原因が解消したわけではない。広間の最終判定には既に映ったメタルを含むので事前誘導に使えない。
- SaCQ 12159 は西初認識 f861。下画面全体の平均R−Bが f956,991,1026 で約164,88,9。西の途中で夕焼けから暗色へ変わる。夜の開始を **f956、990、1026** とした3対照と西全体を夜とした対照で、西終端・広間最終のそれぞれのAT集合が全対照で一致。途中の全時点や全履歴の同一性、内部の時刻切替と画面色の同期は未証明。この例で1標本まで詰める前に、昼固定と区別する価値がある。
- 次の比較では映像の色変化から切替区間を作り、そこで抽選の結果が変わり得る履歴に限って分ける。1本の時刻経過に結び付け、各抽選で昼夜を自由選択しない。切替で占有・時計・ATをリセットせず、それ以前の出生を夜表で読み直さない。正否は候補数でなく、以後の映像を伏せて予測を固定し、後から得た別個体の配置・種と同じ履歴で接続できるかで比較する。

## 2. 同じ種族抽選番号でも現在ATが分かれる

SaCQ 5309 を既定で再実行。西5355.7秒は1候補、広間入口は7候補、広間5380.1秒（f2133）は32候補。別時点の数であり、西1件を引き継いでそのまま判定できない。広間で採用されたミイラ男の `track=1` について、支持辺を `field_slide.read_offsets` でたどった。[42章](42-observation-and-current-at.md)の `B` はこの個体の種族抽選番号、`d` はそれ以後の消費、`A=B+d` はf2133の現在AT。正解を入力したのではない。

- `B` は16244か16248の2通りだが、それぞれが支持する `A` は28件と30件（和集合32件）。たとえば予測出生f2085、出生・保持indexとも8、`B=16244` でも `d=18,23` で `A=16262,16267` が両立する。保持先や種の再確認だけでこの差は消えない。別枝の `B` と `d` を掛け合わせていない。
- 予測出生はf2061..2091。もし出生標本だけを1つに限定できても、各標本で2〜7件の異なる `A` が残る。連続5標本の各窓なら8〜17件。これは情報の価値を比べる仮定で、実際に5標本に絞れたのではない。
- 30Hz下画面の手選択領域 `[17:65,30:108]`（y,x）にf2087頃から白い部分が出る。`min(B,G,R)>110` の画素数はf2086..2092で0,1,0,4,17,27,30。初めの1画素を出生時刻とはみなせない。仮にf2087以前という上限だけでも31件が残る。**効くのは古すぎる出生も棄却できる証拠**。壁の遮蔽解除・出現動作・描画遅延と区別が要る。[表示濃度の試案](42-birth-pulse.md)参照。
- `route_chain.sightings` は同種の最初の反復認識だけを使い、位置箱を全回転で囲う。同じ個体の移動・別個体の同時存在を追加拘束する余地がある。再検出を別の出生と決めず、同じ回転・軌跡で後続位置を検査する。`B` の異なる枝と、同じ `B` の後に消費が分かれる枝の双方でどの現在ATを区別できるかが基準。

東地図初認識5320.6秒を仮の基準にしてもf2133は+59.5秒。これは映像時刻であり、計算終了ではない。オフラインで後続の地図やマーカーを読むため、60秒での出力を証明しない。正解保持・最速操作も未確認。

## 3. 回送で昼表が使えるなら、nodeをどこまで識別したいか

通常のメタル狩り回送では夜にならないはず、とのユーザー指摘。一人旅の再訪での表の感度をそのまま回送での優先順位にしない。以下は上記SaCQ初訪問の6項組の再集計で、回送本番の精度評価ではない。

- `field.Monster` は `birth`（出生index）、`held`（現在の保持index）、`pos`（物理位置）を分ける。`inverse_field.possible_births` と `Query.prove` は観測側で要求した生成先・group・補正位置を、過去側の占有と抽選条件で照合する。nodeの逆拘束自体はある。`micro_slide.Observation` は複数種を渡せるが、`interpretations` で具体種に展開する。未観測個体に対する `field_slide.Slide` の遅延読出しと、映像認識を遅らせることは別。
- 122組を出生index別に分け、各組の先頭列の集合を取る。ROMの7402では対象indexとIDは同値。出生ID 0なら9件、8なら31件、10なら4件。0の9件は全て8でも成立するので、**0を除くだけでは現在ATは1件も減らない**。この観測では出生と保持のindexが一致したが一般則ではない。
- 同じ組を `(born, birth)` で分けると35組、各組の異なる現在ATは2〜4件。例えばf2085ならID 8で `{16262,16266,16267,16271}`、ID 0で `{16276,16280,16284}`。出生時刻と位置が一緒に効く例。ID・出生標本を映像から正確に得た結果ではない。
- 検討案：広間で種が分かるまで待って位置を初めて登録するのでなく、早期の追跡片に画像時刻・相対位置を残し、後で読めた種をその片の元の抽選に戻す。映像の位置から固定IDを直接与えず、同じカメラ・軌跡で複数時点に合う枝を残す。ATから予測した種は独立した観測に数えない。特定のIDを切れたかではなく、後続画像を伏せた同じ時点で異なる現在ATまたは最速操作が分かれるかを調べる。

## 再検査方法

`dq9-at-engine/` から[再構築](40-route-chain.md)と同じ `auto_passage` 引数・5キー地名索引・`--hall-bank` で、下のコードを `python -B -c '…' "$ROM" "$ENC_JSON" "$DIR" "$VIDEO" "$OUT" --index "$INDEX" --hall-bank "$BANK"` の `…` として実行。各条件は別プロセス。環境変数 `START` は上表の窓先頭秒、`NIGHT` は昼固定なら未指定、東西夜なら0、SaCQ 12159は956/990/1026（西全体の対照は−1）。広間・西退出後に他の表を適用する実験ではない。

```python
import os
from dataclasses import replace
from validation.prism import auto_passage as ap, pin_passage as pin, pin_hall as tail, route_chain as route
from field_slide import read_offsets
from shrine import numbers
start = int(os.environ["START"])
windows = ap.windows
ap.windows = lambda visits: (w for w in windows(visits) if w[0] == start)
if "NIGHT" in os.environ:
    at = int(os.environ["NIGHT"])
    original = pin.ticks
    def trial(model, path, entry, box, **kwargs):
        seq = original(model, path, entry, box, **kwargs)
        if at == -1 and entry["source"] != "F05":
            return seq
        return {f: replace(t, tod=0) if f >= at else t for f, t in seq.items()}
    pin.ticks = trial  # route.ticks keeps the original for the hall
    tail.Tick = lambda *a, **kw: replace(pin.Tick(*a, **kw), tod=0)  # after all tested switches
if start == 5309:
    project = route.project
    def inspect(rows):
        pairs, memo = set(), {}
        for states in rows.values():
            for state, node in states.items():
                actor, = [a for a in state.actors if 1 in a.tracks]
                for (d,), mask in read_offsets(node, (actor.born,), memo=memo).items():
                    for a in numbers(mask):
                        pairs.add((a, a-d, d, actor.born, actor.birth, actor.held))
        print(sorted(pairs))
        return project(rows)
    route.project = inspect  # hall only, not ap.project
ap.main()
```

`START=5309` の出力は重複を除いた6項組122件。先頭列の集合が `hall.current` と一致。画素は `ap.decode(video, 5377, 5381)[f-2040,:,256:]`。画像や推論結果の私有ファイルを再入力する必要はない。
