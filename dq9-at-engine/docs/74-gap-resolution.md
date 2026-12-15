# 74　現在ATを区別するために、地図間の消費をどこまで知る必要があるか

**追記：[75章の出口基準との比較](75-walk-bounds.md)。** 以下の `g` はモデルの矢印終端基準。出口通過後まで消費を数えた可能性があり、初期化の下限4をそのまま `g` に課して8475に絞ることはできない。

**道中で下限を作ること、直前の配置から現在ATを絞ること、最後の観測から操作へ渡すことは別の問題。** [73章](73-shared-placement.md)の表の固定件数を増やしても、直前で違うATを区別できるとは限らない。今回は本体を変更せず、[68章](68-external-pickup-timer.md)の実録画の検出結果を再利用し、矢印をMP4から再取得、地図間の差の許し方と最後の観測だけを変えて再計算した。

## 同じ地図でも区間によって必要な情報が違う

- 直前より前の通過なら、同一起点・重複なしで必須の分だけ下限へ渡す。例えば通常ロード成功、初回充填済み・未採取・再設定なしなら東ベクセリア地方F05の表示は3〜7、西F06は4〜11なので最低3、4。未採取等が不明なら表示の保証を0に戻す。抽選列と道中の種を突き合わせる場合は、その区間の順番に組み込み、[52章](52-route-floor.md)の最終下限に後から単純加算しない。
- 今回の直前は[46章](46-rta-timeline.md)の4701秒から。最初のF05表示はモデルのF05入口より前。入口候補に既に含めていれば再加算しない。F05の最後のモデル更新後のATを `E`、F06のモデル入口を `Z` とし、`g=Z−E`。これは暗転中だけでも、F06の表示だけでもない。F06の後続観測はこの差を逆に制限できる。
- 最後の屋外観測より後の消費にこの性質を流用しない。後続の観測がなければ、消費差がそのまま別の操作時ATを生むことがある。親ごとの対応を保ち、共通の最速操作の有無とAT一意化を別に判定する。[72章](72-v5-review.md)参照。

## 総差の正確な値でなく、候補を変える境界を見る

`qJJclQfjXu8`、F05入口180…20179、68章の外部時計例、同じ検出と軌跡モデル。F06の配置から許される `(Z,A)` を同一履歴で取り出し、引き継げるF05の `E` とだけ結んだ。`A` は各行の映像時刻での現在AT。各欄は異なる `A` の数。

|MP4秒|4〜11|4〜12|4〜15|4〜16|4〜32|4〜128|4以上、差の上限なし※|
|---:|---:|---:|---:|---:|---:|---:|---:|
|4721.800|110|127|161|170|244|498|1506|
|4729.667|178|207|249|263|376|846|2486|
|4733.333|3|4|6|7|15|44|163|
|4734.800|3|4|5|6|13|35|138|
|4734.933|1|1|1|2|8|22|92|

※ F06入口を180…20500に置いた診断窓内でのこと。最後の時点ではF06入口94件、F05とのAT接続前は現在96件。差の下限4だけでは92件残る。この窓や外部時計例は実走の保証ではない。4〜128までの各欄は、既存の `Approach.seeds` に0〜128を渡して親別に事後抽出する方法と、下記の広いF06入口で計算してから結ぶ方法で一致した。各時刻はその時点までの観測のみ。後の1件を早い時刻の答えにはしない。

4734.933秒で `g≥4` としたとき、現在ATごとに必要な最小の差は、8475が10、13174が16、5667と5668が18、13180が23。特に次の組がある。

|F05終了 E|差 g|F06入口 Z|現在 A|
|---:|---:|---:|---:|
|8402|10|8412|8475|
|8401|11|8412|8475|
|13095|16|13111|13174|

**10と11を区別しても現在ATは変わらない。** 親が違うことが重要で、同じ親に10と11を足しても同じという意味ではない。この観測を正しいとした場合、もし表示4〜11以外の残りが合計0〜4だと独立に保証できれば、総差4〜15で足りる。4は証明済み上限でも推奨の既定値でもない。上限15を選べば一意になるから採用するのは逆。16以上の成立を否定できなければ残す。v5の表示11＋移動1は総差11固定への反例で、別の走行の総差上限ではない。

## 最後の1標本にどこまで依存するか

4734.933秒のtrack 13（マタンゴ、29標本目）の足元 `(237,185)` の横だけを変更。それ以前の観測・同じ更新列・マーカーを保持。省略も最後の1標本だけ。`g=4…15` の場合：

|足元の横|現在AT|
|---|---|
|237、238、239|8475|
|236|3471、8475、9618|
|235、または最後だけ省略|2170、3471、8475、9436、9618|

1px左で戻る3471は差6/7でも成立する。したがって**総差を仮に4〜11まで狭めても、この観測の不確かさは消えない**。足元誤差が実際に何pxかを測ったものではない。この標本は新しい種族抽選ではなく、既に追っている敵の位置による制約。次に調べる価値があるのは、最後の1点を信用しなくても、前後の連続した姿・移動方向等で3471側の対応を除けるか。既に使った矩形を独立証拠として二重に扱わない。無理なら候補を保留する。現在ATも広間の最速操作も未確定。

## 再計算の要点（診断用、本番設定ではない）

[68章](68-external-pickup-timer.md)の `clock.json` に `--pickup-timer examples/pickup-timer.json` を `route_floor.py` 側で付け、同じ585標本の `live.jsonl` を使う。`at` は読まない。`Online` 作成と矢印は[67章付録](67-timer-replay.md)と同じだが **`scan` の置換はしない**。以下を `dq9-at-engine/` で `python -B - "$ROM" "$VIDEO" "$OUT"` に渡す。

```python
import sys
from dataclasses import replace
from validation.check_approach_cut import (Path, json, Assets, Online, Motion, route,
    resources, load_behaviours, ordinary_profiles, frames, direction, numbers, read_offsets)
from field import Sight
from live import relative_box
rom, video, out = map(Path,sys.argv[1:])
cfg = json.loads((out/'clock.json').read_text())
cfg['gaps']['F05>F06'] = [0]  # Eをシフトせず取り出すためだけ。下でZと接続する
assets = Assets(rom)
s = Online(resources(rom,[20005,20006,7402]),cfg,load_behaviours(rom),motion=Motion(assets),
           entries=route(rom,assets),profiles=ordinary_profiles(rom,0))
c = s.clocked
original, parents = c.seeds, {}
def broad(name):
    for seed in original(name):
        if name=='F05':
            yield seed
            continue
        for offset in seed.offsets:
            key = seed.rule,seed.bias,offset
            assert key not in parents
            parents[key] = seed.bits
        yield replace(seed,bits=(1<<20501)-(1<<180),sources=())
c.seeds = broad

def minimum_gap(hit=None):
    best = {}
    for lane in c.lanes:
        w = lane.walk.path
        ends = parents[w.home_rule,w.yaw_offset,w.cue_offset]
        rows = lane.rows if hit is None else c.model.join(lane.rows,[],lane.walk.xyz,[hit])[0]
        for node in rows.values():
            for (y,),bits in read_offsets(node,(),include_entry=True).items():
                for a in numbers(bits):
                    z = a-y
                    valid = ends & ((1<<(z-4+1))-1)
                    if valid:
                        best[a] = min(best.get(a,20501), z-(valid.bit_length()-1))
    return best

source = frames(str(video),4701,39)
for line in (out/'live.jsonl').read_text().splitlines():
    r = json.loads(line)
    t = r['pts']
    for p,(_,bottom) in source:
        c.cue(p,direction(bottom))
        if p>=t-1e-6: break
    assert abs(p-t)<1e-6
    cut = round(t,3)
    last = cut==4734.933
    report = s.observe(r['map'],t,r['player_xz'],[] if last else r['objects'])
    assert not s.blocked,report
    if last:
        c.solve([])
        obj, = r['objects']
        u,v = obj['foot']
        pad = cfg['clocked']['foot_margin']
        for du in (None,-2,-1,1,2,0):
            hit = None
            if du is not None:
                sp,x0,x1,z0,z1 = relative_box(dict(obj,foot=[u+du,v]))
                hit = Sight(sp,(x0-pad,x1+pad,z0-pad,z1+pad),c.first[13],13)
            best = minimum_gap(hit)
            print(du,sorted(a for a,g in best.items() if g<=15))
    elif cut in (4721.8,4729.667,4733.333,4734.8):
        best = minimum_gap()
    else:
        continue
    print(cut,[sum(g<=hi for g in best.values()) for hi in (11,12,15,16,32,128)],len(best))
    if last: break
source.close()
```

この最小差の集計は、同じ引継ぎ条件内で総差を連続区間 `[4,U]` に緩和する感度検査専用。欠けのある消費集合、親に依存する上限、走査位相を引き継ぐ場合に同じ集計で枝を捨てない。時計例が成立しない場合、映像の認識・モデル・探索窓を変えた場合も境界を取り直す。診断の再計算時間はライブ判定時間ではない。
