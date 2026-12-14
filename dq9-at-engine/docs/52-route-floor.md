# 52　初進入AT≤3000からの連続下限

[51章](51-rom-vision.md)と同じMP4・seed 0x32741。ユーザー指定の **初進入時** の範囲を0～3000とする。地名字形を5Hzで確認すると村1204.0、ウォルロ地方1206.6～1236.0。ゲーム時計ではない。途中で乱数起点を変更しない。旧2万窓はここでは使わない。

`examples/route-evidence.json` は映像を目視確認した証拠表。各行は新規進入または戦闘復帰後の独立区間。見えた通常敵の種と同時数だけを入力、0は種不明。別時刻の同種は最大同時数だけ。例：1558.2に袋2体、2308におおきづち2体、3520に牛2体。戦闘は1590、1627、2640、2688、2725、3490秒付近でも確認。戦闘中・未検査部は下限据置、消費ゼロという推定ではない。自動検出の26が木、43が壁に当たる反例があり、track数を自動加算していない。観測種・通常出生・区間の区別が正しい条件での下限であり、独立真値検証なし。

JPN `func_020733d8.cpp` 495～530、`func_02073ec4.cpp`、`func_02073fdc.cpp` を再確認。通常成功はgroupと種の連続2消費。全属性・昼夜を許しても同一groupの抽選対を保つ。各区間で必要な個体の部分集合ごとに、直前の下限+2以降で最初の適合ビットを選び、最後に置く個体の全選択で最小を取る。未知消費を対の間で任意に許す緩和なので早い終点から遅い終点を模倣できる。初見順＝出生順とはしない。観測追加ごとに区間の始点から再計算する。

初期値xからの必要終点F(x)は単調。最早終点から逆に最新の可能始点rを求め、[x,r]全体が同じF(x)を共有する。最小増分は各区間の F(x)−r の最小。AT別のゲーム再生ではない。52体の2消費のみなら104。抽選対を入れると1217秒8、1558.2秒25、1677秒47、2311秒64、2762秒114、3583秒164、4416秒180、その後4701秒まで **180**。初期値全域を144区間で覆い、初進入から少なくとも **+131**。180と131は足さない。

`--loads` は別仮定。JPN `LootableContainer.cpp` 42～111、144～224、324～340に従い `treasure.nsarc` のtype 1～4かつ非空rankを読込成功時だけ数える。明示した入場だけで45追加、再計算下限218、最小増分169。抽選位置がずれるため180+45とはしない。採取174、戦闘、イベントの未証明分は未加算。

51章のROM、VIDEO、OUTで実行：

```bash
python3 rom/renderer/bank.py "$ROM" "$OUT/route.npz" --zones 20001 20002 20003 20004 20005 20006 20038 7101 7102 7103 7104 7105 7301 7302 7303 7304 7305 7306 7307 7402
python3 -m validation.scan_route "$OUT/review" --rom "$ROM" --video "$VIDEO" --bank "$OUT/route.npz" > "$OUT/route.jsonl"
python3 -m validation.scan_route "$OUT/review" --gallery "$OUT/route.jsonl"
python3 -m validation.scan_route "$OUT/review" --contact 60
python3 route_floor.py "$ROM" examples/route-evidence.json --legacy --scenario-out "$OUT/small.json"
python3 live.py "$VIDEO" "$OUT/route.npz" --rom "$ROM" --start 4701 --seconds 45 --scenario "$OUT/small.json" > "$OUT/bounded.jsonl"
python3 -m validation.replay_configurations "$ROM" "$OUT/small.json" "$OUT/bounded.jsonl"
```

ROMだけで43種8256姿勢。billboardは近似。**後のF05進入も3000以下と仮定した別の感度検査** [180,3000] は51章と同じ9時点で311、310、149、419、407、253、205、214、214件。初進入の上限だけではこの後半上限は導けない。214は全解ではない。進入消費未解決。次は戦闘等の必須消費と上限の根拠を足す。
