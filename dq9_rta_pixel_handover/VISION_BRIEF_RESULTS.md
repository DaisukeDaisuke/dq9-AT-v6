# 映像認識: 存在と位置の分離・ROM前景投影の実験

## 採用判断

既定の認識CLI、従来の重みビルダー、エンカウントルーターを変更しない。
今回の実験は「4分09秒を直すこと」ではなく、正しい候補が種分類に
届く割合を上げ、背景や断片が確定観測に入らないことが目的。
勾配更新・逆伝播はいずれも0回。

`vision_quality.py` は既存RBF特徴に存在と可視矩形IoUの2出力を直接
構築する。TopK前に存在+0.6*(clip(品質,0,1)-0.5)で順位付けする。
位置回帰は変更しない。品質のペア差を正則化付き連立方程式で扱う。
79フレームで直接係数計算し、時間区間単位に分けた32フレーム、
旧実験の5フレーム、レビューの1フレームを評価。32フレームで
TP/FP/FNは5/1/11→5/116/11、レビュー場面も失敗。棄却。
品質と存在のグラフ分離だけでは、既存特徴の区別能力は改善しない。
順位スコアを既存valid判定にも使うため、候補と確定の二段階を
完成させたものでもない。

`vision_rom_proposal.py` は実際のROM RGBAレンダリングを使用する
独立候補生成器。11種、528クリップから264末尾画像を選び、マスク付き
前景を16x16に投影、背景色を未知とし、定数背景だけで説明する場合
との差を畳み込み・内積で評価する。色ゲイン0.5〜1.5。窓が画面内に
収まる位置のみ、16/32/64pxスケール。録画ラベルを使った係数調整なし。
出力 species_hint は照合した教師のIDであり、確定種ではない。
UI、主人公、背景の候補も出る。端の欠け、照明、教師不足、時間整合
は未解決。候補はAT側に渡さない。

`vision_compare.py` は96枠という同一予算で、従来96枠と従来64+
ROM32枠を比較する。IoU>=0.3/0.5の枠を少なくとも1つ含む真の個体数：

|区間|個体観測数|従来96 IoU>=.3/.5|混合96 IoU>=.3/.5|
|---|---:|---:|---:|
|旧ラベルから今回除外した8区間・32フレーム|16|14/6|15/8|
|旧実験の5フレーム|4|3/3|4/4|
|レビュー249.0秒|1|1/0|1/1|

新たな独立プレイによる検証ではない。4分09秒はレビューの手採寸枠
(190,106,24,42)を利用した既知の問題場面。従来Top96最良IoU .338、
ROM候補は(192,104,32,48)、IoU .570、順位6位、相対照合値 .22138。
ドロザラー(63)の外見と一致するが確定種評価には数えない。
上記は候補再現率であって確定認識精度ではない。二つの提案経路を
組み合わせて全候補を分類・棄却・追跡する実装とAT誤観測評価は今後。

## 復元

元20モデルは `python rebuild_models.py` で復元する。
今回のモデル4本は下記で追加再生成できる。

```sh
python vision_quality.py
python vision_rom_proposal.py --weights vision_rom_weights.npz
sha256sum -c VISION_MODEL_SHA256SUMS
```

保存するのは独自の係数スナップショット、重みビルダー、ラベル、
監査結果のみ。ROM、動画、抽出したraw画像、RGBAアトラス、生成済み
ONNXは配布ZIPに含めない。ROM投影の係数は再計算可能だが、ライブラリ
差異による浮動小数点の違いから完全なモデル復元を守るため保全する。

元ROMから投影重みを再計算する場合：

```sh
python original/mnt/data/dq9_dynamic_teacher/renderer/atlas.py \
  game.nds vision_atlas 1,4,7,20,23,30,32,43,56,57,63
python vision_rom_proposal.py --atlas vision_atlas
```

元添付2分割の現環境の実ファイルは、tarヘッダーの681711241バイト
のMKVを取り出せた。ffprobeの長さは2744秒。旧版の欠損情報は
過去環境の記録であり、今回の現物に対する欠損主張ではない。
完全動画や補完データは同梱しない。
動画を展開した後、既存ラベルとレビュー用クリップを再生成：

```sh
mkdir -p clips
python - <<'PY'
import json, subprocess
from pathlib import Path
d=json.loads(Path('open_labels.json').read_text(encoding='utf-8'))
starts=sorted({r[0] for k in ('dev','final_holdout') for r in d[k]}|{248.6})
for t in starts:
    subprocess.run(['ffmpeg','-v','error','-threads','2','-ss',str(t),
       '-i','DQ9RTA_merged.mkv','-t','1.2' if t==248.6 else '4',
       '-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24',
       '-f','rawvideo','-y',f'clips/{t}.raw'],check=True)
PY
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python vision_quality.py --fit
python vision_rom_proposal.py --weights vision_rom_weights.npz --evaluate
python vision_compare.py
```

数値を再計算する試験は作業コピーで実行し、原本の係数を上書きしない。
`rta_edit.truth` は右/下端のクリッピングを考慮しないが、同ファイルの
既存ラベルは正しいクリッピング式と全件一致した（相違0件）。
新しい評価は `vision_quality.visible` で両端をクリップする。