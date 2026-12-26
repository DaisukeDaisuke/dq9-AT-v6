import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from dataset import XY, data
from PIL import Image, ImageDraw, ImageFont
from score import peaks

parser = argparse.ArgumentParser(
    description="Render four sightings and failures. Needs noto.ttf in cwd."
)
parser.add_argument("--depth", type=int, choices=[10, 15], default=15)
parser.add_argument("--layer", type=int, choices=[10, 15], default=10)
args = parser.parse_args()
root = Path(f"features{args.depth}")
im = Image.new("RGB", (1200, 1460), "#101a28")
d = ImageDraw.Draw(im)


@lru_cache(None)
def font(s, b):
    f = ImageFont.truetype("noto.ttf", s)
    f.set_variation_by_axes([b])
    return f


def text(x, y, s, size=22, col="#f1f5fb", b=500):
    d.text((x, y), s, font=font(size, b), fill=col, anchor="lt")


cyan = "#66e8dc"
yellow = "#ffcb61"
gray = "#bdccde"
green = "#69ffb3"
text(34, 26, f"DQ9   /   Muse Glimmer の視覚部を {args.layer} 層で止める", 36, b=770)
text(
    36,
    83,
    "ウィングスネークの試験。緑枠は線形識別器の局所ピーク（スコア 0.17 以上）。枠は敵の大きさや足元ではない。",
    19,
    gray,
)
a = np.load(root / "scores.npz")
b = np.load(root / "extra.npz")


def panel(x, y, k, i, title, source, l1, l2):
    src = a if k in (9, 12) else b
    s = src["scores"][list(src["layers"]).index(args.layer)][
        (src["meta"][:, :2] == [k, i]).all(1)
    ][0]
    ids = peaks(s)
    rows, frames = data(k)
    r = rows[i]
    img = Image.fromarray(frames[i][:, :, ::-1])
    col = cyan if len(ids) else yellow
    d.rounded_rectangle((x, y, x + 552, y + 557), 16, fill="#1c2b3e")
    text(x + 20, y + 16, title, 23, col, 690)
    im.paste(img.resize((512, 384), Image.Resampling.NEAREST), (x + 20, y + 57))
    for j in ids:
        u, v = XY[j]
        p = x + 20 + round(2 * u)
        q = y + 57 + round(2 * v)
        d.rectangle((p - 16, q - 16, p + 16, q + 16), outline="#111728", width=6)
        d.rectangle((p - 15, q - 15, p + 15, q + 15), outline=green, width=4)
    if not len(ids):
        d.ellipse((x + 20, y + 57 + 48, x + 89, y + 57 + 110), outline=yellow, width=3)
    text(x + 20, y + 455, l1, 20, b=640)
    text(x + 20, y + 488, l2, 18, gray)
    text(
        x + 20,
        y + 525,
        f"{source}    /    {r['pts']:.3f} s    /    max {s.max():.3f}",
        16,
        gray,
    )


panel(
    34,
    125,
    9,
    442,
    "01   木に隠れた個体に反応",
    "D-uw5B9n3_8",
    "既存の候補は小片。画像全体からは反応あり。",
    "画面中の 18 × 14 パッチをそれぞれ採点。",
)
panel(
    614,
    125,
    12,
    465,
    "02   別の録画でも位置を拾える",
    "Qi6UnPUTap8",
    "左の敵に反応。青い操作矢印は閾値未満。",
    "この録画は識別器の学習には使っていない。",
)
panel(
    34,
    700,
    11,
    420,
    "03   同じ種でも、上下に別のピーク",
    "_xFMGe-sMAA",
    "2 体の候補を残せる。追跡 ID はまだ未判定。",
    "学習録画内の除外場面。前後の同じ個体は学習に使用。",
)
panel(
    614,
    700,
    10,
    278,
    "04   失敗例：左端に一瞬だけ見える敵",
    "SaCQBpX6PDA",
    "黄丸は手動の目印。検出なし。",
    "木と画面端でほぼ見えず。未検出を不在としない。",
)
text(
    34,
    1281,
    f"下画面 2 枚   →   視覚部の先頭 {args.layer} 層   →   種別スコアの分布   →   位置の候補",
    26,
    cyan,
    700,
)
text(
    36,
    1338,
    "1 本で学習（陽性 10 組・陰性 24 組）。別 2 本の 82 組で閾値を検討。追加 1 本で上の見逃しを確認。",
    20,
)
text(
    36,
    1382,
    "片方のフレームを表示。数値は確率ではなく回帰スコア。足元・出生・AT・個体追跡の正確さは未評価。",
    19,
    gray,
)
im.save(f"glimmer-dq9-{args.layer}.png")
