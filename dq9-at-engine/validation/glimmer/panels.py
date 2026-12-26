from functools import lru_cache

from dataset import data
from PIL import Image, ImageDraw, ImageFont

# These are frozen illustrations of the original detector; see probe.py for scores.
for k, i, name in [
    (12, 195, "5882"),
    (11, 375, "5177"),
    (9, 442, "n9056.497"),
    (111, 315, "5228"),
]:
    _, frames = data(k)
    Image.fromarray(frames[i][:, :, ::-1]).save(name + ".png")
W, H = 1200, 1470
im = Image.new("RGB", (W, H), "#101a28")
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
text(34, 24, "DQ9   /   フィールドの敵を、どこで見落とすか", 36, b=770)
text(
    36,
    83,
    "実録画の下画面 256 × 192 を 2 倍表示。枠の意味は各画像の下に記載。CNN の推論結果ではありません。",
    20,
    gray,
)


def panel(x, y, label, name, boxes, color, line1, line2, id):
    d.rounded_rectangle((x, y, x + 552, y + 557), 16, fill="#1c2b3e")
    text(x + 20, y + 16, label, 24, color, 700)
    im.paste(
        Image.open(name + ".png").resize((512, 384), Image.Resampling.NEAREST),
        (x + 20, y + 57),
    )
    for a, b, w, h in boxes:
        left = x + 20 + 2 * a
        t = y + 57 + 2 * b
        d.rectangle(
            (left - 1, t - 1, left + 2 * w + 1, t + 2 * h + 1),
            outline="#111728",
            width=5,
        )
        d.rectangle((left, t, left + 2 * w, t + 2 * h), outline=color, width=3)
    text(x + 20, y + 455, line1, 21, b=630)
    text(x + 20, y + 489, line2, 19, gray)
    text(x + 20, y + 525, id, 16, gray)


panel(
    34,
    125,
    "01   同種が同時に 2 体",
    "5882",
    [(87, 15, 20, 28), (126, 141, 22, 49)],
    green,
    "緑：既存の検出枠。もみじこぞうが上下に 2 体。",
    "種別だけでなく、画像上の複数の位置が必要。",
    "Qi6UnPUTap8    /    01:38:02.000    /    F05",
)
panel(
    614,
    125,
    "02   候補はあるが、照合で落ちる",
    "5177",
    [(30, 115, 76, 67)],
    yellow,
    "黄：既存の候補枠。ウィングスネーク 0.479。",
    "既定の閾値 0.65 を下回る。",
    "_xFMGe-sMAA    /    01:26:17.000    /    F06",
)
panel(
    34,
    700,
    "03   木と重なり、候補が小片に分かれる",
    "n9056.497",
    [(61, 79, 8, 9)],
    yellow,
    "黄：敵に重なる候補は 8 × 9 px の小片だけ。",
    "候補を切り抜いて分類しても、全体像が入らない。",
    "D-uw5B9n3_8    /    02:30:56.497    /    F06",
)
panel(
    614,
    700,
    "04   地名は読めても、部屋が未確定",
    "5228",
    [(190, 91, 14, 13)],
    cyan,
    "水色：広間の 4 種で別途照合したメタルスライム。",
    "通常は地図未確定で、敵の照合自体を呼ばない。",
    "_xFMGe-sMAA    /    01:27:08.000    /    ふういんのほこら １Ｆ",
)
text(36, 1284, "提案    /    10 層の画像モデルは全画面に 1 回だけ", 26, cyan, 710)
for x, w, a, b in [
    (34, 214, "下画面", "256 × 192 RGB"),
    (296, 261, "畳み込み 9 層", "特徴マップ 64 × 48"),
    (605, 275, "出力 1 層", "種別ごとの中心と位置補正"),
    (928, 237, "時系列で対応付け", "個体候補 → AT 推論"),
]:
    d.rounded_rectangle((x, 1338, x + w, 1441), 10, fill="#233951")
    text(x + 13, 1356, a, 22, b=690)
    text(x + 13, 1397, b, 18, gray)
    if x > 34:
        text(x - 36, 1375, "→", 23, cyan, 720)
im.save("field-cnn.png")
