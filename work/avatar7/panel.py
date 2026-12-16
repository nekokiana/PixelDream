"""Bitmap controls for the 480 × 360 Scratch portrait generator.

build(hair_colors, eye_colors) returns backdrop, digits[0:10], ring, progress[0:14].
All positions below are top-left UI coordinates. Convert centres to Scratch
with (x - 240, 180 - y). Costumes and backdrops have bitmapResolution = 2.

The backdrop leaves the full 256 × 256 viewport unobscured. Paint the 64 × 64
result with 4 × 4 squares centred at (22 + 4 * column, 60 + 4 * row).
Stamp the digit for each of the six positions, zero-padding the input.
Stamp a selection ring at the current index within each row, 0 = automatic.
Clear the pen layer before changing the ring. The progress strip is opaque
so it can be updated in place without disturbing the generated image.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vector_ui as ui
from blocks import assets


CANVAS = (20, 58, 276, 314)
SEED_BOX = (296, 80, 464, 114)
DIGIT_CENTRES = tuple((327 + 14 * i, 97) for i in range(6))
SWATCH_X = tuple(310 + 28 * i for i in range(6))
HAIR_Y = 159
EYE_Y = 215
HIT_RADIUS = 13
GENERATE_BOX = (296, 238, 464, 276)
PREVIOUS_BOX = (296, 284, 376, 314)
INFO_BOX = (384, 284, 464, 314)
SAVE_BOX = (362, 10, 464, 42)
PROGRESS_CENTRE = (148, 337)

PAPER = "#F6F7FC"
WHITE = "#FFFFFF"
INK = "#1B203D"
SUB = "#59627D"
MUTED = "#737D9A"
RULE = "#D5DAEA"
INDIGO = "#554CE4"
MINT = "#148574"


def _color(value):
    if isinstance(value, int):
        if not 0 <= value <= 0xFFFFFF:
            raise ValueError("RGB values must fit in 24 bits")
        return f"#{value:06X}"
    if isinstance(value, str):
        return "#" + value.removeprefix("#")
    return value


def _star(x, y, size, fill):
    # Three horizontal runs produce a stepped four-point sparkle at any scale.
    for offset, length in ((-3, 1), (-2, 1), (-1, 3), (0, 7), (1, 3), (2, 1), (3, 1)):
        ui.d.rectangle(ui.pts((x-size*length/2, y+size*(offset-.5),
                               x+size*length/2, y+size*(offset+.5))), fill)


def _logo():
    ui.box((16, 11, 46, 41), 8, INDIGO)
    _star(29.5, 27, 2.85, WHITE)
    _star(38, 18.6, 1.22, "#8FF3E1")
    ui.box((21.2, 17, 24, 19.8), .45, "#B3ADFF")


def _save(x,y,enabled):
    fill,fg=('#EBEAFF',INDIGO) if enabled else ('#ECEEF5','#8189A2')
    ui.box((x-51,y-16,x+51,y+16),9,fill)
    x0=x-31
    ui.line([(x0,y-7),(x0,y+1.5)],fg,1.55)
    ui.line([(x0-3.6,y-1.6),(x0,y+2),(x0+3.6,y-1.6)],fg,1.55)
    ui.line([(x0-6,y+3),(x0-6,y+5.8),(x0+6,y+5.8),(x0+6,y+3)],fg,1.4)
    ui.label(x+10,y,'保存图片',12.8,fg,640)


def _dimension():
    _save(413,26,False)


def save_button():
    ui.canvas(106,36,PAPER)
    _save(53,18,True)
    return ui.done('保存图片按钮')


def _preview():
    ui.box((14, 52, 282, 320), 10, WHITE, RULE, .9)
    for row in range(16):
        for col in range(16):
            x, y = 20 + 16*col, 58 + 16*row
            ui.d.rectangle(ui.pts((x, y, x+16, y+16)),
                           "#F4F5FD" if (col+row) % 2 == 0 else "#EAECF8")


def _seed():
    ui.label(296, 65.5, "随机种子", 13, INK, 620, "left")
    ui.box(SEED_BOX, 8, WHITE, "#CDD2E6", 1)
    ui.label(309, 97, "#", 16.2, MUTED, 550, "center", "consolab.ttf")
    ui.line([(432, 89), (432, 105)], "#E0E4F0", .85)
    ui.icon("pen", 448, 97, INDIGO)


def _auto(x, y):
    colors = ("#EE8E9F", "#F0B65B", "#80D3A1", "#3CBED1", "#6782EE", "#AE7AE5")
    bounds = ui.pts((x-9, y-9, x+9, y+9))
    for index, color in enumerate(colors):
        ui.d.pieslice(bounds, -90 + 60*index, -29 + 60*index, fill=color)
    _star(x, y, 1.63, WHITE)


def _swatches(y, name, colors):
    if len(colors) != 5:
        raise ValueError(f"{name} requires exactly 5 colors")
    ui.label(296, y-27, name, 13, INK, 620, "left")
    _auto(SWATCH_X[0], y)
    for x, color in zip(SWATCH_X[1:], colors):
        ui.dot(x, y, 9, _color(color))
        # A slight contrasting edge keeps very pale choices legible.
        red, green, blue = ui.im.getpixel(ui.pts((x, y)))[:3]
        if (.2126*red + .7152*green + .0722*blue) > 206:
            ui.dot(x, y, 9, "#B7BDD0", fill=False, w=.7)


def _buttons():
    ui.box(GENERATE_BOX, 10, INDIGO)
    _star(342, 257.7, 2.15, WHITE)
    _star(349, 251.6, 1.04, "#B6F4F1")
    ui.label(392, 257, "生成头像", 14.5, WHITE, 645)
    for box in (PREVIOUS_BOX, INFO_BOX):
        ui.box(box, 8, WHITE, RULE, .95)
    ui.arc(314, 299, 5, -132, 175, SUB, 1.45)
    ui.line([(309.4, 293.7), (309.4, 296.9), (312.6, 296.9)], SUB, 1.45)
    ui.line([(314, 296.5), (314, 299.4), (316, 300.5)], SUB, 1.1)
    ui.label(345, 299, "上一个", 12, INK, 555)
    ui.dot(408, 299, 5.4, SUB, False, 1.3)
    ui.dot(408, 296.4, .8, SUB)
    ui.line([(408, 299), (408, 301.4)], SUB, 1.35)
    ui.label(435, 299, "原理", 12, INK, 555)


def _keyboard():
    for left, right, key, explanation in [
        (296, 330, "空格", "生成"), (389, 408, "S", "种子")
    ]:
        ui.box((left, 328, right, 346), 4, WHITE, RULE, .85)
        ui.label((left+right)/2, 337, key, 10.7 if key == "空格" else 12,
                 SUB, 570, fam="sans" if key == "空格" else "consolab.ttf")
        ui.label(right+7, 337, explanation, 11.5, SUB, 490, "left")


def _background(hair, eyes):
    ui.canvas(480, 360, PAPER)
    _logo()
    ui.label(55, 25.5, "像素绘梦", 19.6, INK, 765, "left")
    ui.line([(148, 18), (148, 34)], "#CFD4E7", 1.1)
    ui.label(161, 26.5, "从噪声到头像  ·  64 × 64", 12.8, SUB, 510, "left")
    _dimension()
    _preview()
    _seed()
    _swatches(HAIR_Y, "发色", hair)
    _swatches(EYE_Y, "瞳色", eyes)
    _buttons()
    _keyboard()
    return ui.done("头像画板")


def _digit(digit):
    ui.canvas(14, 22, WHITE)
    ui.label(7, 11, str(digit), 17.4, INK, 650, fam="consolab.ttf")
    return ui.done("种子 " + str(digit))


def _selection():
    ui.canvas(28, 28)
    ui.dot(14, 14, 11.2, WHITE, False, 2.05)
    ui.dot(14, 14, 12.4, "#1D2241", False, 1.6)
    return ui.done("选中色环")


def _progress(step):
    ui.canvas(256, 24, PAPER)
    done = step==13
    n = min(12,step)
    tint = MINT if done else INDIGO
    if done:
        ui.icon('again',7,12,tint)
        ui.label(19,12,'点击回看',11.5,tint,630,'left')
    elif step == 0:
        ui.label(0,12,'纯噪声',12,tint,650,'left')
    else:
        ui.label(0,12,'降噪',11.8,tint,590,'left')
        ui.label(30,12,f'{n:02}/12',12,tint,590,'left','consolab.ttf')
    ui.line([(78,12),(246,12)],'#D6DCEC',2.2)
    if n: ui.line([(78,12),(78+n*14,12)],tint,2.2)
    for i in range(13):
        x=78+14*i
        ui.dot(x,12,5.3 if i==n else 3.1,tint if i<=n else '#CDD3E6')
        if i==n:ui.dot(x,12,2.45,WHITE)
    return ui.done('状态 已完成' if done else f'状态 降噪 {n}')


def mode(k):
    ui.canvas(172,42,PAPER)
    ui.box((2,2,170,40),10,INDIGO if k!=3 else MINT)
    if k==2:
        _star(48,21.7,2.15,WHITE)
        _star(55,15.6,1.04,"#B6F4F1")
        ui.label(98,21,'生成头像',14.5,WHITE,645)
    else:
        ui.icon(['pause','play',None,'again'][k],43,21,WHITE)
        ui.label(97,21,['暂停降噪','继续降噪','','返回成图'][k],14.5,WHITE,645)
    return ui.done(['正在降噪','暂停查看','生成新图','回看过程'][k])


def hint(k):
    ui.canvas(172,26,PAPER)
    for i,(key,label) in enumerate([
        [('P','暂停'),('→','单步')],
        [('P','继续'),('→','单步')],
        [('空格','生成'),('S','种子')],
        [('←','上一步'),('→','下一步')]][k]):
        left=2+88*i
        w=32 if key=='空格' else 21
        ui.box((left,4,left+w,22),4,WHITE,RULE,.85)
        ui.label(left+w/2,13,key,10.8 if w==32 else 12,SUB,600)
        ui.label(left+w+6,13,label,11.6,SUB,490,'left')
    return ui.done('操作提示 '+str(k))


def build(hair_colors, eye_colors):
    """Create one backdrop and three groups of native Scratch bitmap stamps."""
    return (_background(hair_colors, eye_colors), [_digit(i) for i in range(10)],
            _selection(), [_progress(i) for i in range(14)])


if __name__ == "__main__":
    bg, digits, ring, progress = build(
        ["#3C375C", "#974D40", "#FAC15F", "#E67C97", "#A49EF3"],
        ["#4A7BDC", "#33B89A", "#8660D9", "#E8993C", "#DF5982"],
    )

    def load(costume):
        return Image.open(io.BytesIO(assets[costume["md5ext"]])).convert("RGBA")

    frame = load(bg)

    def stamp(costume, centre):
        item = load(costume)
        anchor = tuple(c*2 - size//2 for c, size in zip(centre, item.size))
        frame.alpha_composite(item, anchor)

    for centre, ch in zip(DIGIT_CENTRES, "061745"):
        stamp(digits[int(ch)], centre)
    stamp(ring, (SWATCH_X[0], HAIR_Y))
    stamp(ring, (SWATCH_X[2], EYE_Y))
    stamp(progress[5], PROGRESS_CENTRE)
    frame.resize((480, 360), Image.Resampling.LANCZOS).save(Path(__file__).with_name("panel_preview.png"))
