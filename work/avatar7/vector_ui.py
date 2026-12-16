"""Build native SVG costumes in Scratch stage coordinates.

All glyphs are converted to absolute outlines at build time. Scratch never
needs to fetch fonts or resolve text layout, external references or CSS.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

from PIL import ImageColor, ImageFont
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

from blocks import assets


S = 6  # Historical scale of the text measurement API.
blue, ink, sub, border = "#3056CE", "#192B44", "#51637A", "#D6E0ED"
pale, bg, white, gray = "#E6EEFF", "#F3F6FB", "#FFFFFF", "#9BABC1"
mint, navy = "#058D73", "#183997"


def _filename(family):
    return str(Path("C:/Windows/Fonts") /
               ("NotoSansSC-VF.ttf" if family == "sans" else family))


@lru_cache(None)
def font(size, weight=500, family="sans"):
    """Return a Pillow face for legacy text-length measurements at 6×."""
    face = ImageFont.truetype(_filename(family), max(1, round(size * S)))
    if family == "sans":
        face.set_variation_by_axes([weight])
    return face


def _num(v):
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _point(x, y):
    return f"{_num(x)} {_num(y)}"


def _paint(key, c):
    if c is None or c == "none":
        return f'{key}="none"'
    if isinstance(c, str):
        rgba = ImageColor.getrgb(c)
    elif isinstance(c, int):
        rgba = c.to_bytes(3, "big")
    else:
        rgba = c
    color = bytes(rgba[:3]).hex()
    opacity = ""
    if len(rgba) == 4 and rgba[3] != 255:
        opacity = f' {key}-opacity="{_num(rgba[3]/255)}"'
    return f'{key}="#{color}"{opacity}'


def _style(fill=None, stroke=None, width=1, ends=True):
    attrs = _paint("fill", fill)
    if stroke is not None and width > 0:
        cap = "round" if ends else "butt"
        attrs += (f' {_paint("stroke", stroke)} stroke-width="{_num(width)}"'
                  f' stroke-linecap="{cap}" stroke-linejoin="round"')
    return attrs


def _path(data, fill=None, stroke=None, width=1, ends=True):
    if data:
        _elements.append(f'<path d="{data}" {_style(fill, stroke, width, ends)}/>')


def canvas(w, h, c=None):
    global _size, _elements, _swatches
    if w <= 0 or h <= 0:
        raise ValueError("The SVG viewport must have a positive size")
    _size, _elements, _swatches = (w, h), [], {}
    if c is not None:
        rect((0, 0, w, h), c)


def done(name, crop=None):
    w, h = _size
    content="".join(_elements)
    if crop:
        x,y,w,h=crop
        assert 2*x+w==_size[0] and 2*y+h==_size[1]
        content=f'<g transform="translate(-{x} -{y})">'+content+'</g>'
    header = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_num(w)}" '
              f'height="{_num(h)}" viewBox="0 0 {_point(w, h)}">')
    data = (header + content + "</svg>").encode("utf8")
    md = hashlib.md5(data).hexdigest()
    assets[md + ".svg"] = data
    return dict(name=name, assetId=md, md5ext=md + ".svg", bitmapResolution=1,
                dataFormat="svg", rotationCenterX=w / 2, rotationCenterY=h / 2)


def box(coords, r, f, outline=None, w=1):
    x, y, x1, y1 = coords
    # Match Pillow's inclusive outline by insetting the SVG stroke.
    inset = w / 2 if outline is not None else 0
    wid, ht = x1 - x - 2 * inset, y1 - y - 2 * inset
    radius = max(0, min(r - inset, wid / 2, ht / 2))
    if wid > 0 and ht > 0:
        _elements.append(
            f'<rect x="{_num(x+inset)}" y="{_num(y+inset)}" width="{_num(wid)}" '
            f'height="{_num(ht)}" rx="{_num(radius)}" ry="{_num(radius)}" '
            f'{_style(f, outline, w)}/>')


def rect(coords, c):
    box(coords, 0, c)


def polygon(points, c):
    data = "L".join(_point(x, y) for x, y in points)
    if data:
        _path("M" + data + "Z", c)


def dot(x, y, r, c, fill=True, w=1):
    if fill:
        _swatches[pts((x, y))] = c
    radius = r if fill else r - w / 2
    if radius > 0:
        style = _style(c) if fill else _style(None, c, w)
        _elements.append(f'<circle cx="{_num(x)}" cy="{_num(y)}" '
                         f'r="{_num(radius)}" {style}/>')


def line(p, c, w=1, ends=True):
    data = "L".join(_point(x, y) for x, y in p)
    if data:
        _path("M" + data, None, c, w, ends)


def _arc(x, y, rx, ry, a, b):
    """Return start point and absolute SVG elliptical arcs, clockwise."""
    def point(t):
        t = math.radians(t)
        return _point(x + rx * math.cos(t), y + ry * math.sin(t))

    while b < a:
        b += 360
    start = point(a)
    arcs = []
    while a < b:
        a = min(a + 180, b)
        arcs.append(f"A{_point(rx, ry)} 0 0 1 {point(a)}")
    return start, "".join(arcs)


def arc(x, y, r, a, b, c, w=1.6):
    start, arcs = _arc(x, y, r, r, a, b)
    _path("M" + start + arcs, None, c, w)


def pieslice(coords, start, end, c):
    x0, y0, x1, y1 = coords
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    first, arcs = _arc(x, y, x - x0, y - y0, start, end)
    _path("M" + _point(x, y) + "L" + first + arcs + "Z", c)


class _GlyphPen(BasePen):
    """Expand TrueType composites, implied points and quadratic segments."""
    def __init__(self, glyphs):
        super().__init__(glyphs)
        self.commands = []

    def _moveTo(self, p):
        self.commands.append(("M", (p,)))

    def _lineTo(self, p):
        self.commands.append(("L", (p,)))

    def _curveToOne(self, a, b, c):
        self.commands.append(("C", (a, b, c)))

    def _qCurveToOne(self, a, b):
        self.commands.append(("Q", (a, b)))

    def _closePath(self):
        self.commands.append(("Z", ()))


@lru_cache(None)
def _face(family):
    face = TTFont(_filename(family), fontNumber=0, lazy=True)
    return face, face.getBestCmap(), face["head"].unitsPerEm


@lru_cache(None)
def _glyphs(family, weight):
    face = _face(family)[0]
    location = {"wght": weight} if "fvar" in face else None
    return face.getGlyphSet(location=location)


@lru_cache(None)
def _glyph(family, weight, ch):
    _, cmap, upm = _face(family)
    name = cmap.get(ord(ch))
    if name is None:
        # Mathematical subscripts such as z₀ are absent from Noto Sans SC.
        # Resolve their actual contours at build time just like the main font.
        for fallback in ("sans", "seguisb.ttf" if weight > 560 else "segoeui.ttf",
                         "seguisym.ttf", "consola.ttf"):
            if ord(ch) in _face(fallback)[1]:
                return _glyph(fallback, weight, ch)
        raise ValueError(f"The build font lacks a glyph for {ch!r} (U+{ord(ch):04X})")
    glyphs = _glyphs(family, weight)
    pen = _GlyphPen(glyphs)
    glyphs[name].draw(pen)
    return pen.commands, upm


def label(x, y, txt, size=13, c=ink, w=500, align="center", fam="sans"):
    """Place one line of outlined glyphs, vertically centred on visible ink."""
    text = str(txt)
    if not text.strip():
        return
    face = font(size, w, fam)
    width = face.getlength(text) / S
    offset = {"left": 0, "center": width / 2, "right": width}[align]
    # Use the same kerning and advances as callers' measurements. Curves
    # remain fully vectorial at the nominal font size.
    paths = []
    ymin, ymax = math.inf, -math.inf
    for i, ch in enumerate(text):
        cmds, upm = _glyph(fam, w, ch)
        if not cmds:
            continue
        tx = x - offset + (face.getlength(text[:i+1]) - face.getlength(ch)) / S
        scale = size / upm
        for op, points in cmds:
            coords = [(tx + a * scale, -b * scale) for a, b in points]
            for _, v in coords:
                ymin, ymax = min(ymin, v), max(ymax, v)
            paths.append((op, coords))
    if paths:
        ty = y - (ymin + ymax) / 2
        _path("".join(op + " ".join(_point(a, b + ty) for a, b in coords)
                      for op, coords in paths), c)


def icon(kind, x, y, c):
    def stroke(*p, w=1.7):
        line([(x + a, y + b) for a, b in p], c, w)

    if kind == "play":
        polygon([(x-4.2, y-6.2), (x+6, y), (x-4.2, y+6.2)], c)
    elif kind == "pause":
        for a in (-3, 3):
            box((x+a-1.4, y-5.8, x+a+1.4, y+5.8), .7, c)
    elif kind == "again":
        arc(x, y, 6, -138, 177, c, 1.75)
        stroke((-5, -7), (-5, -3), (-1, -3))
    elif kind == "graph":
        for a, h in [(-5, 6), (0, 12), (5, 9)]:
            box((x+a-1.35, y+6-h, x+a+1.35, y+6), .75, c)
    elif kind == "pen":
        stroke((-6, 6), (-5, 2), (3, -6), (6, -3), (-2, 5), (-6, 6), w=1.5)
        stroke((1, -4), (4, -1), w=1.4)
    elif kind == "delete":
        stroke((-6, -4), (6, -4), w=1.5)
        stroke((-2, -6.3), (2, -6.3), w=1.5)
        stroke((-4.7, -3.6), (-4.1, 6), (4.1, 6), (4.7, -3.6), w=1.5)
        for a in (-1.4, 1.4):
            stroke((a, -1), (a, 3), w=1.2)
    elif kind == "sample":
        ts = [i * math.pi / 90 for i in range(181)]
        line([(x+7.6*math.sin(t), y-6.7*math.sin(2*t)) for t in ts], c, 1.55)
    elif kind == "prev":
        stroke((2, -4), (-2, 0), (2, 4))
    elif kind == "next":
        stroke((-2, -4), (2, 0), (-2, 4))
    elif kind in ("minus", "plus"):
        stroke((-5, 0), (5, 0))
        if kind == "plus":
            stroke((0, -5), (0, 5))


# Limited compatibility for the former panel's own swatch helpers. The
# getpixel call here is deliberately restricted to recorded circle centres.
def pts(coords):
    return tuple(x * S for x in coords)


class _Drawing:
    @staticmethod
    def rectangle(coords, fill):
        rect(tuple(x / S for x in coords), fill)

    @staticmethod
    def polygon(points, fill):
        polygon([(x / S, y / S) for x, y in points], fill)

    @staticmethod
    def pieslice(coords, start, end, fill):
        pieslice(tuple(x / S for x in coords), start, end, fill)

    @staticmethod
    def getpixel(coords):
        c = _swatches[tuple(coords)]
        if isinstance(c, int):
            return tuple(c.to_bytes(3, "big"))
        return ImageColor.getrgb(c) if isinstance(c, str) else c


d = im = _Drawing()
