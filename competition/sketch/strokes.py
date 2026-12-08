"""Freehand-looking pen strokes for the four sketch gestures, drawn with Pillow.

Each gesture is generated from the edit it stands for, so a training label is exact:
- arrow: move a layer so its center lands at the arrow's head;
- box: resize a layer to fit a drawn rectangle, centered in it;
- cross or scribble: remove a layer;
- swap: a two-headed arc between two layers exchanges their centers.
"""

import json
import math
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

PENS = ("#e0262f", "#1d5bd8", "#111111", "#13914a", "#c2187a", "#f08a00")


def _wobble(points: list[tuple[float, float]], rng: Random, amount: float) -> list[tuple[float, float]]:
    """Low-frequency hand tremor: a smooth random offset along the path."""
    count = len(points)
    phases = [rng.uniform(0, math.tau) for _ in range(3)]
    freqs = [rng.uniform(0.5, 1.5), rng.uniform(1.5, 3.5), rng.uniform(4, 7)]
    weights = [1.0, 0.45, 0.15]
    out = []
    for index, (x, y) in enumerate(points):
        t = index / max(1, count - 1)
        dx = sum(w * math.sin(math.tau * f * t + p) for w, f, p in zip(weights, freqs, phases, strict=True))
        dy = sum(w * math.cos(math.tau * f * t + p * 1.3) for w, f, p in zip(weights, freqs, phases, strict=True))
        out.append((x + amount * dx, y + amount * dy))
    return out


def _line(start, end, steps=40):
    return [
        (start[0] + (end[0] - start[0]) * i / steps, start[1] + (end[1] - start[1]) * i / steps)
        for i in range(steps + 1)
    ]


def _curve(start, end, bend: float, steps=48):
    """A quadratic curve from start to end that bows sideways by bend times its length."""
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    dx, dy = end[0] - start[0], end[1] - start[1]
    cx, cy = mx - dy * bend, my + dx * bend
    return [
        (
            (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * cx + t * t * end[0],
            (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * cy + t * t * end[1],
        )
        for t in (i / steps for i in range(steps + 1))
    ]


def _stroke(draw: ImageDraw.ImageDraw, points, color, width, rng: Random) -> None:
    """Draw a polyline with slowly varying pressure and round joins."""
    pressure = rng.uniform(0.75, 1.0)
    for (x1, y1), (x2, y2) in zip(points, points[1:], strict=False):
        pressure = min(1.15, max(0.6, pressure + rng.uniform(-0.06, 0.06)))
        w = max(2, round(width * pressure))
        draw.line([(x1, y1), (x2, y2)], fill=color, width=w)
        draw.ellipse([x2 - w / 2, y2 - w / 2, x2 + w / 2, y2 + w / 2], fill=color)


def _head(draw, tip, previous, color, width, rng: Random) -> None:
    angle = math.atan2(tip[1] - previous[1], tip[0] - previous[0])
    size = width * rng.uniform(3.0, 4.5)
    for side in (-1, 1):
        spread = math.radians(rng.uniform(24, 38)) * side
        end = (tip[0] - size * math.cos(angle + spread), tip[1] - size * math.sin(angle + spread))
        _stroke(draw, _wobble(_line(tip, end, 8), rng, width * 0.15), color, width, rng)


def arrow(draw, start, end, color, width, rng: Random) -> None:
    path = _wobble(_curve(start, end, rng.uniform(-0.18, 0.18)), rng, width * rng.uniform(0.4, 1.0))
    path[-1] = end
    _stroke(draw, path, color, width, rng)
    _head(draw, end, path[-6], color, width, rng)


def box(draw, rect, color, width, rng: Random, jitter_widths: float = 1.2) -> None:
    """A hand-drawn rectangle: four slightly bent sides, corners that overshoot or fall short by up to jitter_widths
    pen widths (1.2 in generator v1; v2 draws 0.5, since larger jitter left some boxes unreadable, E09)."""
    x0, y0, x1, y1 = rect
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    jitter = width * jitter_widths
    corners = [(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)) for x, y in corners]
    path = []
    for a, b in zip(corners, corners[1:], strict=False):
        path += _curve(a, b, rng.uniform(-0.03, 0.03), 18)
    overshoot = rng.uniform(-0.04, 0.08)
    if overshoot > 0:
        path += _line(path[-1], (path[-1][0] + (x1 - x0) * overshoot, path[-1][1]), 6)
    _stroke(draw, _wobble(path, rng, width * 0.35), color, width, rng)


def lasso(draw, rect, color, width, rng: Random) -> None:
    """A loose loop around a rectangle, starting anywhere and closing imperfectly."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 * rng.uniform(1.12, 1.3), (y1 - y0) / 2 * rng.uniform(1.12, 1.35)
    start = rng.uniform(0, math.tau)
    sweep = math.tau * rng.uniform(1.0, 1.12)
    path = [
        (cx + rx * math.cos(start + sweep * i / 64), cy + ry * math.sin(start + sweep * i / 64)) for i in range(65)
    ]
    _stroke(draw, _wobble(path, rng, width * 0.8), color, width, rng)


def cross(draw, rect, color, width, rng: Random) -> None:
    x0, y0, x1, y1 = rect
    inset_x, inset_y = (x1 - x0) * rng.uniform(0.05, 0.25), (y1 - y0) * rng.uniform(0.05, 0.25)
    if rng.random() < 0.35:
        # A zigzag scribble across the layer instead of an X.
        rows = rng.randint(3, 5)
        path = []
        for row in range(rows + 1):
            y = y0 + inset_y + (y1 - y0 - 2 * inset_y) * row / rows
            x = x0 + inset_x if row % 2 == 0 else x1 - inset_x
            path.append((x, y))
        smooth = []
        for a, b in zip(path, path[1:], strict=False):
            smooth += _line(a, b, 10)
        _stroke(draw, _wobble(smooth, rng, width * 0.5), color, width, rng)
        return
    for a, b in (
        ((x0 + inset_x, y0 + inset_y), (x1 - inset_x, y1 - inset_y)),
        ((x1 - inset_x, y0 + inset_y), (x0 + inset_x, y1 - inset_y)),
    ):
        _stroke(draw, _wobble(_line(a, b), rng, width * 0.5), color, width, rng)


def swap_ends(first, second, boxes=None, shorten: float = 0.18):
    """Where a swap arrow's two heads go: from each layer's center toward the other's, short of the center by
    shorten (0.18) of the distance between the centers, but never past 0.6 of the way to the edge of the layer's own
    box. Without that bound (before 9 December 2026) the heads of a swap between two small layers far apart landed
    off both layers, often on others: 22 of eval-v1-api2's 31 swaps had a head off its layer."""
    dx, dy = second[0] - first[0], second[1] - first[1]
    cuts = [shorten, shorten]
    if boxes is not None:
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            # the fraction of (dx, dy) at which the ray from this layer's center leaves its box
            exit_x = (x1 - x0) / 2 / abs(dx) if dx else math.inf
            exit_y = (y1 - y0) / 2 / abs(dy) if dy else math.inf
            cuts[i] = min(shorten, 0.6 * min(exit_x, exit_y))
    a = (first[0] + dx * cuts[0], first[1] + dy * cuts[0])
    b = (second[0] - dx * cuts[1], second[1] - dy * cuts[1])
    return a, b


def swap(draw, first, second, color, width, rng: Random, boxes=None) -> None:
    """A two-headed arc between two layer centers, its heads short of each center but on its layer (swap_ends;
    boxes are the two layers' boxes, first's then second's)."""
    a, b = swap_ends(first, second, boxes)
    path = _wobble(_curve(a, b, rng.choice((-1, 1)) * rng.uniform(0.2, 0.35)), rng, width * 0.6)
    path[0], path[-1] = a, b
    _stroke(draw, path, color, width, rng)
    _head(draw, b, path[-6], color, width, rng)
    _head(draw, a, path[5], color, width, rng)


def pen(rng: Random, canvas: int) -> tuple[str, int]:
    return rng.choice(PENS), max(3, round(canvas * rng.uniform(0.006, 0.011)))


def overlay(size: tuple[int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    return layer, ImageDraw.Draw(layer)


# Generator v3: messier, more human pen marks. Each still stands for an exact edit.

_FONTS: dict | None = None


def _fonts() -> dict:
    """Single-stroke Hershey glyphs (futural, scripts) for lowercase letters, digits and a few signs, taken from the
    Hershey-Fonts package (MIT): each character is [advance, strokes] in font units, cap line -12, base line 9."""
    global _FONTS  # noqa: PLW0603
    if _FONTS is None:
        _FONTS = json.loads(Path(__file__).with_name("hershey.json").read_text(encoding="utf-8"))
    return _FONTS


def _dense(points, step: float = 4.0) -> list[tuple[float, float]]:
    out = [points[0]]
    for a, b in zip(points, points[1:], strict=False):
        n = max(1, int(math.dist(a, b) / step))
        out += _line(a, b, n)[1:]
    return out


def hand(draw, path, color, width, rng: Random) -> None:
    """Draw a path the way a hand does: mostly in one go, sometimes lifted halfway and restarted a little off, sometimes
    traced twice."""
    roll = rng.random()
    if roll < 0.2 and len(path) > 12:
        cut = rng.randint(len(path) // 3, 2 * len(path) // 3)
        dx, dy = rng.uniform(-1, 1) * width, rng.uniform(-1, 1) * width
        _stroke(draw, path[: cut + 2], color, width, rng)
        _stroke(draw, [(x + dx, y + dy) for x, y in path[max(0, cut - 2) :]], color, width, rng)
    elif roll < 0.32:
        _stroke(draw, path, color, width, rng)
        _stroke(draw, _wobble(path, rng, width * 0.5), color, max(2, width - 1), rng)
    else:
        _stroke(draw, path, color, width, rng)


def _any_head(draw, tip, previous, color, width, rng: Random) -> None:
    """An open V head, a one-sided head, or a closed triangle."""
    style = rng.choices(("v", "half", "triangle"), weights=(6, 2, 2))[0]
    if style == "v":
        _head(draw, tip, previous, color, width, rng)
        return
    angle = math.atan2(tip[1] - previous[1], tip[0] - previous[0])
    size = width * rng.uniform(3.0, 4.5)
    spread = math.radians(rng.uniform(24, 36))
    ends = [(tip[0] - size * math.cos(angle + s), tip[1] - size * math.sin(angle + s)) for s in (-spread, spread)]
    if style == "half":
        end = rng.choice(ends)
        _stroke(draw, _wobble(_line(tip, end, 8), rng, width * 0.15), color, width, rng)
        return
    outline = [tip, ends[0], ends[1], tip]
    _stroke(draw, _wobble(_dense(outline, 2.0), rng, width * 0.12), color, width, rng)


def arrow_v3(draw, start, end, color, width, rng: Random, bend: float | None = None) -> None:
    """A straight or strongly curved arrow from start to end, with a varied head."""
    bend = rng.uniform(-0.18, 0.18) if bend is None else bend
    path = _wobble(_curve(start, end, bend), rng, width * rng.uniform(0.4, 1.0))
    path[-1] = end
    hand(draw, path, color, width, rng)
    _any_head(draw, end, path[-6], color, width, rng)


def lasso_path(
    rect, rng: Random, scale: tuple[float, float] | None = None
) -> tuple[list[tuple[float, float]], float, float]:
    """A loose loop around rect; returns the path and its two radii. scale bounds both radii as multiples of rect's
    half sides (v4's group circles pass a wider range, so the whole of every corner layer is inside)."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if scale is None:
        rx, ry = (x1 - x0) / 2 * rng.uniform(1.15, 1.35) + 6, (y1 - y0) / 2 * rng.uniform(1.15, 1.4) + 6
    else:
        rx, ry = (x1 - x0) / 2 * rng.uniform(*scale) + 6, (y1 - y0) / 2 * rng.uniform(*scale) + 6
    start = rng.uniform(0, math.tau)
    sweep = math.tau * rng.uniform(1.0, 1.15)
    path = [
        (cx + rx * math.cos(start + sweep * i / 72), cy + ry * math.sin(start + sweep * i / 72)) for i in range(73)
    ]
    return path, rx, ry


def circle(draw, rect, color, width, rng: Random, scale: tuple[float, float] | None = None) -> tuple[float, float]:
    path, rx, ry = lasso_path(rect, rng, scale)
    hand(draw, _wobble(path, rng, width * 0.8), color, width, rng)
    return rx, ry


def brackets(draw, rect, color, width, rng: Random) -> None:
    """Corner marks: an L at each corner of the new size (or at two opposite corners), or square brackets on the short
    ends of a thin layer, instead of a full box."""
    x0, y0, x1, y1 = rect
    jitter = width * 0.5
    w, h = x1 - x0, y1 - y0
    if w > 3 * h or h > 3 * w:  # a thin layer, a line of text say: square brackets on its two short ends
        arm = min(w, h) * rng.uniform(0.3, 0.6) + width
        if w >= h:
            ends = [
                [(x0 + arm, y0), (x0, y0), (x0, y1), (x0 + arm, y1)],
                [(x1 - arm, y0), (x1, y0), (x1, y1), (x1 - arm, y1)],
            ]
        else:
            ends = [
                [(x0, y0 + arm), (x0, y0), (x1, y0), (x1, y0 + arm)],
                [(x0, y1 - arm), (x0, y1), (x1, y1), (x1, y1 - arm)],
            ]
        for points in ends:
            points = [(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)) for x, y in points]
            _stroke(draw, _wobble(_dense(points, 3.0), rng, width * 0.25), color, width, rng)
        return
    arm_x, arm_y = w * rng.uniform(0.18, 0.3), h * rng.uniform(0.18, 0.3)
    corners = [((x0, y0), 1, 1), ((x1, y0), -1, 1), ((x1, y1), -1, -1), ((x0, y1), 1, -1)]
    if rng.random() < 0.35:
        corners = [corners[0], corners[2]] if rng.random() < 0.5 else [corners[1], corners[3]]
    for (cx, cy), sx, sy in corners:
        cx, cy = cx + rng.uniform(-jitter, jitter), cy + rng.uniform(-jitter, jitter)
        path = _line((cx, cy + sy * arm_y), (cx, cy), 10) + _line((cx, cy), (cx + sx * arm_x, cy), 10)[1:]
        _stroke(draw, _wobble(path, rng, width * 0.25), color, width, rng)


def strike(draw, rect, color, width, rng: Random) -> None:
    """One or two lines through the layer, a little past its edges."""
    x0, y0, x1, y1 = rect
    over = (x1 - x0) * rng.uniform(0.0, 0.1)
    tilt = (y1 - y0) * rng.uniform(-0.35, 0.35)
    my = (y0 + y1) / 2 + (y1 - y0) * rng.uniform(-0.15, 0.15)
    lines = 2 if rng.random() < 0.35 else 1
    gap = max(width * 2.5, (y1 - y0) * 0.08)
    for k in range(lines):
        dy = (k - (lines - 1) / 2) * gap
        a, b = (x0 - over, my - tilt / 2 + dy), (x1 + over, my + tilt / 2 + dy)
        hand(draw, _wobble(_line(a, b), rng, width * 0.5), color, width, rng)


def scribble(draw, rect, color, width, rng: Random) -> None:
    """A dense back-and-forth scribble that blacks the layer out."""
    x0, y0, x1, y1 = rect
    ix, iy = (x1 - x0) * rng.uniform(0.03, 0.12), (y1 - y0) * rng.uniform(0.03, 0.12)
    rows = rng.randint(7, 14)
    path = []
    for row in range(rows + 1):
        y = y0 + iy + (y1 - y0 - 2 * iy) * row / rows + rng.uniform(-1, 1) * width
        x = x0 + ix + rng.uniform(-1, 1) * width if row % 2 == 0 else x1 - ix + rng.uniform(-1, 1) * width
        path.append((x, y))
    _stroke(draw, _wobble(_dense(path, 6.0), rng, width * 0.7), color, width, rng)


def text_width(text: str, height: float, font: str) -> float:
    glyphs = _fonts()[font]
    return sum(8 if ch == " " else glyphs[ch][0] for ch in text) * height / 21


def write(draw, text: str, origin, height: float, color, width, rng: Random, font: str) -> None:
    """Handwritten text with its top-left corner at origin: single-stroke glyphs with a little slant, tilt, size and
    baseline jitter."""
    glyphs = _fonts()[font]
    scale = height / 21
    slant, tilt = rng.uniform(-0.25, 0.08), rng.uniform(-0.1, 0.1)
    pen = max(2, round(width * 0.75))
    cursor = 0.0
    for ch in text:
        if ch == " ":
            cursor += 8
            continue
        advance, parts = glyphs[ch]
        lift = rng.uniform(-1.2, 1.2)
        size = rng.uniform(0.92, 1.08)
        for part in parts:
            points = []
            for gx, gy in part:
                u, v = (cursor + gx * size + slant * gy) * scale, (gy * size + 12 + lift) * scale
                points.append((origin[0] + u * math.cos(tilt) - v * math.sin(tilt),
                               origin[1] + u * math.sin(tilt) + v * math.cos(tilt)))  # fmt: skip
            if len(points) == 1:
                points = points * 2
            _stroke(draw, _wobble(_dense(points, 3.0), rng, pen * 0.15), color, pen, rng)
        cursor += advance * rng.uniform(0.95, 1.1)


# Generator v6: the action signs people draw beside a layer or at an arrow's other end (grammar.py).


def firm_head(draw, tip, previous, length: float, color, width, rng: Random) -> None:
    """A two-sided head at tip, pointing away from previous: both barbs, opening 40 to 60 degrees, each 25% to 35% of
    the arrow's length and at least 2.5 pen widths (generator v6, whose short arrows read as hooks with _any_head)."""
    angle = math.atan2(tip[1] - previous[1], tip[0] - previous[0])
    size = max(2.5 * width, rng.uniform(0.25, 0.35) * length)
    half = math.radians(rng.uniform(20, 30))
    for side in (-1, 1):
        spread = (half + math.radians(rng.uniform(-2, 2))) * side
        end = (tip[0] - size * math.cos(angle + spread), tip[1] - size * math.sin(angle + spread))
        _stroke(draw, _wobble(_line(tip, end, 8), rng, width * 0.1), color, width, rng)


def _shaft(start, end, bend: float, rng: Random, width) -> list[tuple[float, float]]:
    """A nearly straight shaft: bend capped at 0.1 of its length, a little tremor, exact ends."""
    path = _wobble(_curve(start, end, max(-0.1, min(0.1, bend))), rng, width * 0.3)
    path[0], path[-1] = start, end
    return path


def _aim(path, length: float):
    """A point on path about a fifth of the arrow back from its end, so the head follows the shaft, not its tremor."""
    for point in reversed(path[:-1]):
        if math.dist(point, path[-1]) >= 0.2 * length:
            return point
    return path[0]


def firm_arrow(draw, start, end, color, width, rng: Random, bend: float = 0.0) -> None:
    """Generator v6's arrow: a nearly straight shaft and a two-sided head (firm_head)."""
    length = math.dist(start, end)
    path = _shaft(start, end, bend, rng, width)
    hand(draw, path, color, width, rng)
    firm_head(draw, end, _aim(path, length), length, color, width, rng)


def double_arrow(draw, a, b, color, width, rng: Random, bend: float = 0.0) -> None:
    """A two-headed arrow from a to b, its heads exactly at a and b (strokes.swap shortens toward two centers)."""
    length = math.dist(a, b)
    path = _shaft(a, b, bend, rng, width)
    hand(draw, path, color, width, rng)
    firm_head(draw, b, _aim(path, length), length * 0.6, color, width, rng)
    firm_head(draw, a, _aim(path[::-1], length), length * 0.6, color, width, rng)


def x_mark(draw, rect, color, width, rng: Random) -> None:
    """A small hand-drawn X or ✗ (the second stroke longer and bowed) filling rect."""
    x0, y0, x1, y1 = rect
    if rng.random() < 0.5:
        first = ((x0, y0), (x1, y1))
        second = ((x1, y0), (x0, y1))
    else:  # a ballot ✗: a short stroke down to the right, a long one up to the right
        first = ((x0 + (x1 - x0) * 0.15, y0 + (y1 - y0) * 0.35), (x1 - (x1 - x0) * 0.2, y1))
        second = ((x1, y0 - (y1 - y0) * 0.1), (x0, y1 - (y1 - y0) * 0.05))
    for a, b in (first, second):
        _stroke(draw, _wobble(_curve(a, b, rng.uniform(-0.12, 0.12), 16), rng, width * 0.3), color, width, rng)


def updown(draw, rect, up: bool, color, width, rng: Random) -> None:
    """A short vertical arrow (↑ or ↓) filling rect, written before a size."""
    x0, y0, x1, y1 = rect
    cx = (x0 + x1) / 2 + rng.uniform(-0.1, 0.1) * (x1 - x0)
    top, bottom = (cx, y0), (cx + rng.uniform(-0.08, 0.08) * (x1 - x0), y1)
    tail, tip = (bottom, top) if up else (top, bottom)
    pen = max(2, round(width * 0.75))
    _stroke(draw, _wobble(_line(tail, tip, 12), rng, pen * 0.2), color, pen, rng)
    angle = math.atan2(tip[1] - tail[1], tip[0] - tail[0])
    size = (y1 - y0) * rng.uniform(0.35, 0.45)
    for side in (-1, 1):
        spread = math.radians(rng.uniform(32, 45)) * side
        end = (tip[0] - size * math.cos(angle + spread), tip[1] - size * math.sin(angle + spread))
        _stroke(draw, _wobble(_line(tip, end, 6), rng, pen * 0.1), color, pen, rng)


def dot(draw, rect, color, width, rng: Random) -> None:
    """A swatch dot: a filled, slightly lopsided blob in color, gone over with the pen."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    phase = rng.uniform(0, math.tau)
    outline = [
        (
            cx + rx * (1 + 0.08 * math.sin(3 * t + phase)) * math.cos(t),
            cy + ry * (1 + 0.08 * math.cos(2 * t + phase)) * math.sin(t),
        )
        for t in (math.tau * i / 40 for i in range(40))
    ]
    draw.polygon(outline, fill=color)
    _stroke(draw, _wobble(outline + outline[:2], rng, width * 0.2), color, max(2, width - 1), rng)


def slanted_box(draw, rect, color, width, rng: Random) -> None:
    """Italic drawn as a picture: a parallelogram leaning right, hatched with slanted lines, filling rect."""
    x0, y0, x1, y1 = rect
    lean = (x1 - x0) * rng.uniform(0.22, 0.32)
    corners = [(x0 + lean, y0), (x1, y0), (x1 - lean, y1), (x0, y1), (x0 + lean, y0)]
    jitter = width * 0.4
    corners = [(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)) for x, y in corners]
    _stroke(draw, _wobble(_dense(corners, 3.0), rng, width * 0.2), color, width, rng)
    lines = rng.randint(3, 6)
    for k in range(1, lines + 1):
        t = k / (lines + 1)
        top = (x0 + lean + (x1 - x0 - lean) * t - lean * 0.1, y0 + width)
        bottom = (x0 + (x1 - x0 - lean) * t + lean * 0.1, y1 - width)
        _stroke(draw, _wobble(_line(top, bottom, 8), rng, width * 0.2), color, max(2, width - 1), rng)


def align_icon(draw, rect, align: str, color, width, rng: Random) -> None:
    """Alignment drawn as a toolbar icon: three or four short lines of varied length set flush left, centred or
    flush right in rect."""
    x0, y0, x1, y1 = rect
    rows = rng.choice((3, 4))
    for k in range(rows):
        y = y0 + (y1 - y0) * (k + 0.5) / rows
        length = (x1 - x0) * (1.0 if k % 2 == 0 else rng.uniform(0.5, 0.7))
        a = {"left": x0, "center": (x0 + x1 - length) / 2, "right": x1 - length}[align]
        _stroke(draw, _wobble(_line((a, y), (a + length, y + rng.uniform(-0.5, 0.5) * width), 10), rng, width * 0.2),
                color, width, rng)  # fmt: skip
