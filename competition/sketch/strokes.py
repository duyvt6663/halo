"""Freehand-looking pen strokes for the four sketch gestures, drawn with Pillow.

Each gesture is generated from the edit it stands for, so a training label is exact:
- arrow: move a layer so its center lands at the arrow's head;
- box: resize a layer to fit a drawn rectangle, centered in it;
- cross or scribble: remove a layer;
- swap: a two-headed arc between two layers exchanges their centers.
"""

import math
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


def swap(draw, first, second, color, width, rng: Random) -> None:
    """A two-headed arc between two layer centers, ending short of each."""
    shorten = 0.18
    a = (first[0] + (second[0] - first[0]) * shorten, first[1] + (second[1] - first[1]) * shorten)
    b = (second[0] + (first[0] - second[0]) * shorten, second[1] + (first[1] - second[1]) * shorten)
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
