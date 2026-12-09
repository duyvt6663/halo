"""Generator v6: a compositional mark grammar, a referent (which layer) plus an action (what to do with it).

On the first 19 requests drawn by a person (E16) the entry passed 19.3% against 84.2% on the same requests drawn by
the generator, and moved a layer in 9 of its 16 failures: it had learned that an arrow means move. The person pointed
at a layer and said what to do at the arrow's other end or beside it: an "X" with an arrow to the layer, "↓75%" by a
text, a hex code by a boxed text, a box with an arrow to a slanted hatched box for italic, short arrows pointing into a
picture from all sides to shrink it. So an arrow is read by what sits at both of its ends:

    ends of the arrow                                         meaning
    tail on a layer, head on an empty spot, nothing written   move by head minus tail (as generators 1 to 5)
    tail at a sign, head touching or pointing at a layer      the sign's action on that layer
    tail on a circle or box around a layer, head at a sign    the sign's action on that layer
    short arrows all around a layer, pointing in (out)        shrink (grow) it
    a head at each end, between two layers or circles         swap them

A referent is an arrow whose head touches or points at the layer, or a circle, box, corner brackets or underline on
it. An action is a sign at the arrow's other end, or beside the referent when there is no arrow (FORMS lists them):

    remove   "X", "delete", "del", "remove", "delete!", or a drawn cross or ✗
    resize   "75%", "↓75%", "↑150%", "x0.5", "2x", "-25%", "smaller", "bigger", ...; or 3 to 8 short arrows around the
             layer pointing in (shrink) or out (grow), with or without a size written by them
    color    a hex code ("#e53935"), a colour name, a filled dot or a scribbled swatch in the colour, or "this color"
             written in a pen of the colour
    style    "bold", "B", "italic", "ital", "CAPS", "ABC", "lower", "center", ...; a slanted hatched box (italic), a
             thick underline (bold), an alignment icon (lines set flush left, centred or flush right)
    move     a bare arrow from the layer to an empty spot; the same with "here" written at its head; an arrow from the
             layer to a box of its size drawn where it should go
    swap     both layers circled and joined by a two-headed arrow or a line, or a two-headed arrow between them, with or
             without "swap" written

Every form stands for one exact API 2 edit, laid out when it is sampled (so footprint() knows where its ink goes) and
drawn later. A noteless resize ("smaller", "bigger", or the short arrows with no size written) trains with a fixed
size, NOTELESS: 75% to shrink, 130% to grow, about the usual step. Under the grader's 12% size tolerance that passes a
reference from about 67% to 85% (shrink) or 116% to 148% (grow), so a test file can't score it fairly: evaluation
files (exact=True) leave noteless forms out and every resize they hold has its size written.

Not built: an arrow meant as content ("draw this arrow"). API 2 has no edit that adds a drawn shape; future work.
"""

import math
from random import Random

from PIL import ImageStat

from . import markup, strokes
from .scene import CLEAN, _box, _center, _crosses, _on_canvas, _xy, apply_ops, art_boxes, get_layer

ACTIONS = ("remove", "resize", "color", "style", "move", "swap")
LINKS = ("to", "from", None)  # the sign at the arrow's tail, at its head, or beside the referent with no arrow
LINK_WEIGHTS = (5, 2, 3)
REFS = {"to": (("arrow", 6), ("circle", 2.5), ("box", 1.5)), "from": (("circle", 6), ("box", 4)),
        None: (("circle", 4.5), ("box", 3), ("brackets", 1), ("underline", 1.5))}  # fmt: skip
REMOVE_SIGNS = (("X", 4), ("delete", 2), ("del", 2), ("remove", 1), ("delete!", 1), ("cross", 3))
PERCENTS = (50, 60, 70, 75, 80, 125, 130, 150, 175, 200)
FACTORS = {50: ("x0.5", "0.5x"), 75: ("x0.75",), 150: ("x1.5", "1.5x"), 200: ("2x", "x2")}
NOTELESS = {"shrink": 75, "grow": 130}
MIN_ARROW = 0.06  # of the long side: an arrow between a sign and its layer at least this long reads as an arrow
MIN_RAY = 0.03  # the short arrows around a layer that resize it
PEN_CONTRAST = 40.0  # CIE76: a v6 mark's pen is at least this far from the mean colour under it, when a pen is
SIZE_WORDS = {"shrink": ("smaller", "shrink", "smaller!"), "grow": ("bigger", "larger", "enlarge")}
COLORS = ("#e53935", "#1e88e5", "#43a047", "#fdd835", "#8e24aa", "#fb8c00", "#ec407a", "#00897b", "#3949ab",
          "#f4511e", "#6d4c41", "#111111")  # fmt: skip
STYLE_SIGNS = {
    "bold": (("bold", 3), ("B", 3), ("Bold", 1), ("thick underline", 3)),
    "italic": (("italic", 3), ("ital", 2), ("Italic", 1), ("slant", 4)),
    "upper": (("CAPS", 3), ("caps", 2), ("ALL CAPS", 1), ("ABC", 2), ("upper", 1)),
    "lower": (("lower", 3), ("lowercase", 2), ("abc", 2)),
    "align": (("note", 3), ("icon", 3)),
}
ALIGN_WORDS = {"left": ("left", "align left"), "center": ("center", "centre"), "right": ("right", "align right")}
HERE_NOTES = ("here", "here!", "move here", "put here")
SWAP_FORMS = (("circles and two-headed arrow", 4), ("circles and line", 2), ("two-headed arrow", 2))
SWAP_NOTES = ("swap", "swap!", "switch")
FORMS = {
    "remove": [s for s, _ in REMOVE_SIGNS],
    "resize": ["N%", "↓N%", "↑N%", "xF / Fx", "-N% / +N%", "smaller / bigger (noteless)", "short arrows in or out"],
    "color": ["hex code", "colour name", "dot", "swatch scribble", "this color in the colour's pen"],
    "style": [s for kind in STYLE_SIGNS.values() for s, _ in kind],
    "move": ["bare arrow", "arrow and here", "arrow to a target box"],
    "swap": [s for s, _ in SWAP_FORMS],
}


def _pick(rng: Random, pairs):
    return rng.choices([p for p, _ in pairs], weights=[w for _, w in pairs])[0]


def _long(scene: dict) -> float:
    return max(scene["width"], scene["height"])


def _blocked(scene: dict) -> list:
    """Boxes a sign must stay off: every editable layer and every text (clean builds: graphics and photos too)."""
    if CLEAN.get():
        return art_boxes(scene)
    return [_box(layer) for layer in scene["layers"] if layer["editable"] or layer["kind"] == "text"]


def _inside(point, box, pad: float = 0.0) -> bool:
    return box[0] - pad <= point[0] <= box[2] + pad and box[1] - pad <= point[1] <= box[3] + pad


def _on(scene: dict, box, margin: float = 4) -> bool:
    return (
        box[0] >= margin
        and box[1] >= margin
        and box[2] <= scene["width"] - margin
        and box[3] <= scene["height"] - margin
    )


def _edge(center, shape, u):
    """The point of an outline (("ellipse", rx, ry) or ("rect", half width, half height) about center) in direction u."""
    kind, a, b = shape
    if kind == "ellipse":
        t = 1 / math.sqrt((u[0] / a) ** 2 + (u[1] / b) ** 2)
    else:
        t = min(a / abs(u[0]) if abs(u[0]) > 1e-9 else math.inf, b / abs(u[1]) if abs(u[1]) > 1e-9 else math.inf)
    return center[0] + u[0] * t, center[1] + u[1] * t


def _referent(scene: dict, layer: dict, ref: str, rng: Random) -> dict:
    """The mark that picks the layer, laid out: its outline (for arrows to end on) and the box its ink covers."""
    x0, y0, x1, y1 = _box(layer)
    center = _center(layer)
    pw = 0.009 * _long(scene)
    if ref == "circle":
        scale = rng.uniform(1.15, 1.3)
        rx, ry = (x1 - x0) / 2 * scale + 6, (y1 - y0) / 2 * scale + 6
        slack = 0.01 * _long(scene)
        if not _on(scene, (center[0] - rx, center[1] - ry, center[0] + rx, center[1] + ry), -slack):
            return _referent(scene, layer, "box", rng)  # a circle that would leave the canvas is drawn as a box
        return {"ref": ref, "scale": scale, "center": center, "shape": ("ellipse", rx, ry),
                "bbox": (center[0] - rx - pw, center[1] - ry - pw, center[0] + rx + pw, center[1] + ry + pw)}  # fmt: skip
    if ref in ("box", "brackets"):
        pad = rng.uniform(0.006, 0.014) * _long(scene)  # tight: a box at the layer's own size can't read as a resize
        rect = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        return {"ref": ref, "rect": rect, "center": center, "shape": ("rect", (x1 - x0) / 2 + pad, (y1 - y0) / 2 + pad),
                "bbox": (rect[0] - pw, rect[1] - pw, rect[2] + pw, rect[3] + pw)}  # fmt: skip
    if ref == "underline":
        return {"ref": ref, "center": center, "shape": ("rect", (x1 - x0) / 2, (y1 - y0) / 2),
                "bbox": (x0 - pw, y0, x1 + pw, y1 + 4 * pw)}  # fmt: skip
    return {
        "ref": "arrow",
        "center": center,
        "shape": ("rect", (x1 - x0) / 2, (y1 - y0) / 2),
        "bbox": (x0, y0, x1, y1),
    }


def _place(scene: dict, referent: dict, size, rng: Random, avoid: list, near, line: bool):
    """A spot for a sign of size (w, h) off the referent's outline, near[0] to near[1] of the long side away: on the
    canvas, off every editable layer, text and other gesture, and (line) with nothing on the way back to the outline.
    Returns (sign box, the outline point it faces, the direction from the referent) or None."""
    w, h = size
    long_side = _long(scene)
    blocked = _blocked(scene) + list(avoid) + [referent["bbox"]]
    for _ in range(40):
        theta = rng.uniform(0, math.tau)
        u = (math.cos(theta), math.sin(theta))
        p = _edge(referent["center"], referent["shape"], u)
        d = rng.uniform(*near) * long_side
        ext = abs(u[0]) * w / 2 + abs(u[1]) * h / 2
        c = (p[0] + u[0] * (d + ext), p[1] + u[1] * (d + ext))
        spot = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
        if not _on(scene, spot) or any(_crosses(spot, b) for b in blocked):
            continue
        if line and any(
            _inside((p[0] + u[0] * d * k / 10, p[1] + u[1] * d * k / 10), b, 1)
            for k in range(2, 10) for b in _blocked(scene)
        ):  # fmt: skip
            continue
        return spot, p, u
    return None


def _sign_size(scene: dict, sign: dict, font: str, height: float) -> tuple[float, float]:
    long_side = _long(scene)
    if sign["kind"] == "note":
        width = strokes.text_width(sign["text"], height, font)
        return width + (height * 0.75 if sign.get("arrow") else 0), height
    side = {"cross": 0.045, "dot": 0.04, "scribble": 0.05}.get(sign["kind"])
    if side:
        return side * long_side, side * long_side
    if sign["kind"] == "slant":
        return 0.11 * long_side, 0.06 * long_side
    return 0.08 * long_side, 0.06 * long_side  # the alignment icon


def _percent_sign(percent: int, rng: Random, exact: bool) -> tuple[dict, int]:
    """A size written as people do: the new size, with an up or down arrow before it, a factor, or the change; or
    (not exact) only the direction, which trains at NOTELESS."""
    way = "shrink" if percent < 100 else "grow"
    forms = ["percent", "arrow", "arrow", "change"] + (["factor"] if percent in FACTORS else [])
    if not exact:
        forms.append("word")
    form = rng.choice(forms)
    if form == "word":
        return {"kind": "note", "text": rng.choice(SIZE_WORDS[way]), "noteless": way}, NOTELESS[way]
    if form == "factor":
        return {"kind": "note", "text": rng.choice(FACTORS[percent])}, percent
    if form == "change":
        return {"kind": "note", "text": f"+{percent - 100}%" if percent > 100 else f"-{100 - percent}%"}, percent
    sign = {"kind": "note", "text": f"{percent}%"}
    if form == "arrow":
        sign["arrow"] = "down" if percent < 100 else "up"
    return sign, percent


def _sign_text(sign: dict) -> str:
    return ("↓" if sign.get("arrow") == "down" else "↑" if sign.get("arrow") == "up" else "") + sign.get("text", "")


def _current_color(layer: dict) -> str | None:
    if layer["kind"] == "text":
        return layer.get("color")
    colors = layer.get("colors") or []
    return colors[0] if colors and len(set(colors)) <= 2 else None


def _action(scene: dict, layer: dict, action: str, rng: Random, exact: bool, force: dict):
    """The edit and the sign that says it, or None when the action doesn't fit the layer."""
    if action == "remove":
        if layer["width"] * layer["height"] > 0.3 * scene["width"] * scene["height"]:
            return None
        text = force.get("sign") or _pick(rng, REMOVE_SIGNS)
        sign = {"kind": "cross"} if text == "cross" else {"kind": "note", "text": text}
        return {"op": "remove", "id": layer["id"]}, sign
    if action == "resize":
        for _ in range(10):
            percent = rng.choice(PERCENTS)
            sign, percent = _percent_sign(percent, rng, exact and not force.get("noteless"))
            if force.get("noteless") and not sign.get("noteless"):
                way = "shrink" if percent < 100 else "grow"
                sign, percent = {"kind": "note", "text": SIZE_WORDS[way][0], "noteless": way}, NOTELESS[way]
            op = {"op": "resize", "id": layer["id"], "percent": percent}
            if _on_canvas(get_layer(apply_ops(scene, [op]), layer["id"]), scene):
                return op, sign
        return None
    if action == "color":
        current = _current_color(layer)
        if current is None:
            return None
        how = force.get("sign") or rng.choices(("hex", "name", "dot", "scribble", "this"), weights=(7, 4, 4, 2, 3))[0]
        if how == "name":
            names = [n for n, c in markup.CSS_COLORS.items() if markup.color_distance(c, current) > 35]
            if not names:
                return None
            name = rng.choice(names)
            return {"op": "color", "id": layer["id"], "color": markup.CSS_COLORS[name]}, {"kind": "note", "text": name}
        pool = [c for c in COLORS if markup.color_distance(c, current) > 35 and not (how == "this" and c == "#111111")]
        if not pool:
            return None
        color = rng.choice(pool)
        edit = {"op": "color", "id": layer["id"], "color": color}
        if how == "hex":
            return edit, {"kind": "note", "text": color.upper() if rng.random() < 0.4 else color}
        if how == "this":
            return edit, {"kind": "note", "text": rng.choice(("this color", "this colour", "this one")), "pen": color}
        return edit, {"kind": how, "color": color}
    if action == "style":
        if layer["kind"] != "text" or "text" not in layer:
            return None
        letters = [c for c in layer["text"] if c.isalpha()]
        options = []
        if not layer["bold"] and not (CLEAN.get() and markup.looks_bold(layer)):  # clean: only a change that shows
            options.append(("bold", 3))
        if not layer["italic"] and not (CLEAN.get() and markup.looks_italic(layer)):
            options.append(("italic", 3))
        if layer["caps"]:
            options.append(("lower", 2))
        elif letters and not all(c.isupper() for c in letters):
            options.append(("upper", 2))
        if layer.get("lines", 1) >= 2:
            options.append(("align", 1))
        if force.get("style"):
            options = [o for o in options if o[0] == force["style"]]
        if not options:
            return None
        kind = _pick(rng, options)
        fields = {"bold": {"bold": True}, "italic": {"italic": True}, "upper": {"case": "upper"},
                  "lower": {"case": "none"}}.get(kind)  # fmt: skip
        if kind == "align":
            align = rng.choice([a for a in ("left", "center", "right") if a != layer["align"]])
            fields = {"align": align}
        form = force.get("sign") or _pick(rng, STYLE_SIGNS[kind])
        if kind == "align":
            sign = (
                {"kind": "align", "align": align}
                if form == "icon"
                else {"kind": "note", "text": rng.choice(ALIGN_WORDS[align])}
            )
        elif form in ("slant", "thick underline"):
            sign = {"kind": form}
        else:
            sign = {"kind": "note", "text": form}
        return {"op": "style", "id": layer["id"], **fields}, sign
    return None


def _arrow_ends(referent: dict, spot, p, u, link: str, scene: dict, rng: Random):
    """Tail and head of the arrow between a sign and its referent: from the sign to the outline (link "to": the head
    touches the outline or stops just short, pointing at it), or from the outline out to the sign (link "from")."""
    pw = 0.009 * _long(scene)
    c = ((spot[0] + spot[2]) / 2, (spot[1] + spot[3]) / 2)
    ext = abs(u[0]) * (spot[2] - spot[0]) / 2 + abs(u[1]) * (spot[3] - spot[1]) / 2
    at_sign = (c[0] - u[0] * (ext + pw * rng.uniform(0.5, 1.5)), c[1] - u[1] * (ext + pw * rng.uniform(0.5, 1.5)))
    if link == "to":
        short = rng.uniform(0, 0.012) * _long(scene) if referent["ref"] == "arrow" else rng.uniform(0, 0.5) * pw
        return at_sign, (p[0] + u[0] * short, p[1] + u[1] * short)
    start = rng.uniform(0, 0.4) * pw
    return (p[0] + u[0] * start, p[1] + u[1] * start), at_sign


def _linked(scene: dict, layer: dict, action: str, rng: Random, avoid: list, exact: bool, force: dict) -> dict | None:
    """A referent and an action sign on one layer (remove, resize, color, style)."""
    made = _action(scene, layer, action, rng, exact, force)
    if made is None:
        return None
    edit, sign = made
    font, height = rng.choice(("futural", "scripts")), rng.uniform(0.035, 0.055) * _long(scene)
    step = {"op": "mark", "action": action, "id": layer["id"], "sign": sign, "font": font, "height": height,
            "edits": [edit]}  # fmt: skip
    if sign["kind"] == "thick underline":  # the underline is both referent and action
        if not markup._free_below(scene, layer["id"], _box(layer), 0.06 * _long(scene)):  # noqa: SLF001
            return None
        return {**step, "link": None, "referent": _referent(scene, layer, "underline", rng), "spot": None}
    if "link" in force:
        order = [force["link"]]
    else:
        first = rng.choices(LINKS, weights=LINK_WEIGHTS)[0]
        order = [first] + [link for link in LINKS if link != first]  # another link when the first finds no room
    size = _sign_size(scene, sign, font, height)
    room = layer["kind"] == "text" and markup._free_below(scene, layer["id"], _box(layer), 0.04 * _long(scene))  # noqa: SLF001
    for link in order:
        refs = [r for r in REFS[link] if r[0] != "underline" or room]  # an underline only under a text with room
        ref = force.get("ref") or _pick(rng, refs)
        referent = _referent(scene, layer, ref, rng)
        near = (0.09, 0.17) if link else (0.006, 0.02)
        for _ in range(3 if link else 1):
            placed = _place(scene, referent, size, rng, avoid, near, line=bool(link))
            if placed is None:
                break
            spot, p, u = placed
            step.update(link=link, referent=referent, spot=spot, bend=rng.uniform(-0.1, 0.1))
            if not link:
                return step
            step["tail"], step["head"] = _arrow_ends(referent, spot, p, u, link, scene, rng)
            if (
                CLEAN.get()
                and link == "to"
                and any(_inside(step["head"], box) for box in art_boxes(scene, (layer["id"],)))
            ):
                continue  # the head would point at a layer on top of or beside this one
            if math.dist(step["tail"], step["head"]) >= MIN_ARROW * _long(scene):
                return step  # long enough to read as an arrow, not a squiggle
    return None


def _perimeter(box, s: float, corner: float):
    """The point s along the box's perimeter (clockwise from the top-left corner) and its outward direction; within
    corner of a corner the direction is diagonal."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    s %= 2 * (w + h)
    if s < w:
        point, normal, along = (x0 + s, y0), (0, -1), (s, w)
    elif s < w + h:
        point, normal, along = (x1, y0 + s - w), (1, 0), (s - w, h)
    elif s < 2 * w + h:
        point, normal, along = (x1 - (s - w - h), y1), (0, 1), (s - w - h, w)
    else:
        point, normal, along = (x0, y1 - (s - 2 * w - h)), (-1, 0), (s - 2 * w - h, h)
    t, length = along
    if t < corner or t > length - corner:  # near a corner: lean the arrow along the diagonal
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        dx, dy = point[0] - cx, point[1] - cy
        norm = math.hypot(dx, dy) or 1
        diagonal = (dx / norm, dy / norm)
        normal = ((normal[0] + diagonal[0]) / 2, (normal[1] + diagonal[1]) / 2)
        n = math.hypot(*normal) or 1
        normal = (normal[0] / n, normal[1] / n)
    return point, normal


def _rays(scene: dict, layer: dict, rng: Random, avoid: list, exact: bool, force: dict) -> dict | None:
    """Resize as short arrows around the layer's edges, pointing in to shrink or out to grow, sometimes with the
    size written by them (always under exact)."""
    long_side = _long(scene)
    way = force.get("way") or rng.choice(("shrink", "grow"))
    noted = exact or force.get("noted", rng.random() < 0.45)
    percent = rng.choice([p for p in PERCENTS if (p < 100) == (way == "shrink")]) if noted else NOTELESS[way]
    op = {"op": "resize", "id": layer["id"], "percent": percent}
    if not _on_canvas(get_layer(apply_ops(scene, [op]), layer["id"]), scene):
        return None
    box = _box(layer)
    w, h = box[2] - box[0], box[3] - box[1]
    length = min(max(0.3 * min(w, h), 0.065 * long_side), 0.09 * long_side)  # at least MIN_RAY, with room to spare
    others = [b for b in _blocked(scene) if b != box]
    gap = 0.008 * long_side
    count = force.get("count") or rng.choice((3, 4, 5, 5, 6, 6, 7, 8))  # "many short arrows": 3 only now and then
    start = rng.uniform(0, 2 * (w + h))
    rays = []
    for k in range(count):
        s = start + 2 * (w + h) * (k + rng.uniform(-0.2, 0.2)) / count
        p, n = _perimeter(box, s, 0.12 * min(w, h))
        near_end = (p[0] + n[0] * gap, p[1] + n[1] * gap)
        far_end = (p[0] + n[0] * (gap + length), p[1] + n[1] * (gap + length))
        if not all(4 <= q[0] <= scene["width"] - 4 and 4 <= q[1] <= scene["height"] - 4 for q in (near_end, far_end)):
            continue
        if any(_inside(far_end, b) or _inside(near_end, b) for b in others):
            continue  # an arrow over another layer could be read as pointing at it
        rays.append((far_end, near_end) if way == "shrink" else (near_end, far_end))
    if len(rays) < 3:
        return None
    reach = gap + length + 0.02 * long_side
    referent = {"ref": "rays", "center": _center(layer),
                "shape": ("rect", w / 2 + reach, h / 2 + reach),
                "bbox": (box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach)}  # fmt: skip
    step = {"op": "mark", "action": "resize", "id": layer["id"], "link": None, "referent": referent, "rays": rays,
            "way": way, "spot": None, "sign": None, "edits": [op]}  # fmt: skip
    if noted:
        font, height = rng.choice(("futural", "scripts")), rng.uniform(0.035, 0.055) * long_side
        sign, _ = _percent_sign(percent, Random(rng.random()), True)
        placed = _place(scene, referent, _sign_size(scene, sign, font, height), rng, avoid, (0.0, 0.02), line=False)
        if placed is None:
            return None
        step.update(sign=sign, spot=placed[0], font=font, height=height)
    return step


def _move(scene: dict, layer: dict, rng: Random, avoid: list, force: dict) -> dict | None:
    """A move: a bare arrow from the layer to an empty spot, the same with "here" at its head, or an arrow from the
    layer to a box of its size drawn where it should go."""
    long_side = _long(scene)
    form = force.get("move") or rng.choices(("bare", "here", "target box"), weights=(5, 2.5, 2.5))[0]
    area = scene["width"] * scene["height"]
    others = [  # every layer but backgrounds and big pictures: a move's head must land clear of all of them
        _box(lay)
        for lay in scene["layers"]
        if lay["id"] != layer["id"]
        and (
            lay["editable"]
            or lay["kind"] == "text"
            or (lay["kind"] != "background" and lay["width"] * lay["height"] < 0.3 * area)
        )
    ]
    box = _box(layer)
    for _ in range(40):
        length, angle = rng.uniform(0.12, 0.35) * long_side, rng.uniform(0, math.tau)
        dx, dy = round(length * math.cos(angle)), round(length * math.sin(angle))
        op = {"op": "move", "id": layer["id"], "dx": dx, "dy": dy}
        moved = _box(get_layer(apply_ops(scene, [op]), layer["id"]))
        if not _on_canvas(get_layer(apply_ops(scene, [op]), layer["id"]), scene):
            continue
        step = {"op": "mark", "action": "move", "id": layer["id"], "form": form, "edits": [op], "spot": None,
                "bend": rng.uniform(-0.1, 0.1)}  # fmt: skip
        if form == "target box":
            if _crosses(_pad(moved, 0.04 * long_side), box) or any(_crosses(moved, b) for b in avoid):
                continue
            if CLEAN.get() and any(_share(b, moved) >= 0.5 for b in others):
                continue  # a target box around another layer reads as picking that layer
            pad = rng.uniform(0.004, 0.01) * long_side
            target = _pad(moved, pad)
            a, b = _center(layer), ((target[0] + target[2]) / 2, (target[1] + target[3]) / 2)
            u = ((b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b))
            tail = _edge(a, ("rect", (box[2] - box[0]) / 2 * 0.7, (box[3] - box[1]) / 2 * 0.7), u)
            head = _edge(b, ("rect", (target[2] - target[0]) / 2, (target[3] - target[1]) / 2), (-u[0], -u[1]))
            if math.dist(tail, head) < 0.05 * long_side:
                continue
            step.update(target=target, tail=tail, head=head)
            if _clear(scene, step, avoid):
                return step
            continue
        mx, my = (box[2] - box[0]) * 0.2, (box[3] - box[1]) * 0.2
        tail = (rng.uniform(box[0] + mx, box[2] - mx), rng.uniform(box[1] + my, box[3] - my))
        head = (tail[0] + dx, tail[1] + dy)
        if not (8 <= head[0] <= scene["width"] - 8 and 8 <= head[1] <= scene["height"] - 8):
            continue
        if any(_inside(head, b, 0.01 * long_side) for b in others):
            continue  # the head lands on an empty spot, so it can't be read as pointing at another layer
        step.update(tail=tail, head=head)
        if form == "here":
            font, height = rng.choice(("futural", "scripts")), rng.uniform(0.035, 0.055) * long_side
            text = rng.choice(HERE_NOTES)
            spot_ref = {
                "center": head,
                "shape": ("rect", 1, 1),
                "bbox": (head[0] - 1, head[1] - 1, head[0] + 1, head[1] + 1),
            }
            size = (strokes.text_width(text, height, font), height)
            placed = _place(scene, spot_ref, size, rng, avoid + [_pad(box, 2)], (0.008, 0.03), line=False)
            if placed is None:
                continue
            step.update(sign={"kind": "note", "text": text}, spot=placed[0], font=font, height=height)
        if _clear(scene, step, avoid):
            return step
    return None


def _clear(scene: dict, step: dict, avoid: list) -> bool:
    """The gesture's ink stays off the request's other gestures (tasks checks this again for every gesture)."""
    return not any(_crosses(footprint(scene, step), other) for other in avoid)


def _share(box, rect) -> float:
    """The share of box that lies inside rect."""
    ix = max(0, min(box[2], rect[2]) - max(box[0], rect[0]))
    iy = max(0, min(box[3], rect[3]) - max(box[1], rect[1]))
    return ix * iy / max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _pad(box, k: float):
    return box[0] - k, box[1] - k, box[2] + k, box[3] + k


def _swap(scene: dict, layer: dict, pool: list, rng: Random, avoid: list, force: dict) -> dict | None:
    """Both layers circled and joined by a two-headed arrow or a line, or a two-headed arrow between them, with or
    without "swap" written by it."""
    long_side = _long(scene)
    partners = [
        other for other in pool
        if other["id"] != layer["id"] and other["kind"] == layer["kind"]
        and 0.33 <= (layer["width"] * layer["height"]) / (other["width"] * other["height"]) <= 3
        and math.dist(_center(layer), _center(other)) >= 0.15 * long_side
    ]  # fmt: skip
    rng.shuffle(partners)
    form = force.get("swap") or _pick(rng, SWAP_FORMS)
    for other in partners[:4]:
        op = {"op": "swap", "id": layer["id"], "with": other["id"]}
        swapped = apply_ops(scene, [op])
        if not (_on_canvas(get_layer(swapped, op["id"]), scene) and _on_canvas(get_layer(swapped, op["with"]), scene)):
            continue
        refs = [
            _referent(scene, lay, "arrow" if form == "two-headed arrow" else "circle", rng) for lay in (layer, other)
        ]
        if form != "two-headed arrow" and any(ref["ref"] != "circle" for ref in refs):
            continue  # a circle that would leave the canvas
        a, b = _center(layer), _center(other)
        u = ((b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b))
        pw = 0.009 * long_side
        end_a = _edge(a, refs[0]["shape"], u)
        end_b = _edge(b, refs[1]["shape"], (-u[0], -u[1]))
        end_a, end_b = (end_a[0] + u[0] * pw, end_a[1] + u[1] * pw), (end_b[0] - u[0] * pw, end_b[1] - u[1] * pw)
        if CLEAN.get():
            if form == "two-headed arrow":  # each tip on its own layer, not in the gap where a neighbour may sit
                end_a, end_b = (end_a[0] - 2 * u[0] * pw, end_a[1] - 2 * u[1] * pw), (end_b[0] + 2 * u[0] * pw, end_b[1] + 2 * u[1] * pw)  # fmt: skip
            third = art_boxes(scene, (layer["id"], other["id"]))
            if any(_inside(end, box, pw) for end in (end_a, end_b) for box in third):
                continue  # an end that touches a third layer reads as picking it
        if math.dist(end_a, end_b) < 0.08 * long_side or math.dist(a, end_b) < math.dist(a, end_a):
            continue
        step = {"op": "mark", "action": "swap", "id": layer["id"], "with": other["id"], "form": form,
                "referents": refs, "ends": (end_a, end_b), "bend": rng.uniform(-0.1, 0.1), "spot": None,
                "edits": [op]}  # fmt: skip
        if form == "circles and line" or rng.random() < 0.35:
            text = rng.choice(SWAP_NOTES)
            font, height = rng.choice(("futural", "scripts")), rng.uniform(0.035, 0.05) * long_side
            w = strokes.text_width(text, height, font)
            mid = ((end_a[0] + end_b[0]) / 2, (end_a[1] + end_b[1]) / 2)
            side = rng.choice((-1, 1))
            off = height * 1.1 + pw
            c = (mid[0] - u[1] * side * off, mid[1] + u[0] * side * off)
            spot = (c[0] - w / 2, c[1] - height / 2, c[0] + w / 2, c[1] + height / 2)
            if not _on(scene, spot) or (
                CLEAN.get() and any(_crosses(spot, box) for box in art_boxes(scene, (layer["id"], other["id"])))
            ):
                if form == "circles and line":
                    continue
            else:
                step.update(sign={"kind": "note", "text": text}, spot=spot, font=font, height=height)
        return step
    return None


def sample(scene: dict, layer: dict, action: str, pool: list, rng: Random, avoid: list, exact: bool = False,
           force: dict | None = None) -> dict | None:  # fmt: skip
    """One v6 gesture on layer: a step with its edits and everything the drawing needs, or None when the action
    doesn't fit. force pins parts of the form (tests and the contrast move): link, ref, sign, style, noteless, rays,
    way, noted, count, move, swap. exact leaves out the forms whose edit the marks don't fix (noteless resizes)."""
    force = force or {}
    if action == "move":
        return _move(scene, layer, rng, avoid, force)
    if action == "swap":
        return _swap(scene, layer, pool, rng, avoid, force)
    if action == "resize":
        if "rays" in force:
            rays = force["rays"]
        else:
            rays = not {"link", "ref", "sign", "noteless"} & set(force) and rng.random() < 0.35
        if rays:
            return _rays(scene, layer, rng, avoid, exact, force)
    return _linked(scene, layer, action, rng, avoid, exact, force)


def has_arrow(step: dict) -> bool:
    """Whether a gesture draws an arrow whose ends say what it means (so a bare move beside it makes a contrast)."""
    return step.get("op") == "mark" and bool(step.get("link") or step.get("rays"))


def is_move(step: dict) -> bool:
    if step["op"] == "mark":
        return step["action"] == "move"
    return step["op"] == "move" or (step["op"] == "group" and step["kind"] == "move")


def footprint(scene: dict, step: dict):
    """The area the gesture's ink may cover."""
    boxes = []
    if step["action"] == "swap":
        boxes += [r["bbox"] for r in step["referents"]]
        boxes += [(*step["ends"][0], *step["ends"][0]), (*step["ends"][1], *step["ends"][1])]
    elif step["action"] == "move":
        layer = get_layer(scene, step["id"])
        boxes.append(_box(layer))
        boxes.append(_box(get_layer(apply_ops(scene, step["edits"]), step["id"])))
        boxes += [(*step["tail"], *step["tail"]), (*step["head"], *step["head"])]
        if step.get("target"):
            boxes.append(step["target"])
    else:
        boxes.append(step["referent"]["bbox"])
        for key in ("tail", "head"):
            if step.get(key):
                boxes.append((*step[key], *step[key]))
    if step.get("spot"):
        boxes.append(step["spot"])
    pad = 0.015 * _long(scene)
    return (min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad, max(b[2] for b in boxes) + pad,
            max(b[3] for b in boxes) + pad)  # fmt: skip


# ---------------------------------------------------------------- drawing


def _draw_referent(pen, scene: dict, layer: dict, referent: dict, color, width, rng: Random) -> None:
    ref = referent["ref"]
    if ref == "circle":
        strokes.circle(pen, _box(layer), color, width, rng, (referent["scale"], referent["scale"]))
    elif ref == "box":
        strokes.box(pen, referent["rect"], color, width, rng, 0.5)
    elif ref == "brackets":
        strokes.brackets(pen, referent["rect"], color, width, rng)
    elif ref == "underline":
        markup._underline(pen, _box(layer), color, width, rng)  # noqa: SLF001


def _draw_sign(pen, step: dict, color, width, rng: Random) -> None:
    sign, spot = step["sign"], step["spot"]
    kind = sign["kind"]
    if kind == "note":
        x, y = spot[0], spot[1]
        height = step["height"]
        if sign.get("arrow"):
            box = (x, y - height * 0.1, x + height * 0.5, y + height)
            strokes.updown(pen, box, sign["arrow"] == "up", color, width, rng)
            x += height * 0.75
        strokes.write(pen, sign["text"], (x, y), height, sign.get("pen", color), width, rng, step["font"])
    elif kind == "cross":
        strokes.x_mark(pen, spot, color, width, rng)
    elif kind == "dot":
        strokes.dot(pen, spot, sign["color"], width, rng)
    elif kind == "scribble":
        swatch = max(width, round((spot[2] - spot[0]) / 6))
        strokes.scribble(pen, spot, sign["color"], swatch, rng)
        strokes.scribble(pen, spot, sign["color"], swatch, rng)
    elif kind == "slant":
        strokes.slanted_box(pen, spot, color, width, rng)
    elif kind == "align":
        strokes.align_icon(pen, spot, sign["align"], color, width, rng)


def contrast_pen(backdrop, box, color: str, rng: Random) -> str:
    """A pen that stands out from what lies under box in backdrop (the composed design): color itself when its CIE76
    distance from the mean colour there is at least PEN_CONTRAST, else one of the pens that is, else the farthest."""
    x0, y0, x1, y1 = (round(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(backdrop.width, max(x0 + 1, x1)), min(backdrop.height, max(y0 + 1, y1))
    mean = ImageStat.Stat(backdrop.convert("RGB").crop((x0, y0, x1, y1))).mean
    under = "#{:02x}{:02x}{:02x}".format(*(round(v) for v in mean[:3]))
    if markup.color_distance(color, under) >= PEN_CONTRAST:
        return color
    clear = [p for p in strokes.PENS if markup.color_distance(p, under) >= PEN_CONTRAST]
    if clear:
        return rng.choice(clear)
    return max(strokes.PENS, key=lambda p: markup.color_distance(p, under))


def draw(pen, scene: dict, step: dict, style: tuple, rng: Random, backdrop=None) -> dict:
    """Draw one v6 gesture from its layout; return its mark (shape) for the plan. With backdrop (the composed design)
    the pen is one that stands out from what lies under the gesture."""
    _, _, color, width = style
    if backdrop is not None:
        color = contrast_pen(backdrop, footprint(scene, step), color, rng)
    layer = get_layer(scene, step["id"])
    action = step["action"]
    if action == "swap":
        if step["form"] != "two-headed arrow":
            for lay, ref in zip((layer, get_layer(scene, step["with"])), step["referents"], strict=True):
                strokes.circle(pen, _box(lay), color, width, rng, (ref["scale"], ref["scale"]))
        a, b = step["ends"]
        if step["form"] == "circles and line":
            strokes.hand(pen, strokes._wobble(strokes._curve(a, b, step["bend"]), rng, width * 0.5), color, width, rng)  # noqa: SLF001
        else:
            strokes.double_arrow(pen, a, b, color, width, rng, step["bend"])
        if step.get("sign"):
            _draw_sign(pen, step, color, width, rng)
        return {"shape": step["form"]}
    if action == "move":
        if step["form"] == "target box":
            strokes.box(pen, step["target"], color, width, rng, 0.5)
        strokes.firm_arrow(pen, step["tail"], step["head"], color, width, rng, step["bend"])
        if step.get("sign"):
            _draw_sign(pen, step, color, width, rng)
        return {"shape": step["form"]}
    if step.get("rays"):
        for tail, head in step["rays"]:
            strokes.firm_arrow(pen, tail, head, color, width, rng, rng.uniform(-0.05, 0.05))
        if step.get("sign"):
            _draw_sign(pen, step, color, width, rng)
        return {"shape": "short arrows " + ("in" if step["way"] == "shrink" else "out")}
    if step["sign"]["kind"] == "thick underline":
        for k in range(3):
            markup._underline(pen, _box(layer), color, round(width * 1.6), rng, gap=k * width * 0.6)  # noqa: SLF001
        return {"shape": "thick underline"}
    _draw_referent(pen, scene, layer, step["referent"], color, width, rng)
    if step["link"]:
        strokes.firm_arrow(pen, step["tail"], step["head"], color, width, rng, step["bend"])
    _draw_sign(pen, step, color, width, rng)
    return {"shape": f"{step['referent']['ref']} {step['link'] or 'beside'}"}


# ---------------------------------------------------------------- the plan


def _side(box, spot) -> str:
    """Where spot sits seen from box: left of, right of, above, below, or a corner."""
    cx, cy = (spot[0] + spot[2]) / 2, (spot[1] + spot[3]) / 2
    horizontal = "left of" if cx < box[0] else "right of" if cx > box[2] else ""
    vertical = "above" if cy < box[1] else "below" if cy > box[3] else ""
    if horizontal and vertical:
        return f"{vertical} and {horizontal.split()[0]} of"
    return horizontal or vertical or "beside"


def _sign_words(step: dict) -> str:
    sign = step["sign"]
    kind = sign["kind"]
    if kind == "note":
        if sign.get("pen"):
            return f'"{sign["text"]}" written in {sign["pen"]}'
        return f'"{_sign_text(sign)}" written'
    return {
        "cross": "a cross drawn",
        "dot": f"a {sign.get('color')} dot drawn",
        "scribble": f"a {sign.get('color')} swatch scribbled",
        "slant": "a slanted, hatched box drawn",
        "align": f"lines set {'centred' if sign.get('align') == 'center' else 'flush ' + str(sign.get('align'))} drawn",
    }[kind]


def _meaning(step: dict) -> str:
    """What the sign says, in words."""
    sign, edit = step["sign"], step["edits"][0]
    if step["action"] == "remove":
        return "remove"
    if step["action"] == "resize":
        if sign.get("noteless"):
            return f"{'shrink' if sign['noteless'] == 'shrink' else 'grow'} with no size written, so the usual step, {edit['percent']}%"
        return f"resize to {edit['percent']}%"
    if step["action"] == "color":
        return f"the colour {edit['color']}"
    if sign["kind"] == "slant":
        return "slanted type: italic"
    if sign["kind"] == "align":
        return f"align {edit['align']}"
    if "bold" in edit:
        return "bold"
    if "italic" in edit:
        return "italic"
    if "case" in edit:
        return "capitals" if edit["case"] == "upper" else "lower case"
    return f"align {edit['align']}"


def _edit_words(step: dict, scene: dict) -> str:
    edit = step["edits"][0]
    name = f"the {get_layer(scene, step['id'])['label']} ({step['id']})"
    if edit["op"] == "remove":
        return f"remove {name}"
    if edit["op"] == "resize":
        return f"resize {name} to {edit['percent']}%"
    if edit["op"] == "color":
        return f"color {name} {edit['color']}"
    change = ", ".join(f"{k} {str(v).lower()}" for k, v in edit.items() if k not in ("op", "id"))
    return f"style {name}: {change}"


def describe(step: dict, scene: dict, mark: dict | None = None) -> str:  # noqa: ARG001 - the layout is in the step
    """One gesture of the plan: what was drawn, each mark's role (which mark picks the layer, which says what to do),
    and the edit."""
    layer = get_layer(scene, step["id"])
    name = f"the {layer['label']} ({step['id']})"
    action = step["action"]
    if action == "move":
        dx, dy = step["edits"][0]["dx"], step["edits"][0]["dy"]
        if step["form"] == "target box":
            t = step["target"]
            return (f"Arrow from {name} to a box drawn from {_xy(t[:2])} to {_xy(t[2:])}, the layer's own size, nothing "
                    f"written: the box is where it goes: move it by ({dx}, {dy}).")  # fmt: skip
        where = f"from {_xy(step['tail'])} on {name} to {_xy(step['head'])}, an empty spot"
        if step["form"] == "here":
            return f'Arrow {where}, with "{step["sign"]["text"]}" written at its head: move it by ({dx}, {dy}).'
        return (f"Arrow {where}, nothing written or drawn at either end: a bare arrow is the move itself: move it by "
                f"({dx}, {dy}).")  # fmt: skip
    if action == "swap":
        other = get_layer(scene, step["with"])
        both = f"{name} and the {other['label']} ({step['with']})"
        a, b = step["ends"]
        joined = {"circles and two-headed arrow": f"Circles around {both}, joined by a two-headed arrow from {_xy(a)} to {_xy(b)}",
                  "circles and line": f"Circles around {both}, joined by a line from {_xy(a)} to {_xy(b)}",
                  "two-headed arrow": f"Two-headed arrow from {_xy(a)} to {_xy(b)} between {both}"}[step["form"]]  # fmt: skip
        written = f', "{step["sign"]["text"]}" written by it' if step.get("sign") else ""
        return f"{joined}{written}: a head at each end (or a line joining two circles) means swap: swap them."
    if step.get("rays"):
        way = "in" if step["way"] == "shrink" else "out"
        count = len(step["rays"])
        what = f"{count} short arrows around the edges of {name}, all pointing {way}"
        if step.get("sign"):
            side = _side(_box(layer), step["spot"])
            return (f'{what}, with "{_sign_text(step["sign"])}" written {side} it: '
                    f"{'shrink' if way == 'in' else 'grow'} it to the size written: {_edit_words(step, scene)}.")  # fmt: skip
        return (f"{what}, no size written: {'shrink' if way == 'in' else 'grow'} it by the usual step: "
                f"{_edit_words(step, scene)}.")  # fmt: skip
    if step["sign"]["kind"] == "thick underline":
        return f"Thick underline under {name}, gone over three times: bold: {_edit_words(step, scene)}."
    sign = _sign_words(step)
    ref = step["referent"]["ref"]
    held = {"circle": "circle around", "box": "box around", "brackets": "corner brackets around",
            "underline": "underline under", "arrow": ""}[ref]  # fmt: skip
    meaning = _meaning(step)
    side = _side(step["referent"]["bbox"], step["spot"])
    if step["link"] == "to":
        target = f"pointing at {name}" if ref == "arrow" else f"to the {held} {name}"
        return (f"{sign[0].upper() + sign[1:]} {side} {name}, with an arrow from it ({_xy(step['tail'])} to "
                f"{_xy(step['head'])}) {target}: the arrow picks the layer and the {_role(step)} at its tail says "
                f"{meaning}: {_edit_words(step, scene)}.")  # fmt: skip
    if step["link"] == "from":
        held = held[0].upper() + held[1:]
        return (f"{held} {name}, with an arrow from it ({_xy(step['tail'])} to {_xy(step['head'])}) to {sign} {side} "
                f"it: the {ref} picks the layer and the {_role(step)} at the arrow's head says {meaning}: "
                f"{_edit_words(step, scene)}.")  # fmt: skip
    held = held[0].upper() + held[1:]
    return (f"{held} {name}, with {sign} {side} it: the {ref} picks the layer and the {_role(step)} beside it says "
            f"{meaning}: {_edit_words(step, scene)}.")  # fmt: skip


def _role(step: dict) -> str:
    kind = step["sign"]["kind"]
    return {"note": "note", "cross": "cross", "dot": "dot", "scribble": "swatch", "slant": "slanted box",
            "align": "icon"}[kind]  # fmt: skip


def said(step: dict, scene: dict) -> str:
    """The step in the closing reply."""
    label = get_layer(scene, step["id"])["label"]
    if step["action"] == "swap":
        return f"swapped the {label} and the {get_layer(scene, step['with'])['label']}"
    verb = {"remove": "removed", "resize": "resized", "color": "recoloured", "style": "restyled", "move": "moved"}
    return f"{verb[step['action']]} the {label}"
