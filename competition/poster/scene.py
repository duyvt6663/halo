"""Seeded synthetic pet-event posters with individually editable SVG layers."""

from html import escape
from random import Random

TRAIN_FAMILIES = ("spotlight", "split", "marquee")
EVAL_FAMILIES = ("corner", "stacked")

_BOXES = {
    # Pet, headline, date, badge, paw. Each starts at least 32 px inside the canvas.
    "spotlight": (
        (120, 145, 272, 232),
        (64, 40, 384, 80),
        (48, 408, 240, 48),
        (320, 400, 112, 64),
        (420, 158, 40, 40),
    ),
    "split": ((256, 70, 208, 256), (40, 72, 192, 144), (40, 258, 176, 64), (56, 368, 128, 72), (356, 388, 64, 56)),
    "marquee": ((44, 156, 240, 256), (64, 56, 384, 80), (308, 228, 144, 64), (320, 331, 128, 64), (382, 150, 56, 48)),
    "corner": ((44, 110, 200, 264), (266, 57, 192, 128), (274, 231, 176, 64), (298, 352, 128, 72), (91, 412, 56, 48)),
    "stacked": ((142, 176, 232, 200), (64, 56, 384, 72), (98, 414, 216, 48), (44, 200, 88, 56), (408, 275, 56, 56)),
}
_HEADLINES = {
    "spotlight": "PAW PARADE",
    "split": "PET\nPICNIC",
    "marquee": "TAIL TRAILS",
    "corner": "PET\nPARTY",
    "stacked": "THE PET FAIR",
}
# Paper, ink, poster accent, pet tile, coat, ear/cheek accent.
_PALETTES = (
    ("#fff4e6", "#32172e", "#f47760", "#fbd46f", "#fb9b58", "#f26975"),
    ("#eff8ee", "#192d48", "#83d8b5", "#b5c9ff", "#edbb91", "#e87f76"),
    ("#fff2f9", "#432249", "#ed8bbd", "#ffb894", "#b6a6e4", "#ec799b"),
    ("#f5f1ff", "#26274b", "#ffd167", "#9cd8da", "#f6b960", "#e57866"),
)


def build_scene(family: str, seed: int) -> dict:
    """Return a 512 px scene with stable layer IDs and deterministic variation."""
    boxes = _BOXES[family]
    random = Random(seed)
    paper, ink, accent, pet_tile, coat, cheek = random.choice(_PALETTES)
    species = random.choice(("cat", "dog"))

    def make_layer(layer_id, kind, label, box, fill, **style):
        x, y, width, height = box
        return dict(id=layer_id, kind=kind, label=label, x=x, y=y, width=width, height=height, fill=fill, **style)

    layer_styles = (
        (
            "pet",
            "illustration",
            f"Illustrated {species}",
            pet_tile,
            {"species": species, "ink": ink, "coat": coat, "cheek": cheek, "tilt": random.randint(-9, 9)},
        ),
        ("headline", "text", "Event headline", ink, {"text": _HEADLINES[family]}),
        ("date", "text", "Event date", ink, {"text": random.choice(("SAT / SEP 12", "SUN / OCT 04", "SAT / NOV 07"))}),
        ("badge", "badge", "Free entry badge", accent, {"text": "FREE ENTRY", "ink": ink}),
        ("paw", "icon", "Paw print", ink, {}),
    )
    layers = [make_layer("background", "background", "Poster background", (0, 0, 512, 512), paper, ink=ink)]
    for (layer_id, kind, label, fill, style), (x, y, width, height) in zip(layer_styles, boxes, strict=True):
        box = (x + random.randint(-3, 3), y + random.randint(-3, 3), width, height)
        if kind == "text":
            # Keep the designed text geometry when an edit scales its viewport.
            style = {**style, "view_width": width, "view_height": height}
        layers.append(make_layer(layer_id, kind, label, box, fill, **style))
    return {"width": 512, "height": 512, "family": family, "seed": seed, "layers": layers}


def _textbox(text, width, height, fill, *, weight=900, start=False, limit=80):
    lines = str(text).split("\n")
    longest = max(map(len, lines), default=1)
    size = min(limit, width / max(1, longest) * 1.45, height / len(lines) * 0.9)
    line_height = size * 1.05
    x = 0 if start else width / 2
    y = (height - line_height * (len(lines) - 1)) / 2 + size * 0.34
    parts = []
    for index, line in enumerate(lines):
        baseline = y + index * line_height
        parts.append(f'<text x="{x}" y="{baseline:.2f}">{escape(line)}</text>')
    align = "start" if start else "middle"
    return (
        f'<g fill="{fill}" font-family="Arial, Helvetica, sans-serif" font-weight="{weight}" '
        f'font-size="{size:.2f}" text-anchor="{align}">{"".join(parts)}</g>'
    )


def _pet(layer, fill):
    ink = escape(layer["ink"], quote=True)
    coat = escape(layer["coat"], quote=True)
    cheek = escape(layer["cheek"], quote=True)
    tilt = int(layer["tilt"])
    if layer["species"] == "cat":
        ears = (
            f'<path d="M58 115 58 49Q59 36 69 46L102 80M138 79l28-36q8-9 12 3l11 65" fill="{coat}"/>'
            f'<path d="m69 71 17 12-17 13zm99-11 8 34-23-10z" fill="{cheek}" stroke="none"/>'
        )
    else:
        ears = (
            '<path d="M83 79Q54 57 42 83q-9 24-4 56 19 16 42-23M154 79q29-25 46-1 '
            f'13 19 5 56-24 18-44-10" fill="{cheek}"/>'
        )
    return (
        f'<rect x="2" y="2" width="236" height="236" rx="29" fill="{fill}"/>'
        '<circle cx="120" cy="121" r="90" fill="white" opacity=".18"/>'
        f'<ellipse cx="120" cy="217" rx="75" ry="10" fill="{ink}" opacity=".16"/>'
        f'<g stroke="{ink}" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M66 208q6-53 54-53t55 53q-12 17-55 17t-54-17z" fill="{coat}"/>'
        f'<path d="M88 189q30 13 62-1l-6 12q-23 12-47 1z" fill="{cheek}" stroke-width="2.5"/>'
        f'<g transform="rotate({tilt} 120 122)">{ears}'
        f'<path d="M54 123q-1-50 62-55 65-4 72 49 6 52-61 58-65 4-73-52z" fill="{coat}"/>'
        '<path d="M97 92q13-18 45-17 11 12 4 40-31 10-49-23z" fill="white" opacity=".32" stroke="none"/>'
        f'<ellipse cx="93" cy="119" rx="5" ry="8" fill="{ink}" stroke="none"/>'
        f'<ellipse cx="146" cy="113" rx="5" ry="8" fill="{ink}" stroke="none"/>'
        f'<ellipse cx="81" cy="136" rx="9" ry="5" fill="{cheek}" stroke="none"/>'
        f'<ellipse cx="159" cy="131" rx="9" ry="5" fill="{cheek}" stroke="none"/>'
        f'<path d="M112 129q9-5 17-1-2 7-8 8-5-1-9-7z" fill="{ink}" stroke-width="2"/>'
        '<path d="M121 136q-2 11-12 7m12-7q5 10 13 5" fill="none" stroke-width="2.7"/>'
        "</g></g>"
    )


def _art(layer, box_width, box_height):
    fill = escape(layer["fill"], quote=True)
    if layer["kind"] == "background":
        ink = escape(layer["ink"], quote=True)
        return (
            f'<rect width="512" height="512" fill="{fill}"/>'
            f'<rect x="18" y="18" width="476" height="476" rx="23" fill="none" stroke="{ink}" opacity=".28"/>'
        )
    if layer["kind"] == "illustration":
        return _pet(layer, fill)
    if layer["kind"] == "badge":
        ink = escape(layer["ink"], quote=True)
        return (
            '<rect x="2" y="2" width="156" height="76" rx="38" '
            f'fill="{fill}" stroke="{ink}" stroke-width="3"/>'
            f"{_textbox(layer['text'], 160, 80, ink, limit=21)}"
        )
    if layer["kind"] == "icon":
        return (
            f'<g fill="{fill}"><ellipse cx="19" cy="43" rx="11" ry="16" transform="rotate(-28 19 43)"/>'
            '<ellipse cx="41" cy="24" rx="11" ry="17" transform="rotate(-13 41 24)"/>'
            '<ellipse cx="66" cy="25" rx="11" ry="17" transform="rotate(14 66 25)"/>'
            '<ellipse cx="87" cy="45" rx="11" ry="16" transform="rotate(28 87 45)"/>'
            '<path d="M25 79q2-11 12-19 6-6 8-11 8-10 17 0 4 7 10 11 11 9 11 19-1 17-21 10-9-4-17 0-20 7-20-10z"/>'
            "</g>"
        )
    if layer["kind"] == "text":
        is_headline = layer["id"] == "headline"
        return _textbox(
            layer["text"],
            box_width,
            box_height,
            fill,
            weight=900 if is_headline else 700,
            start=not is_headline,
            limit=70 if is_headline else 31,
        )
    raise ValueError(f"Unsupported poster layer kind {layer['kind']!r}")


def render_svg(scene: dict) -> str:
    """Render visible layers in paint order with an addressable SVG ID per layer."""
    width, height = int(scene["width"]), int(scene["height"])
    art = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    ]
    fixed_viewboxes = {"background": (512, 512), "illustration": (240, 240), "badge": (160, 80), "icon": (104, 98)}
    for layer in scene["layers"]:
        layer_width, layer_height = int(layer["width"]), int(layer["height"])
        text_viewbox = (int(layer.get("view_width", layer_width)), int(layer.get("view_height", layer_height)))
        box_width, box_height = fixed_viewboxes.get(layer["kind"], text_viewbox)
        layer_id = escape(layer["id"], quote=True)
        label = escape(layer["label"])
        x, y = int(layer["x"]), int(layer["y"])
        art.append(
            f'<svg id="{layer_id}" x="{x}" y="{y}" width="{layer_width}" height="{layer_height}" '
            f'viewBox="0 0 {box_width} {box_height}" preserveAspectRatio="none">'
            f"<title>{label}</title>{_art(layer, box_width, box_height)}</svg>"
        )
    art.append("</svg>")
    return "\n".join(art)
